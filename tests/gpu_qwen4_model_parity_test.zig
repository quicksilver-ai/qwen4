// SPDX-License-Identifier: Apache-2.0
//! Live Apple10 GPU 0-ULP Bit-Exact Parity Test Suite for `quicksilver-ai/qwen4`
//! (`groups/qwen4_model/`, all 12 composable KGDAG graphs):
//!   1. `PleGatherCore` x6: `{host_toks, device_ids}` x `{BF16, HINT4L G16, HINT4XL G16M8}`
//!      (EOS cut propagation, `prev_hist` boundary, uint64 `[pages, 512]` table wrap)
//!   2. `Dflash2DynConvCore` x2: Stage 0 (`Dflash2ZeroAccLoader`) & Stage 1 (`Dflash2ResAccLoader`)
//!   3. `Dflash2DynConvRmsNormCore` x1: fused Stage 1 + residual + RMSNorm (`res_out` & `norm_out`)
//!   4. `Dflash2TargetTapCore` x3: `mean`, `sum`, `stream0` across all 5 tap slots.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const qs_ops = @import("quickgroup_ops_host");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_quant = @import("turbonax_quant");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const qwen4 = @import("qwen4");
const oq4e_pack_layout = @import("oq4e_pack_layout.zig");
const synth_pack = @import("synth_pack.zig");
const mtp_observe_rows = @import("mtp_observe_rows.zig");
const storedRouter = @import("support/stored_router.zig").storedRouter;
const qwen4_model = @import("qwen4_model");

const V1_DFLASH2_REF_MSL =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct V1DynConvP { uint B; uint LB; uint H; uint KS; uint GS; uint STAGE; };
    \\kernel void v1_dflash2_dyn_conv(
    \\    const device bfloat* x [[buffer(0)]],
    \\    const device bfloat* base [[buffer(1)]],
    \\    const device bfloat* dyn_flat [[buffer(2)]],
    \\    const device bfloat* res [[buffer(3)]],
    \\    device bfloat* y_out [[buffer(4)]],
    \\    constant V1DynConvP& p [[buffer(5)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]]
    \\) {
    \\    const uint j = tgid.x * 256u + tid;
    \\    const uint bi = tgid.y;
    \\    if (bi >= p.B || j >= p.LB * p.H) return;
    \\    const uint pos = j / p.H;
    \\    const uint c = j - pos * p.H;
    \\    const uint t = bi * p.LB + pos;
    \\    const uint i = t * p.H + c;
    \\    const uint G = p.H / p.GS;
    \\    const uint g = c / p.GS;
    \\    float acc = (p.STAGE == 1u) ? float(res[i]) : 0.0f;
    \\    for (uint tap = 0u; tap < p.KS; ++tap) {
    \\        const float v = (pos >= tap) ? float(x[size_t(t - tap) * size_t(p.H) + size_t(c)]) : 0.0f;
    \\        const float bw = float(base[size_t(p.STAGE * p.KS + tap) * size_t(p.H) + size_t(c)]);
    \\        const float dw = float(dyn_flat[(size_t(t * 2u + p.STAGE) * size_t(p.KS) + size_t(tap)) * size_t(G) + size_t(g)]);
    \\        acc += bw * v + dw * v;
    \\    }
    \\    y_out[i] = bfloat(acc);
    \\}
    \\struct V1DynConvRmsP { uint B; uint LB; uint H; uint KS; uint GS; uint eps_bits; };
    \\kernel void v1_dflash2_dyn_conv_rmsnorm(
    \\    const device bfloat* x [[buffer(0)]],
    \\    const device bfloat* base [[buffer(1)]],
    \\    const device bfloat* dyn_flat [[buffer(2)]],
    \\    const device bfloat* res [[buffer(3)]],
    \\    const device bfloat* norm_w [[buffer(4)]],
    \\    device bfloat* res_out [[buffer(5)]],
    \\    device bfloat* norm_out [[buffer(6)]],
    \\    constant V1DynConvRmsP& p [[buffer(7)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]]
    \\) {
    \\    constexpr uint N_READS = 4u;
    \\    const uint pos = tgid.y;
    \\    const uint bi = tgid.z;
    \\    if (bi >= p.B || pos >= p.LB) return;
    \\    const uint t = bi * p.LB + pos;
    \\    const uint lid = sg * 32u + lane;
    \\    const uint G = p.H / p.GS;
    \\    const float eps = as_type<float>(p.eps_bits);
    \\    const size_t row_off = size_t(t) * size_t(p.H);
    \\    const size_t dyn_stage_base = size_t(t * 2u + 1u) * size_t(p.KS) * size_t(G);
    \\    threadgroup float local_sums[32];
    \\    threadgroup float local_inv_mean[1];
    \\    float thread_x[N_READS];
    \\    float sq_acc = 0.0f;
    \\    const uint c0 = lid * N_READS;
    \\    for (uint i = 0u; i < N_READS; ++i) {
    \\        const uint c = c0 + i;
    \\        if (c < p.H) {
    \\            const uint g = c / p.GS;
    \\            float acc = float(res[row_off + size_t(c)]);
    \\            for (uint tap = 0u; tap < p.KS; ++tap) {
    \\                const float v = (pos >= tap) ? float(x[size_t(t - tap) * size_t(p.H) + size_t(c)]) : 0.0f;
    \\                const float bw = float(base[size_t(p.KS + tap) * size_t(p.H) + size_t(c)]);
    \\                const float dw = float(dyn_flat[dyn_stage_base + size_t(tap) * size_t(G) + size_t(g)]);
    \\                acc += bw * v + dw * v;
    \\            }
    \\            const bfloat rv = bfloat(acc);
    \\            res_out[row_off + size_t(c)] = rv;
    \\            const float rvf = float(rv);
    \\            thread_x[i] = rvf;
    \\            sq_acc += rvf * rvf;
    \\        } else {
    \\            thread_x[i] = 0.0f;
    \\        }
    \\    }
    \\    sq_acc = metal::simd_sum(sq_acc);
    \\    if (sg == 0u) local_sums[lane] = 0.0f;
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (lane == 0u) local_sums[sg] = sq_acc;
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (sg == 0u) {
    \\        const float tot = metal::simd_sum(local_sums[lane]);
    \\        if (lane == 0u) local_inv_mean[0] = metal::precise::rsqrt(tot / float(p.H) + eps);
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    const float inv = local_inv_mean[0];
    \\    for (uint i = 0u; i < N_READS; ++i) {
    \\        const uint c = c0 + i;
    \\        if (c < p.H) norm_out[row_off + size_t(c)] = norm_w[c] * bfloat(thread_x[i] * inv);
    \\    }
    \\}
;

const fillBf16 = synth_pack.fillBf16;

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

fn countDiffU16(a: []align(1) const u16, b: []align(1) const u16) usize {
    var bad: usize = 0;
    for (a, b) |x, y| {
        if (x != y) bad += 1;
    }
    return bad;
}

test "qwen4_model GPU 0-ULP parity: all 12 composable KGDAG kernels (PLE x6, DynConv x2, DynConvRmsNorm x1, TargetTap x3)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    // 1. DFlash2DynConvCore (stage 0 & stage 1) + Dflash2DynConvRmsNormCore vs verbatim 0.2.1 MSL
    {
        const pso_dc = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_dflash2_dyn_conv", .msl_source = V1_DFLASH2_REF_MSL, .math_mode = .mlx_safe });
        const pso_rms = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_dflash2_dyn_conv_rmsnorm", .msl_source = V1_DFLASH2_REF_MSL, .math_mode = .mlx_safe });

        const B: u32 = 2;
        const LB: u32 = 7;
        const H: u32 = 512;
        const KS: u32 = 4;
        const GS: u32 = 16;
        const G: u32 = H / GS;

        const x_in = try arena.allocTensor(&.{ @as(i32, B * LB), @as(i32, H) }, .bfloat16);
        const base_w = try arena.allocTensor(&.{ @as(i32, 2 * KS), @as(i32, H) }, .bfloat16);
        const dyn_flat = try arena.allocTensor(&.{ @as(i32, B * LB * 2 * KS), @as(i32, G) }, .bfloat16);
        const res = try arena.allocTensor(&.{ @as(i32, B * LB), @as(i32, H) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@as(i32, H)}, .bfloat16);
        const y_v1 = try arena.allocTensor(&.{ @as(i32, B * LB), @as(i32, H) }, .bfloat16);
        const y_v2 = try arena.allocTensor(&.{ @as(i32, B * LB), @as(i32, H) }, .bfloat16);
        const res_v1 = try arena.allocTensor(&.{ @as(i32, B * LB), @as(i32, H) }, .bfloat16);
        const res_v2 = try arena.allocTensor(&.{ @as(i32, B * LB), @as(i32, H) }, .bfloat16);
        const norm_v1 = try arena.allocTensor(&.{ @as(i32, B * LB), @as(i32, H) }, .bfloat16);
        const norm_v2 = try arena.allocTensor(&.{ @as(i32, B * LB), @as(i32, H) }, .bfloat16);

        fillBf16(x_in.hostSlice(u16).?, 0xDF01_0001, 0.7);
        fillBf16(base_w.hostSlice(u16).?, 0xDF01_0002, 0.4);
        fillBf16(dyn_flat.hostSlice(u16).?, 0xDF01_0003, 0.4);
        fillBf16(res.hostSlice(u16).?, 0xDF01_0004, 0.8);
        fillBf16(norm_w.hostSlice(u16).?, 0xDF01_0005, 1.2);

        inline for (.{ @as(u32, 0), @as(u32, 1) }) |stage| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const dp: [6]u32 = .{ B, LB, H, KS, GS, stage };
            const test_ticket = qs.op_contract.mintTestTicket();
            try enc.bindPipeline(test_ticket, pso_dc);
            try enc.setTensorReadOnly(x_in, 0);
            try enc.setTensorReadOnly(base_w, 1);
            try enc.setTensorReadOnly(dyn_flat, 2);
            try enc.setTensorReadOnly(res, 3);
            try enc.setTensor(y_v1, 4);
            try enc.setValue([6]u32, &dp, 5);
            try enc.launchThreadgroups(test_ticket, .{ (LB * H + 255) / 256, B, 1 }, .{ 256, 1, 1 });

            _ = try qwen4_model.dispatch.encodeDflash2DynConv(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_in,
                .base_w = base_w,
                .dyn_flat = dyn_flat,
                .res = if (stage == 1) res else null,
                .y_out = y_v2,
            }, .{ .b_dim = B, .lb_dim = LB, .h_dim = H, .ks_dim = KS, .gs_dim = GS, .stage = stage });
            enc.end();
            _ = try cb.commitAndWait();

            const bad = countDiffU16(y_v1.hostSlice(u16).?, y_v2.hostSlice(u16).?);
            std.debug.print("[qwen4_model 0-ULP] dflash2_dyn_conv stage={d}: bit_mismatches={d}\n", .{ stage, bad });
            try std.testing.expectEqual(@as(usize, 0), bad);
        }

        // Fused Stage-1 + Residual + RMSNorm
        {
            const eps: f32 = 1e-6;
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const rp: [6]u32 = .{ B, LB, H, KS, GS, @bitCast(eps) };
            const test_ticket = qs.op_contract.mintTestTicket();
            try enc.bindPipeline(test_ticket, pso_rms);
            try enc.setTensorReadOnly(x_in, 0);
            try enc.setTensorReadOnly(base_w, 1);
            try enc.setTensorReadOnly(dyn_flat, 2);
            try enc.setTensorReadOnly(res, 3);
            try enc.setTensorReadOnly(norm_w, 4);
            try enc.setTensor(res_v1, 5);
            try enc.setTensor(norm_v1, 6);
            try enc.setValue([6]u32, &rp, 7);
            try enc.launchThreadgroups(test_ticket, .{ 1, LB, B }, .{ H / 4, 1, 1 });

            _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNorm(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_in,
                .base_w = base_w,
                .dyn_flat = dyn_flat,
                .res = res,
                .norm_w = norm_w,
                .res_out = res_v2,
                .norm_out = norm_v2,
            }, .{ .b_dim = B, .lb_dim = LB, .h_dim = H, .ks_dim = KS, .gs_dim = GS, .eps = eps });
            enc.end();
            _ = try cb.commitAndWait();

            const r_bad = countDiffU16(res_v1.hostSlice(u16).?, res_v2.hostSlice(u16).?);
            const n_bad = countDiffU16(norm_v1.hostSlice(u16).?, norm_v2.hostSlice(u16).?);
            std.debug.print("[qwen4_model 0-ULP] dflash2_dyn_conv_rmsnorm: res_bad={d} norm_bad={d}\n", .{ r_bad, n_bad });
            try std.testing.expectEqual(@as(usize, 0), r_bad);
            try std.testing.expectEqual(@as(usize, 0), n_bad);
        }

        // Packed-ragged multi-request Stage-1 + Residual + RMSNorm (0-ULP vs N solo + gap-row isolation + stale-table overwrite + NaN isolation)
        {
            const eps: f32 = 1e-6;
            // Interior gap at row 2 and trailing gap at row 18.
            const reqs = [_]qwen4_model.dispatch.Dflash2DynConvRmsNormRaggedReq{
                .{ .place = 3, .row0 = 0, .rows = 2, .pos = 0 },
                .{ .place = 1, .row0 = 3, .rows = 8, .pos = 12 },
                .{ .place = 0, .row0 = 11, .rows = 4, .pos = 500 },
                .{ .place = 2, .row0 = 15, .rows = 3, .pos = 1024 },
            };
            const gap_rows = [_]usize{ 2, 18 };
            const tr: u32 = 19;
            const sentinel: u16 = 0xA5A5;
            const qnan: u16 = 0x7FC0;
            const dyn_row: usize = 2 * KS * G;
            const rx = try arena.allocTensor(&.{ @as(i32, tr), @as(i32, H) }, .bfloat16);
            const rdf = try arena.allocTensor(&.{ @as(i32, tr), @as(i32, 2 * KS), @as(i32, G) }, .bfloat16);
            const rres = try arena.allocTensor(&.{ @as(i32, tr), @as(i32, H) }, .bfloat16);
            const rt_t = try arena.allocTensor(&.{ 4, 4 }, .uint32);
            const r_res_out = try arena.allocTensor(&.{ @as(i32, tr), @as(i32, H) }, .bfloat16);
            const r_norm_out = try arena.allocTensor(&.{ @as(i32, tr), @as(i32, H) }, .bfloat16);
            const r_res_nan = try arena.allocTensor(&.{ @as(i32, tr), @as(i32, H) }, .bfloat16);
            const r_norm_nan = try arena.allocTensor(&.{ @as(i32, tr), @as(i32, H) }, .bfloat16);
            fillBf16(rx.hostSlice(u16).?, 0xDF10_0001, 1.1);
            fillBf16(rdf.hostSlice(u16).?, 0xDF10_0002, 0.45);
            fillBf16(rres.hostSlice(u16).?, 0xDF10_0003, 0.9);
            for (gap_rows) |gr| {
                @memset(rx.hostSlice(u16).?[gr * H .. (gr + 1) * H], qnan);
                @memset(rdf.hostSlice(u16).?[gr * dyn_row .. (gr + 1) * dyn_row], qnan);
                @memset(rres.hostSlice(u16).?[gr * H .. (gr + 1) * H], qnan);
            }
            @memset(r_res_out.hostSlice(u16).?, sentinel);
            @memset(r_norm_out.hostSlice(u16).?, sentinel);
            @memset(r_res_nan.hostSlice(u16).?, sentinel);
            @memset(r_norm_nan.hostSlice(u16).?, sentinel);
            @memset(rt_t.hostSlice(u32).?, 0xDEADBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNormRagged(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = rx,
                .base_w = base_w,
                .dyn_flat = rdf,
                .res = rres,
                .req_table = rt_t,
                .norm_w = norm_w,
                .res_out = r_res_out,
                .norm_out = r_norm_out,
            }, .{
                .requests = &reqs,
                .total_rows = tr,
                .h_dim = H,
                .ks_dim = KS,
                .gs_dim = GS,
                .eps = eps,
            });
            enc.end();
            _ = try cb.commitAndWait();

            // Verify encoder overwrote pre-poisoned req_table from validated requests.
            const rt_w = rt_t.hostSlice(u32).?;
            for (reqs, 0..) |r, bi| {
                try std.testing.expectEqual(r.place, rt_w[bi * 4 + 0]);
                try std.testing.expectEqual(r.row0, rt_w[bi * 4 + 1]);
                try std.testing.expectEqual(r.rows, rt_w[bi * 4 + 2]);
                try std.testing.expectEqual(r.pos, rt_w[bi * 4 + 3]);
            }

            // Gap rows in res_out/norm_out MUST remain untouched sentinel bits.
            const rx_s = rx.hostSlice(u16).?;
            const rdf_s = rdf.hostSlice(u16).?;
            const rres_s = rres.hostSlice(u16).?;
            const got_res = r_res_out.hostSlice(u16).?;
            const got_norm = r_norm_out.hostSlice(u16).?;
            for (gap_rows) |gr| {
                for (got_res[gr * H .. (gr + 1) * H]) |v| try std.testing.expectEqual(sentinel, v);
                for (got_norm[gr * H .. (gr + 1) * H]) |v| try std.testing.expectEqual(sentinel, v);
            }

            // 0-ULP compare each request slice against an independent solo `encodeDflash2DynConvRmsNorm`.
            for (reqs) |r| {
                const ql: usize = r.rows;
                const sx = try arena.allocTensor(&.{ 1, @as(i32, @intCast(ql)), @as(i32, H) }, .bfloat16);
                const sdf = try arena.allocTensor(&.{ 1, @as(i32, @intCast(ql)), @as(i32, 2 * KS), @as(i32, G) }, .bfloat16);
                const sres = try arena.allocTensor(&.{ 1, @as(i32, @intCast(ql)), @as(i32, H) }, .bfloat16);
                const sres_out = try arena.allocTensor(&.{ 1, @as(i32, @intCast(ql)), @as(i32, H) }, .bfloat16);
                const snorm_out = try arena.allocTensor(&.{ 1, @as(i32, @intCast(ql)), @as(i32, H) }, .bfloat16);
                @memcpy(sx.hostSlice(u16).?, rx_s[@as(usize, r.row0) * H .. (@as(usize, r.row0) + ql) * H]);
                @memcpy(sdf.hostSlice(u16).?, rdf_s[@as(usize, r.row0) * dyn_row .. (@as(usize, r.row0) + ql) * dyn_row]);
                @memcpy(sres.hostSlice(u16).?, rres_s[@as(usize, r.row0) * H .. (@as(usize, r.row0) + ql) * H]);

                var scb = try ctx.beginCommandBuffer(true);
                var senc = try scb.beginCompute();
                _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNorm(ctx.dev, &ctx.pipelines, &senc, .{
                    .x_in = sx,
                    .base_w = base_w,
                    .dyn_flat = sdf,
                    .res = sres,
                    .norm_w = norm_w,
                    .res_out = sres_out,
                    .norm_out = snorm_out,
                }, .{ .b_dim = 1, .lb_dim = r.rows, .h_dim = H, .ks_dim = KS, .gs_dim = GS, .eps = eps });
                senc.end();
                _ = try scb.commitAndWait();

                try std.testing.expectEqual(@as(usize, 0), countDiffU16(got_res[@as(usize, r.row0) * H .. (@as(usize, r.row0) + ql) * H], sres_out.hostSlice(u16).?));
                try std.testing.expectEqual(@as(usize, 0), countDiffU16(got_norm[@as(usize, r.row0) * H .. (@as(usize, r.row0) + ql) * H], snorm_out.hostSlice(u16).?));
            }

            // NaN isolation: poison request bi=1 (rows 3..11); verify NaN propagates in bi=1 while
            // requests bi=0,2,3 stay 0-ULP bit-equal and gap rows remain untouched.
            rx.hostSlice(u16).?[10 * H + 7] = qnan;
            rres.hostSlice(u16).?[3 * H + 3] = qnan;
            var cb_nan = try ctx.beginCommandBuffer(true);
            var enc_nan = try cb_nan.beginCompute();
            _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNormRagged(ctx.dev, &ctx.pipelines, &enc_nan, .{
                .x_in = rx,
                .base_w = base_w,
                .dyn_flat = rdf,
                .res = rres,
                .req_table = rt_t,
                .norm_w = norm_w,
                .res_out = r_res_nan,
                .norm_out = r_norm_nan,
            }, .{
                .requests = &reqs,
                .total_rows = tr,
                .h_dim = H,
                .ks_dim = KS,
                .gs_dim = GS,
                .eps = eps,
            });
            enc_nan.end();
            _ = try cb_nan.commitAndWait();

            const rn_res = r_res_nan.hostSlice(u16).?;
            const rn_norm = r_norm_nan.hostSlice(u16).?;
            var bi1_res_nan = false;
            var bi1_norm_nan = false;
            for (rn_res[3 * H .. 11 * H]) |v| {
                if ((v & 0x7FFF) > 0x7F80) {
                    bi1_res_nan = true;
                    break;
                }
            }
            for (rn_norm[3 * H .. 11 * H]) |v| {
                if ((v & 0x7FFF) > 0x7F80) {
                    bi1_norm_nan = true;
                    break;
                }
            }
            try std.testing.expect(bi1_res_nan);
            try std.testing.expect(bi1_norm_nan);
            try std.testing.expectEqual(@as(usize, 0), countDiffU16(rn_res[0 .. 2 * H], got_res[0 .. 2 * H]));
            try std.testing.expectEqual(@as(usize, 0), countDiffU16(rn_norm[0 .. 2 * H], got_norm[0 .. 2 * H]));
            try std.testing.expectEqual(@as(usize, 0), countDiffU16(rn_res[11 * H .. 18 * H], got_res[11 * H .. 18 * H]));
            try std.testing.expectEqual(@as(usize, 0), countDiffU16(rn_norm[11 * H .. 18 * H], got_norm[11 * H .. 18 * H]));
            for (gap_rows) |gr| {
                for (rn_res[gr * H .. (gr + 1) * H]) |v| try std.testing.expectEqual(sentinel, v);
                for (rn_norm[gr * H .. (gr + 1) * H]) |v| try std.testing.expectEqual(sentinel, v);
            }
            std.debug.print("[qwen4_model 0-ULP] dflash2_dyn_conv_rmsnorm_ragged: 4 ragged reqs + gap + NaN isolation PASS\n", .{});
        }
    }

    // 2. DFlash2TargetTapCore (mean, sum, stream0 across all 5 tap slots)
    {
        try arena.reset();
        const M: u32 = 13;
        const HC: u32 = 4;
        const H: u32 = 256;
        const NUM_TAPS: u32 = 5;
        const h_streams = try arena.allocTensor(&.{ @as(i32, M), @as(i32, HC), @as(i32, H) }, .bfloat16);
        const tap_out = try arena.allocTensor(&.{ @as(i32, M), @as(i32, NUM_TAPS * H) }, .bfloat16);
        fillBf16(h_streams.hostSlice(u16).?, 0xDF02_0001, 0.9);

        inline for ([_]qwen4_model.dispatch.TargetTapMode{ .mean, .sum, .stream0 }) |mode| {
            @memset(tap_out.hostSlice(u16).?, 0);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            for (0..NUM_TAPS) |ti| {
                _ = try qwen4_model.dispatch.encodeDflash2TargetTap(ctx.dev, &ctx.pipelines, &enc, .{
                    .h_streams = h_streams,
                    .tap_out = tap_out,
                }, .{
                    .m_rows = M,
                    .hc_count = HC,
                    .h_dim = H,
                    .num_taps = NUM_TAPS,
                    .tap_idx = @intCast(ti),
                    .mode = mode,
                });
            }
            enc.end();
            _ = try cb.commitAndWait();

            const hs = h_streams.hostSlice(u16).?;
            const out_s = tap_out.hostSlice(u16).?;
            var bad: usize = 0;
            for (0..M) |m| {
                for (0..H) |c| {
                    var acc: f32 = 0.0;
                    switch (mode) {
                        .mean => {
                            for (0..HC) |s| acc += bf16ToF32(hs[(m * HC + s) * H + c]);
                            acc /= @as(f32, @floatFromInt(HC));
                        },
                        .sum => {
                            for (0..HC) |s| acc += bf16ToF32(hs[(m * HC + s) * H + c]);
                        },
                        .stream0 => acc = bf16ToF32(hs[(m * HC) * H + c]),
                    }
                    const exp = f32ToBf16Rne(acc);
                    for (0..NUM_TAPS) |ti| {
                        if (out_s[(m * NUM_TAPS + ti) * H + c] != exp) bad += 1;
                    }
                }
            }
            std.debug.print("[qwen4_model 0-ULP] dflash2_target_tap_{s}: bit_mismatches={d}\n", .{ @tagName(mode), bad });
            try std.testing.expectEqual(@as(usize, 0), bad);
        }
    }

    // 3. PleGatherCore x6 (`{host_toks, device_ids}` x `{BF16, HINT4L G16, HINT4XL G16M8}`)
    {
        try arena.reset();
        const B: u32 = 3;
        const W: u32 = 5;
        const TOTAL_TOKS: u32 = B * W;
        const NGRAM_SZ: u32 = 3;
        const HPN: u32 = 4;
        const N_HEADS: u32 = (NGRAM_SZ - 1) * HPN; // 8 heads
        const DIM: u32 = 128;
        const EOS: u32 = 151645;

        const nh = try qwen4.ple_hash.NgramHash.init(151936, NGRAM_SZ, HPN, 64, 16, 42, 0, EOS);
        const total_rows: usize = @intCast(nh.total_rows);

        // Prepare identical logical token sequences in BOTH host window and device_ids+prev_hist form!
        const toks_t = try arena.allocTensor(&.{ @as(i32, TOTAL_TOKS), @as(i32, NGRAM_SZ) }, .uint32);
        const ids_2d_t = try arena.allocTensor(&.{ @as(i32, B), @as(i32, W) }, .int32);
        const prev_hist_t = try arena.allocTensor(&.{ @as(i32, B), @as(i32, NGRAM_SZ - 1) }, .uint32);
        const params_t = try arena.allocTensor(&.{81}, .int64);
        const out_host_t = try arena.allocTensor(&.{ @as(i32, TOTAL_TOKS), @as(i32, N_HEADS), @as(i32, DIM) }, .bfloat16);
        const out_dev_t = try arena.allocTensor(&.{ @as(i32, TOTAL_TOKS), @as(i32, N_HEADS), @as(i32, DIM) }, .bfloat16);

        const prev_s = prev_hist_t.hostSlice(u32).?;
        const ids_s = ids_2d_t.hostSlice(i32).?;
        const toks_s = toks_t.hostSlice(u32).?;
        // Lane 0: includes EOS in prev_hist to test EOS cut propagation; Lanes 1..2: normal tokens
        prev_s[0] = 100;
        prev_s[1] = EOS;
        prev_s[2] = 200;
        prev_s[3] = 201;
        prev_s[4] = 300;
        prev_s[5] = 301;
        for (0..B) |bi| {
            for (0..W) |ti| {
                const tok: u32 = if (bi == 1 and ti == 2) EOS else @intCast(1000 + bi * 100 + ti * 7);
                ids_s[bi * W + ti] = @intCast(tok);
                const t_flat = bi * W + ti;
                toks_s[t_flat * NGRAM_SZ + 0] = tok;
                for (1..NGRAM_SZ) |pos| {
                    toks_s[t_flat * NGRAM_SZ + pos] = if (ti >= pos)
                        @intCast(ids_s[bi * W + ti - pos])
                    else
                        prev_s[bi * (NGRAM_SZ - 1) + (NGRAM_SZ - 1) + ti - pos];
                }
            }
        }

        // Test all 5 formats: BF16 (256 B/row), HINT4L (72 B/row), HINT4XL (76 B/row), Q4-G32 (80 B/row),
        // and HINT4v2 s16d16 (76 B/row)
        const formats = [_]struct { fmt: qwen4_model.dispatch.PleRowFormat, row_bytes: usize }{
            .{ .fmt = .bf16, .row_bytes = DIM * 2 },
            .{ .fmt = .hint4l_g16, .row_bytes = 72 },
            .{ .fmt = .hint4xl_g16_m8, .row_bytes = 76 },
            .{ .fmt = .q4_g32, .row_bytes = 80 },
            .{ .fmt = .hint4v2_s16d16, .row_bytes = 76 },
        };

        // Wrap largest table size as uint64 [pages, 512] (4096 B/page)
        const max_bytes = total_rows * (DIM * 2);
        const pages = (max_bytes + 4095) / 4096;
        const table_t = try arena.allocTensor(&.{ @as(i32, @intCast(pages)), 512 }, .uint64);

        for (formats) |fspec| {
            const raw_bytes = std.mem.sliceAsBytes(table_t.hostSlice(u64).?);
            var rng = std.Random.DefaultPrng.init(@as(u64, 0x501E_0000) + @as(u64, @intFromEnum(fspec.fmt)));
            const r = rng.random();
            if (fspec.fmt == .bf16) {
                const u16s = std.mem.bytesAsSlice(u16, raw_bytes[0 .. total_rows * fspec.row_bytes]);
                fillBf16(u16s, 0x501E_BF16, 1.5);
            } else {
                // Fill valid HINT4L / HINT4XL rows (nibble bytes + selector/meta + f32 scale)
                for (0..total_rows) |row_i| {
                    const row = raw_bytes[row_i * fspec.row_bytes .. (row_i + 1) * fspec.row_bytes];
                    for (row[0..64]) |*b| b.* = r.int(u8);
                    if (fspec.fmt == .hint4l_g16) {
                        std.mem.writeInt(u32, row[64..68], r.int(u32), .little);
                        const sc: f32 = 0.01 + r.float(f32) * 0.05;
                        std.mem.writeInt(u32, row[68..72], @bitCast(sc), .little);
                    } else if (fspec.fmt == .hint4xl_g16_m8 or fspec.fmt == .hint4v2_s16d16) {
                        for (row[64..72]) |*m| m.* = r.int(u8);
                        const sc: f32 = 0.01 + r.float(f32) * 0.05;
                        std.mem.writeInt(u32, row[72..76], @bitCast(sc), .little);
                    } else {
                        // Q4-G32 80 B/row: 64 B packed nibbles + 4x bf16 scales + 4x bf16 biases
                        for (0..4) |g| {
                            const sc: f32 = 0.01 + r.float(f32) * 0.2;
                            const bi: f32 = (r.float(f32) - 0.5) * 0.4;
                            std.mem.writeInt(u16, row[64 + g * 2 ..][0..2], qs.f32ToBf16(sc), .little);
                            std.mem.writeInt(u16, row[72 + g * 2 ..][0..2], qs.f32ToBf16(bi), .little);
                        }
                    }
                }
            }

            const ps = params_t.hostSlice(i64).?;
            @memset(ps, 0);
            ps[0] = TOTAL_TOKS;
            ps[1] = N_HEADS;
            ps[2] = HPN;
            ps[3] = NGRAM_SZ;
            ps[4] = EOS;
            ps[5] = DIM;
            ps[6] = @intCast(fspec.row_bytes);
            ps[7] = @intFromEnum(fspec.fmt);
            for (0..NGRAM_SZ) |k| ps[8 + k] = nh.multipliers[k];
            for (0..N_HEADS) |h| {
                ps[16 + h] = nh.vocab[h];
                ps[48 + h] = nh.offsets[h];
            }
            ps[80] = W;

            @memset(out_host_t.hostSlice(u16).?, 0xDEAD);
            @memset(out_dev_t.hostSlice(u16).?, 0xBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
                .table = table_t,
                .toks = toks_t,
                .params_i64 = params_t,
                .out = out_host_t,
            }, .{ .total_tokens = TOTAL_TOKS, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .format = fspec.fmt });
            _ = try qwen4_model.dispatch.encodePleGatherDevice(ctx.dev, &ctx.pipelines, &enc, .{
                .table = table_t,
                .ids_2d = ids_2d_t,
                .prev_hist = prev_hist_t,
                .params_i64 = params_t,
                .out = out_dev_t,
            }, .{ .total_tokens = TOTAL_TOKS, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .w_len = W, .format = fspec.fmt });
            enc.end();
            _ = try cb.commitAndWait();

            // 1) Host-toks vs Device-ids MUST be 0-ULP bit-identical!
            const h_vs_d = countDiffU16(out_host_t.hostSlice(u16).?, out_dev_t.hostSlice(u16).?);
            std.debug.print("[qwen4_model 0-ULP] ple_gather_{s} (host vs dev): bit_mismatches={d}\n", .{ @tagName(fspec.fmt), h_vs_d });
            try std.testing.expectEqual(@as(usize, 0), h_vs_d);

            // 2) For BF16, Q4-G32, and HINT4v2 (s16d16), also verify exact 0-ULP bit-for-bit match against CPU `NgramHash.rowIds` + decoder!
            if (fspec.fmt == .bf16 or fspec.fmt == .q4_g32 or fspec.fmt == .hint4v2_s16d16) {
                const out_s = out_host_t.hostSlice(u16).?;
                var cpu_bad: usize = 0;
                var lane_ids_u32: [W]u32 = undefined;
                var lane_rows: [W * N_HEADS]i64 = undefined;
                var exp_row: [DIM]u16 = undefined;
                for (0..B) |bi| {
                    for (0..W) |ti| lane_ids_u32[ti] = @intCast(ids_s[bi * W + ti]);
                    const prev_lane = prev_s[bi * (NGRAM_SZ - 1) .. (bi + 1) * (NGRAM_SZ - 1)];
                    nh.rowIds(prev_lane, &lane_ids_u32, &lane_rows);
                    for (0..W) |ti| {
                        const t_flat = bi * W + ti;
                        for (0..N_HEADS) |h| {
                            const row_id: usize = @intCast(lane_rows[ti * N_HEADS + h]);
                            const row_raw = raw_bytes[row_id * fspec.row_bytes .. (row_id + 1) * fspec.row_bytes];
                            const got = out_s[(t_flat * N_HEADS + h) * DIM .. (t_flat * N_HEADS + h + 1) * DIM];
                            if (fspec.fmt == .bf16) {
                                const row_u16 = std.mem.bytesAsSlice(u16, row_raw);
                                cpu_bad += countDiffU16(row_u16, got);
                            } else if (fspec.fmt == .hint4v2_s16d16) {
                                try qwen4.ple_storage.decodePleRowBf16(.hint4v2_s16d16, row_raw, &.{}, &.{}, 0, &exp_row);
                                cpu_bad += countDiffU16(&exp_row, got);
                            } else {
                                for (0..DIM) |di| {
                                    const g = di >> 5;
                                    const cb_byte = row_raw[di >> 1];
                                    const code: f32 = @floatFromInt(if ((di & 1) == 0) (cb_byte & 0xF) else (cb_byte >> 4));
                                    const sc = bf16ToF32(std.mem.readInt(u16, row_raw[64 + g * 2 ..][0..2], .little));
                                    const bi_v = bf16ToF32(std.mem.readInt(u16, row_raw[72 + g * 2 ..][0..2], .little));
                                    exp_row[di] = qs.f32ToBf16(code * sc + bi_v);
                                }
                                cpu_bad += countDiffU16(&exp_row, got);
                            }
                        }
                    }
                }
                std.debug.print("[qwen4_model 0-ULP] ple_gather_{s} vs CPU NgramHash oracle: bit_mismatches={d}\n", .{ @tagName(fspec.fmt), cpu_bad });
                try std.testing.expectEqual(@as(usize, 0), cpu_bad);
            }
        }

        // 3) Real multi-shard SafeTensors load test for `oQ4e` sharded Q4-G32 PLE:
        //    `language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{0,1}.{weight,scales,biases}`
        {
            const tmp_dir = "/tmp/qwen4-oq4e-sharded-ple-test";
            const io = std.testing.io;
            const cwd = std.Io.Dir.cwd();
            cwd.deleteTree(io, tmp_dir) catch {};
            try cwd.createDirPath(io, tmp_dir);
            defer cwd.deleteTree(io, tmp_dir) catch {};

            const r0: usize = 64;
            const r1: usize = total_rows - r0;
            const sh_rows = [_]usize{ r0, r1 };
            var ref_rows = try std.testing.allocator.alloc(u8, total_rows * 80);
            defer std.testing.allocator.free(ref_rows);

            var rng_sh = std.Random.DefaultPrng.init(0x0004_E320);
            const rsh = rng_sh.random();
            var raw_blob: std.ArrayList(u8) = .empty;
            defer raw_blob.deinit(std.testing.allocator);
            var hdr_json: std.ArrayList(u8) = .empty;
            defer hdr_json.deinit(std.testing.allocator);
            try hdr_json.appendSlice(std.testing.allocator, "{");

            var row_cursor: usize = 0;
            var first_key = true;
            for (sh_rows, 0..) |nr, si| {
                const w_bytes = try std.testing.allocator.alloc(u8, nr * 64);
                defer std.testing.allocator.free(w_bytes);
                const s_bytes = try std.testing.allocator.alloc(u8, nr * 8);
                defer std.testing.allocator.free(s_bytes);
                const b_bytes = try std.testing.allocator.alloc(u8, nr * 8);
                defer std.testing.allocator.free(b_bytes);
                for (0..nr) |ri| {
                    for (w_bytes[ri * 64 .. (ri + 1) * 64]) |*v| v.* = rsh.int(u8);
                    for (0..4) |g| {
                        const sc = qs.f32ToBf16(0.02 + rsh.float(f32) * 0.15);
                        const bi = qs.f32ToBf16((rsh.float(f32) - 0.5) * 0.3);
                        std.mem.writeInt(u16, s_bytes[ri * 8 + g * 2 ..][0..2], sc, .little);
                        std.mem.writeInt(u16, b_bytes[ri * 8 + g * 2 ..][0..2], bi, .little);
                    }
                    const dst_row = ref_rows[(row_cursor + ri) * 80 ..][0..80];
                    @memcpy(dst_row[0..64], w_bytes[ri * 64 ..][0..64]);
                    @memcpy(dst_row[64..72], s_bytes[ri * 8 ..][0..8]);
                    @memcpy(dst_row[72..80], b_bytes[ri * 8 ..][0..8]);
                }
                row_cursor += nr;

                const specs = .{
                    .{ "weight", "U32", 16, w_bytes },
                    .{ "scales", "BF16", 4, s_bytes },
                    .{ "biases", "BF16", 4, b_bytes },
                };
                inline for (specs) |sp| {
                    const off0 = raw_blob.items.len;
                    try raw_blob.appendSlice(std.testing.allocator, sp[3]);
                    const off1 = raw_blob.items.len;
                    if (!first_key) try hdr_json.append(std.testing.allocator, ',');
                    first_key = false;
                    var kb: [256]u8 = undefined;
                    const entry_str = try std.fmt.bufPrint(
                        &kb,
                        "\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{d}.{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}",
                        .{ si, sp[0], sp[1], nr, sp[2], off0, off1 },
                    );
                    try hdr_json.appendSlice(std.testing.allocator, entry_str);
                }
            }
            try hdr_json.appendSlice(std.testing.allocator, "}");

            const st_path = tmp_dir ++ "/model.safetensors";
            {
                const f = try cwd.createFile(io, st_path, .{});
                defer f.close(io);
                var len_le: [8]u8 = undefined;
                std.mem.writeInt(u64, &len_le, hdr_json.items.len, .little);
                try f.writePositionalAll(io, &len_le, 0);
                try f.writePositionalAll(io, hdr_json.items, 8);
                try f.writePositionalAll(io, raw_blob.items, 8 + hdr_json.items.len);
            }

            var ckpt_idx = try qwen4.checkpoint_loader.indexCheckpointDir(std.testing.allocator, tmp_dir);
            defer ckpt_idx.deinit();

            const lbase = "language_model.model.layers.1";
            const plan_res = (try qwen4.metal_weights.planWrappedPleTableAny(&ckpt_idx, lbase)).?;
            const load_res = (try qwen4.metal_weights.loadWrappedPleTableAny(&arena, &ckpt_idx, lbase)).?;
            try std.testing.expectEqual(qwen4.metal_weights.WrappedPleFormat.q4_g32, plan_res.format);
            try std.testing.expectEqual(qwen4.metal_weights.WrappedPleFormat.q4_g32, load_res.format);
            try std.testing.expectEqual(@as(u64, 80), plan_res.row_bytes);
            try std.testing.expectEqual(@as(u64, 80), load_res.row_bytes);
            try std.testing.expectEqual(@as(u32, 2), load_res.shard_count);
            try std.testing.expectEqual(plan_res.table.nbytes(), load_res.table.nbytes());

            // Verify loaded table bytes match interleaved ref_rows identically & GPU gather is 0-ULP!
            const loaded_bytes = std.mem.sliceAsBytes(load_res.table.hostSlice(u64).?)[0 .. total_rows * 80];
            try std.testing.expectEqualSlices(u8, ref_rows, loaded_bytes);

            const ps = params_t.hostSlice(i64).?;
            ps[6] = 80;
            ps[7] = @intFromEnum(qwen4_model.dispatch.PleRowFormat.q4_g32);
            @memset(out_host_t.hostSlice(u16).?, 0xDEAD);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
                .table = load_res.table,
                .toks = toks_t,
                .params_i64 = params_t,
                .out = out_host_t,
            }, .{ .total_tokens = TOTAL_TOKS, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .format = .q4_g32 });
            enc.end();
            _ = try cb.commitAndWait();

            const out_s = out_host_t.hostSlice(u16).?;
            var sh_bad: usize = 0;
            var lane_ids_u32: [W]u32 = undefined;
            var lane_rows: [W * N_HEADS]i64 = undefined;
            var exp_row: [DIM]u16 = undefined;
            for (0..B) |bi| {
                for (0..W) |ti| lane_ids_u32[ti] = @intCast(ids_s[bi * W + ti]);
                const prev_lane = prev_s[bi * (NGRAM_SZ - 1) .. (bi + 1) * (NGRAM_SZ - 1)];
                nh.rowIds(prev_lane, &lane_ids_u32, &lane_rows);
                for (0..W) |ti| {
                    const t_flat = bi * W + ti;
                    for (0..N_HEADS) |h| {
                        const row_id: usize = @intCast(lane_rows[ti * N_HEADS + h]);
                        const row_raw = ref_rows[row_id * 80 .. (row_id + 1) * 80];
                        for (0..DIM) |di| {
                            const g = di >> 5;
                            const cb_b = row_raw[di >> 1];
                            const code: f32 = @floatFromInt(if ((di & 1) == 0) (cb_b & 0xF) else (cb_b >> 4));
                            const sc = bf16ToF32(std.mem.readInt(u16, row_raw[64 + g * 2 ..][0..2], .little));
                            const bi_v = bf16ToF32(std.mem.readInt(u16, row_raw[72 + g * 2 ..][0..2], .little));
                            exp_row[di] = qs.f32ToBf16(code * sc + bi_v);
                        }
                        const got = out_s[(t_flat * N_HEADS + h) * DIM .. (t_flat * N_HEADS + h + 1) * DIM];
                        sh_bad += countDiffU16(&exp_row, got);
                    }
                }
            }
            std.debug.print("[qwen4_model 0-ULP] oQ4e multi-shard SafeTensors PLE (shards.0..1) -> GPU gather: bit_mismatches={d}\n", .{sh_bad});
            try std.testing.expectEqual(@as(usize, 0), sh_bad);
        }
    }
}

test "qwen4_model: GPU ple_gather HINT4v2 s16d16 exhaustive (sel, code) SHA-256 matches HalfBitsShiftLut.table()" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const DIM: u32 = 128;
    const NGRAM_SZ: u32 = 2;
    const EOS: u32 = 99999;
    const n_sel: usize = 256;
    const row_bytes: usize = 76;
    const want_sha_hex = "0e7a84528fea7ce9a4a66a2f9001367d61b5b54fcf74aed8bb216321232f629e";

    const table_t = try arena.allocTensor(&.{ 16, 512 }, .uint64);
    const params_t = try arena.allocTensor(&.{81}, .int64);

    // Pack all (256 x 16) pairs into `n_rows = 32` rows of 128 elements (8 groups of 16 codes per row),
    // with `sc = 1.0f` so every GPU BF16 output is the exact integer level in [-127, 127].
    const n_rows: usize = n_sel / 8;
    const raw_bytes = std.mem.sliceAsBytes(table_t.hostSlice(u64).?);
    @memset(raw_bytes[0 .. n_rows * row_bytes], 0);
    for (0..n_rows) |ri| {
        const row = raw_bytes[ri * row_bytes .. (ri + 1) * row_bytes];
        for (0..8) |g| {
            // Codes 0..15 in group `g` (8 packed bytes per group).
            for (0..8) |pb| {
                const c0: u8 = @intCast(pb * 2);
                const c1: u8 = @intCast(pb * 2 + 1);
                row[g * 8 + pb] = c0 | (c1 << 4);
            }
            const sel: u32 = @intCast(ri * 8 + g);
            row[64 + g] = @intCast(sel);
        }
        const one_bits: u32 = @bitCast(@as(f32, 1.0));
        std.mem.writeInt(u32, row[72..76], one_bits, .little);
    }

    // Identity hash: 1 head, multiplier[0]=1, vocab[0]=n_rows, offset[0]=0 -> token `ri` maps to row `ri`.
    const toks_t = try arena.allocTensor(&.{ @as(i32, @intCast(n_rows)), NGRAM_SZ }, .uint32);
    const out_t = try arena.allocTensor(&.{ @as(i32, @intCast(n_rows)), 1, DIM }, .bfloat16);
    const toks_s = toks_t.hostSlice(u32).?;
    for (0..n_rows) |ri| {
        toks_s[ri * NGRAM_SZ + 0] = @intCast(ri);
        toks_s[ri * NGRAM_SZ + 1] = 0;
    }
    const ps = params_t.hostSlice(i64).?;
    @memset(ps, 0);
    ps[0] = @intCast(n_rows);
    ps[1] = 1; // n_heads
    ps[2] = 1; // heads_per_ngram
    ps[3] = NGRAM_SZ;
    ps[4] = EOS;
    ps[5] = DIM;
    ps[6] = @intCast(row_bytes);
    ps[7] = @intFromEnum(qwen4_model.dispatch.PleRowFormat.hint4v2_s16d16);
    ps[8] = 1; // multipliers[0]
    ps[9] = 0; // multipliers[1]
    ps[16] = @intCast(n_rows); // vocab[0]
    ps[48] = 0; // offset[0]
    ps[80] = @intCast(n_rows);

    @memset(out_t.hostSlice(u16).?, 0xDEAD);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
        .table = table_t,
        .toks = toks_t,
        .params_i64 = params_t,
        .out = out_t,
    }, .{ .total_tokens = @intCast(n_rows), .n_heads = 1, .dim = DIM, .ngram_sz = NGRAM_SZ, .format = .hint4v2_s16d16 });
    enc.end();
    _ = try cb.commitAndWait();

    const got_bf16 = out_t.hostSlice(u16).?;
    var gpu_table: [256 * 16]u8 = undefined;
    var cpu_table: [256 * 16]u8 = undefined;
    const n_entries = n_sel * 16;
    var diffs: usize = 0;
    for (0..n_sel) |sel| {
        for (0..16) |code| {
            const idx = sel * 16 + code;
            const gpu_f = bf16ToF32(got_bf16[idx]);
            try std.testing.expect(std.math.isFinite(gpu_f) and gpu_f == @trunc(gpu_f) and gpu_f >= -128.0 and gpu_f <= 127.0);
            const gpu_i8: i8 = @intFromFloat(gpu_f);
            const cpu_i8: i8 = qwen4.ple_storage.decodeHint4v2S16D16Level(@intCast(sel), @intCast(code));
            const exp_bf16 = qs.f32ToBf16(@as(f32, @floatFromInt(cpu_i8)));
            if (gpu_i8 != cpu_i8 or got_bf16[idx] != exp_bf16) diffs += 1;
            gpu_table[idx] = @bitCast(gpu_i8);
            cpu_table[idx] = @bitCast(cpu_i8);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);

    var gpu_digest: [32]u8 = undefined;
    var cpu_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(gpu_table[0..n_entries], &gpu_digest, .{});
    std.crypto.hash.sha2.Sha256.hash(cpu_table[0..n_entries], &cpu_digest, .{});
    const gpu_hex = std.fmt.bytesToHex(gpu_digest, .lower);
    const cpu_hex = std.fmt.bytesToHex(cpu_digest, .lower);
    try std.testing.expectEqualStrings(want_sha_hex, &gpu_hex);
    try std.testing.expectEqualStrings(want_sha_hex, &cpu_hex);
}

test "qwen4 single-CommandBuffer E2E GPU step: BOTH routes/hint8 AND routes/oq4e (cmd_bufs==1, drains==0, CallTelemetry)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const M: u32 = 4;
    const H: u32 = 256;
    const HC: u32 = 4;
    const E: u32 = 64;
    const TOPK: u32 = 4;
    const VOCAB: u32 = 512;
    const NGRAM_SZ: u32 = 3;
    const HPN: u32 = 2;
    const N_HEADS: u32 = (NGRAM_SZ - 1) * HPN; // 4
    const PLE_DIM: u32 = 128;

    // Not the served sizes: a small model with an oracle on the host.
    const cfg: qwen4.config.Config = .{
        .model_type = "qwen4_moe",
        .pack_format = .hint8,
        .vocab_size = VOCAB,
        .hidden_size = H,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .max_position_embeddings = 4096,
        .full_attention_interval = 2, // layer 0 = GDN, layer 1 = Full QSA
        .hc_count = HC,
        .has_ple = true,
        .num_experts = E,
        .num_experts_per_tok = TOPK,
        .moe_intermediate_size = H,
        .shared_expert_intermediate_size = H,
        .hint8 = .{ .enabled = true, .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
        .affine = .{ .enabled = true, .bits = 4, .group_size = 64 },
    };

    // Shared PLE buffers
    const nh = try qwen4.ple_hash.NgramHash.init(VOCAB, NGRAM_SZ, HPN, 32, 16, 42, 0, 500);
    const total_rows: usize = @intCast(nh.total_rows);
    const pages = (total_rows * (PLE_DIM * 2) + 4095) / 4096;
    const ple_table = try arena.allocTensor(&.{ @as(i32, @intCast(pages)), 512 }, .uint64);
    fillBf16(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(ple_table.hostSlice(u64).?)), 0xE2E0_0001, 0.5);
    const ple_toks = try arena.allocTensor(&.{ @as(i32, M), @as(i32, NGRAM_SZ) }, .uint32);
    for (ple_toks.hostSlice(u32).?, 0..) |*t, i| t.* = @intCast((i * 17 + 5) % (VOCAB - 20));
    const ple_params = try arena.allocTensor(&.{81}, .int64);
    const ps = ple_params.hostSlice(i64).?;
    @memset(ps, 0);
    ps[0] = M;
    ps[1] = N_HEADS;
    ps[2] = HPN;
    ps[3] = NGRAM_SZ;
    ps[4] = 500;
    ps[5] = PLE_DIM;
    ps[6] = PLE_DIM * 2;
    ps[7] = 0;
    for (0..NGRAM_SZ) |k| ps[8 + k] = nh.multipliers[k];
    for (0..N_HEADS) |h| {
        ps[16 + h] = nh.vocab[h];
        ps[48 + h] = nh.offsets[h];
    }
    ps[80] = M;
    const ple_out = try arena.allocTensor(&.{ @as(i32, M), @as(i32, N_HEADS), @as(i32, PLE_DIM) }, .bfloat16);

    // Shared HC, GDN, QSA, Router buffers
    const h_in = try arena.allocTensor(&.{ @as(i32, M), @as(i32, HC), @as(i32, H) }, .bfloat16);
    const br_out = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .bfloat16);
    const inj_w = try arena.allocTensor(&.{ @as(i32, M), @as(i32, HC) }, .bfloat16);
    const mix_w = try arena.allocTensor(&.{ @as(i32, M), @as(i32, HC) }, .float32);
    const norm_w = try arena.allocTensor(&.{ @as(i32, HC), @as(i32, H) }, .bfloat16);
    const h_next = try arena.allocTensor(&.{ @as(i32, M), @as(i32, HC), @as(i32, H) }, .bfloat16);
    const mixed_out = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .bfloat16);
    fillBf16(h_in.hostSlice(u16).?, 0xE2E0_0002, 0.5);
    fillBf16(br_out.hostSlice(u16).?, 0xE2E0_0003, 0.3);
    fillBf16(inj_w.hostSlice(u16).?, 0xE2E0_0004, 0.5);
    @memset(mix_w.hostSlice(f32).?, 0.25);
    fillBf16(norm_w.hostSlice(u16).?, 0xE2E0_0005, 1.0);

    const hc_bind: qwen4.routes.gpu_step.HcMixStepBinding = .{
        .h_in = h_in,
        .branch_out = br_out,
        .inj_w = inj_w,
        .mix_w = mix_w,
        .norm_w = norm_w,
        .h_next = h_next,
        .mixed_out = mixed_out,
        .eps = 1e-6,
    };

    // GDN layer 0
    const gdn_q = try arena.allocTensor(&.{ 1, @as(i32, M), 2, 64 }, .bfloat16);
    const gdn_k = try arena.allocTensor(&.{ 1, @as(i32, M), 2, 64 }, .bfloat16);
    const gdn_v = try arena.allocTensor(&.{ 1, @as(i32, M), 4, 64 }, .bfloat16);
    const gdn_g = try arena.allocTensor(&.{ 1, @as(i32, M), 4 }, .float32);
    const gdn_b = try arena.allocTensor(&.{ 1, @as(i32, M), 4 }, .float32);
    const gdn_st = try arena.allocTensor(&.{ 1, 4, 64, 64 }, .float32);
    const gdn_y = try arena.allocTensor(&.{ 1, @as(i32, M), 4, 64 }, .bfloat16);
    fillBf16(gdn_q.hostSlice(u16).?, 0xE2E0_0010, 0.4);
    fillBf16(gdn_k.hostSlice(u16).?, 0xE2E0_0011, 0.4);
    fillBf16(gdn_v.hostSlice(u16).?, 0xE2E0_0012, 0.4);
    @memset(gdn_g.hostSlice(f32).?, -0.1);
    @memset(gdn_b.hostSlice(f32).?, 0.2);
    @memset(gdn_st.hostSlice(f32).?, 0.0);

    // QSA layer 1 (`QSA_IDX_DIM=128`, `q_idx [H_idx, S, 128]`, `k_pool [NB, 128]`, `scores [S, NB]`, `ids [S, K]`)
    const qsa_q = try arena.allocTensor(&.{ 4, @as(i32, M), 128 }, .bfloat16);
    const qsa_k = try arena.allocTensor(&.{ 16, 128 }, .bfloat16);
    const qsa_sc = try arena.allocTensor(&.{ @as(i32, M), 16 }, .float32);
    const qsa_ids = try arena.allocTensor(&.{ @as(i32, M), @as(i32, turbonax_qsa.bf16.QSA_SELECT_K) }, .int32);
    fillBf16(qsa_q.hostSlice(u16).?, 0xE2E0_0020, 0.4);
    fillBf16(qsa_k.hostSlice(u16).?, 0xE2E0_0021, 0.4);

    // General BF16 router + stock MLX top-K softmax
    const r_wr = try arena.allocTensor(&.{ @as(i32, H), @as(i32, E) }, .bfloat16);
    const r_wsg = try arena.allocTensor(&.{@as(i32, H)}, .bfloat16);
    const r_logits = try arena.allocTensor(&.{ @as(i32, M), @as(i32, E) }, .bfloat16);
    const r_inds = try arena.allocTensor(&.{@as(i32, M * TOPK)}, .uint32);
    const r_scores = try arena.allocTensor(&.{@as(i32, M * TOPK)}, .bfloat16);
    const r_sg = try arena.allocTensor(&.{@as(i32, M)}, .bfloat16);
    fillBf16(r_wr.hostSlice(u16).?, 0xE2E0_0030, 0.3);
    fillBf16(r_wsg.hostSlice(u16).?, 0xE2E0_0031, 0.3);
    const router_spec: qwen4.routes.gpu_step.RouterStepBinding = .{
        .x_in = mixed_out,
        .w_r = r_wr,
        .w_sg = r_wsg,
        .logits = r_logits,
        .inds = r_inds,
        .scores = r_scores,
        .sg_logit = r_sg,
        .topk = TOPK,
    };

    const ple_bind: qwen4.routes.gpu_step.PleStepBinding = .{
        .table = ple_table,
        .toks = ple_toks,
        .params_i64 = ple_params,
        .out = ple_out,
        .total_tokens = M,
        .n_heads = N_HEADS,
        .dim = PLE_DIM,
        .ngram_sz = NGRAM_SZ,
        .format = .bf16,
    };

    // 1. Live single-CommandBuffer `routes/hint8` step
    {
        const TA: u32 = M * 2;
        const moe_offs = try arena.allocTensor(&.{3}, .uint32);
        const moe_toks = try arena.allocTensor(&.{@as(i32, TA)}, .uint32);
        const moe_rws = try arena.allocTensor(&.{@as(i32, TA)}, .float32);
        moe_offs.hostSlice(u32).?[0] = 0;
        moe_offs.hostSlice(u32).?[1] = M;
        moe_offs.hostSlice(u32).?[2] = TA;
        for (0..M) |r| {
            moe_toks.hostSlice(u32).?[r] = @intCast(r);
            moe_toks.hostSlice(u32).?[M + r] = @intCast(r);
            moe_rws.hostSlice(f32).?[r] = 0.6;
            moe_rws.hostSlice(f32).?[M + r] = 0.4;
        }
        const xq = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .int8);
        const xs = try arena.allocTensor(&.{ 1, @as(i32, M) }, .float32);
        const mwq = try arena.allocTensor(&.{ @as(i32, 2 * H), @as(i32, H) }, .int8);
        const mws = try arena.allocTensor(&.{ 1, @as(i32, 2 * H) }, .float32);
        const my1 = try arena.allocTensor(&.{ @as(i32, TA), @as(i32, H) }, .bfloat16);
        const my2_acc = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .int32);
        const my2_hi = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .int32);
        const my2_ovf = try arena.allocTensor(&.{1}, .uint32);
        const my2_rovf = try arena.allocTensor(&.{1}, .uint32);
        const m_shared = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .bfloat16);
        const my2_fin = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .bfloat16);
        @memset(xq.hostSlice(i8).?, 7);
        @memset(xs.hostSlice(f32).?, 0.02);
        @memset(mwq.hostSlice(i8).?, 3);
        @memset(mws.hostSlice(f32).?, 0.01);
        @memset(my2_acc.hostSlice(i32).?, 0);
        @memset(my2_hi.hostSlice(i32).?, 0);
        @memset(my2_ovf.hostSlice(u32).?, 0);
        @memset(my2_rovf.hostSlice(u32).?, 0);
        fillBf16(m_shared.hostSlice(u16).?, 0xE2E0_0040, 0.2);

        const lm_wq = try arena.allocTensor(&.{ @as(i32, VOCAB), @as(i32, H) }, .int8);
        const lm_ws = try arena.allocTensor(&.{ @as(i32, H / 256), @as(i32, VOCAB) }, .float32);
        const lm_logits = try arena.allocTensor(&.{ @as(i32, M), @as(i32, VOCAB) }, .bfloat16);
        @memset(lm_wq.hostSlice(i8).?, 5);
        @memset(lm_ws.hostSlice(f32).?, 0.01);
        @memset(lm_logits.hostSlice(u16).?, 0);

        const h8_router = router_spec;

        const h8_layers = [_]qwen4.routes.gpu_step.Hint8LayerExecution{
            .{
                .is_full_attn = false,
                .pre_attn_hc = hc_bind,
                .gdn = .{ .q_in = gdn_q, .k_in = gdn_k, .v_in = gdn_v, .g_in = gdn_g, .beta_in = gdn_b, .state_io = gdn_st, .y_out = gdn_y },
                .pre_mlp_hc = hc_bind,
                .router = h8_router,
                .moe_routing = .{ .expert_offsets = moe_offs, .token_indices = moe_toks },
                .moe_act = .{ .x_q = xq, .x_scales = xs },
                .moe_w1 = .{ .i8_b256f = .{ .w_q = mwq, .w_s = mws } },
                .moe_y1 = my1,
                .moe_w2 = .{ .i8_b256f = .{ .w_q = mwq, .w_s = mws } },
                .moe_y2_acc = my2_acc,
                .moe_det_mode = .{ .det_i32_2 = .{ .y_hi = my2_hi, .y_ovf = my2_ovf, .y_row_ovf = my2_rovf } },
                .moe_route_weights = moe_rws,
                .moe_shared_out = m_shared,
                .moe_y2_final = my2_fin,
                .moe_max_m_tiles = 1,
            },
            .{
                .is_full_attn = true,
                .pre_attn_hc = hc_bind,
                .qsa_q_idx = qsa_q,
                .qsa_k_pool = qsa_k,
                .qsa_scores = qsa_sc,
                .qsa_ids = qsa_ids,
                .pre_mlp_hc = hc_bind,
                .router = h8_router,
                .moe_routing = .{ .expert_offsets = moe_offs, .token_indices = moe_toks },
                .moe_act = .{ .x_q = xq, .x_scales = xs },
                .moe_w1 = .{ .i8_b256f = .{ .w_q = mwq, .w_s = mws } },
                .moe_y1 = my1,
                .moe_w2 = .{ .i8_b256f = .{ .w_q = mwq, .w_s = mws } },
                .moe_y2_acc = my2_acc,
                .moe_det_mode = .{ .det_i32_2 = .{ .y_hi = my2_hi, .y_ovf = my2_ovf, .y_row_ovf = my2_rovf } },
                .moe_route_weights = moe_rws,
                .moe_shared_out = m_shared,
                .moe_y2_final = my2_fin,
                .moe_max_m_tiles = 1,
            },
        };

        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        const rcpt = try qwen4.routes.gpu_step.executeHint8SingleCmdBufStep(
            &ctx,
            cfg,
            .decode_batch,
            M,
            ple_bind,
            &h8_layers,
            .{
                .x_rot = mixed_out,
                .w_q = lm_wq,
                .w_s = lm_ws,
                .logits_out = lm_logits,
            },
            &tel,
        );
        try std.testing.expectEqual(qwen4.route.ActiveRoute.hint8, rcpt.active_route);
        try std.testing.expectEqual(@as(u32, 1), rcpt.command_buffers);
        try std.testing.expectEqual(@as(u32, 0), rcpt.host_sync_drains);
        try std.testing.expect(rcpt.total_kernel_calls >= 15);
        var best_tok: usize = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (lm_logits.hostSlice(u16).?[0..VOCAB], 0..) |b, vi| {
            const v = bf16ToF32(b);
            if (v > best_val) {
                best_val = v;
                best_tok = vi;
            }
        }
        try std.testing.expect(best_tok < VOCAB);
        std.debug.print("[qwen4 E2E single-CB] routes/hint8 (DET_I32=2, hint8_gemv lm_head) PASS: cmd_bufs={d} drains={d} calls={d} top0={d}\n", .{
            rcpt.command_buffers, rcpt.host_sync_drains, rcpt.total_kernel_calls, best_tok,
        });

        // 1b. Served `DET_I32=5` compact overflow log + MODE 46 hash build + bloom/hash finalize in ONE CB
        const d5_oi = try arena.allocTensor(&.{262144}, .uint32);
        const d5_ov = try arena.allocTensor(&.{262144}, .int32);
        const d5_oc = try arena.allocTensor(&.{1}, .uint32);
        const d5_hk = try arena.allocTensor(&.{524288}, .uint32);
        const d5_hv = try arena.allocTensor(&.{524288}, .int32);
        const d5_bl = try arena.allocTensor(&.{4096}, .uint32);
        const d5_st = try arena.allocTensor(&.{1}, .uint32);
        @memset(my2_acc.hostSlice(i32).?, 0);
        @memset(d5_oc.hostSlice(u32).?, 0);
        @memset(d5_hk.hostSlice(u32).?, 0);
        @memset(d5_hv.hostSlice(i32).?, 0);
        @memset(d5_bl.hostSlice(u32).?, 0);
        @memset(d5_st.hostSlice(u32).?, 0);
        var h8_det5_layers = h8_layers;
        for (&h8_det5_layers) |*ly| {
            ly.moe_det_mode = .{ .det_i32_5 = .{
                .ovf_idx = d5_oi,
                .ovf_val = d5_ov,
                .ovf_cnt = d5_oc,
                .ht_key = d5_hk,
                .ht_val = d5_hv,
                .ovf_bloom = d5_bl,
                .ht_stat = d5_st,
            } };
        }
        var tel5: qwen4.call_telemetry.CallTelemetry = .{};
        const rcpt5 = try qwen4.routes.gpu_step.executeHint8SingleCmdBufStep(
            &ctx,
            cfg,
            .prefill,
            M,
            ple_bind,
            &h8_det5_layers,
            null,
            &tel5,
        );
        try std.testing.expectEqual(@as(u32, 1), rcpt5.command_buffers);
        try std.testing.expectEqual(@as(u32, 0), rcpt5.host_sync_drains);
        std.debug.print("[qwen4 E2E single-CB] routes/hint8 (served DET_I32=5 prefill) PASS: cmd_bufs={d} drains={d} calls={d}\n", .{
            rcpt5.command_buffers, rcpt5.host_sync_drains, rcpt5.total_kernel_calls,
        });
    }

    // 2. Live single-CommandBuffer `routes/oq4e` step
    {
        const sigtab = try arena.allocTensor(&.{65536}, .bfloat16);
        turbonax_nax_bf16.sigtab_gates.buildSigtabHostBf16(sigtab.hostSlice(u16).?[0..65536]);

        const q4_w = try arena.allocTensor(&.{ @as(i32, H), @as(i32, H / 8) }, .uint32);
        const q4_s = try arena.allocTensor(&.{ @as(i32, H), @as(i32, H / 64) }, .bfloat16);
        const q4_b = try arena.allocTensor(&.{ @as(i32, H), @as(i32, H / 64) }, .bfloat16);
        const q4_y = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .bfloat16);
        @memset(q4_w.hostSlice(u32).?, 0x87654321);
        fillBf16(q4_s.hostSlice(u16).?, 0xE2E0_0050, 0.05);
        fillBf16(q4_b.hostSlice(u16).?, 0xE2E0_0051, 0.02);

        const gate_y = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .bfloat16);
        const sw_y = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .bfloat16);
        const moe_w1 = try arena.allocTensor(&.{ @as(i32, H), @as(i32, H) }, .bfloat16);
        const moe_w2 = try arena.allocTensor(&.{ @as(i32, H), @as(i32, H) }, .bfloat16);
        const moe_y1 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .bfloat16);
        const moe_y2 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .bfloat16);
        fillBf16(moe_w1.hostSlice(u16).?, 0xE2E0_0060, 0.2);
        fillBf16(moe_w2.hostSlice(u16).?, 0xE2E0_0061, 0.2);

        const lm_wq4 = try arena.allocTensor(&.{ @as(i32, VOCAB), @as(i32, H / 8) }, .uint32);
        const lm_ws4 = try arena.allocTensor(&.{ @as(i32, VOCAB), @as(i32, H / 64) }, .bfloat16);
        const lm_wb4 = try arena.allocTensor(&.{ @as(i32, VOCAB), @as(i32, H / 64) }, .bfloat16);
        const lm_logits = try arena.allocTensor(&.{ @as(i32, M), @as(i32, VOCAB) }, .bfloat16);
        @memset(lm_wq4.hostSlice(u32).?, 0x87654321);
        fillBf16(lm_ws4.hostSlice(u16).?, 0xE2E0_0070, 0.02);
        fillBf16(lm_wb4.hostSlice(u16).?, 0xE2E0_0071, 0.01);
        @memset(lm_logits.hostSlice(u16).?, 0);

        const oq_layers = [_]qwen4.routes.gpu_step.Oq4eLayerExecution{
            .{
                .is_full_attn = false,
                .pre_attn_hc = hc_bind,
                .q4_proj = .{ .x_in = mixed_out, .w_q = q4_w, .scales = q4_s, .biases = q4_b, .y_out = q4_y },
                .gdn = .{ .q_in = gdn_q, .k_in = gdn_k, .v_in = gdn_v, .g_in = gdn_g, .beta_in = gdn_b, .state_io = gdn_st, .y_out = gdn_y },
                .sigtab_gate = .{ .x = q4_y, .gate = mixed_out, .sigtab = sigtab, .y_out = gate_y, .group_size = 1 },
                .pre_mlp_hc = hc_bind,
                .router = router_spec,
                .swiglu = .{ .gate = moe_y1, .up = gate_y, .sigtab = sigtab, .y_out = sw_y },
                .moe_x = mixed_out,
                .moe_w1 = moe_w1,
                .moe_y1 = moe_y1,
                .moe_w2 = moe_w2,
                .moe_y2 = moe_y2,
            },
            .{
                .is_full_attn = true,
                .pre_attn_hc = hc_bind,
                .q4_proj = .{ .x_in = mixed_out, .w_q = q4_w, .scales = q4_s, .biases = q4_b, .y_out = q4_y },
                .qsa_q_idx = qsa_q,
                .qsa_k_pool = qsa_k,
                .qsa_scores = qsa_sc,
                .qsa_ids = qsa_ids,
                .sigtab_gate = .{ .x = q4_y, .gate = mixed_out, .sigtab = sigtab, .y_out = gate_y, .group_size = 1 },
                .pre_mlp_hc = hc_bind,
                .router = router_spec,
                .swiglu = .{ .gate = moe_y1, .up = gate_y, .sigtab = sigtab, .y_out = sw_y },
                .moe_x = mixed_out,
                .moe_w1 = moe_w1,
                .moe_y1 = moe_y1,
                .moe_w2 = moe_w2,
                .moe_y2 = moe_y2,
            },
        };

        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        const rcpt = try qwen4.routes.gpu_step.executeOq4eSingleCmdBufStep(
            &ctx,
            cfg,
            .decode_batch,
            M,
            ple_bind,
            &oq_layers,
            .{
                .q4_lm = .{
                    .x_in = mixed_out,
                    .w_q = lm_wq4,
                    .scales = lm_ws4,
                    .biases = lm_wb4,
                    .y_out = lm_logits,
                },
            },
            &tel,
        );
        try std.testing.expectEqual(qwen4.route.ActiveRoute.oq4e, rcpt.active_route);
        try std.testing.expectEqual(@as(u32, 1), rcpt.command_buffers);
        try std.testing.expectEqual(@as(u32, 0), rcpt.host_sync_drains);
        try std.testing.expect(rcpt.total_kernel_calls >= 19);
        var best_tok: usize = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (lm_logits.hostSlice(u16).?[0..VOCAB], 0..) |b, vi| {
            const v = bf16ToF32(b);
            if (v > best_val) {
                best_val = v;
                best_tok = vi;
            }
        }
        try std.testing.expect(best_tok < VOCAB);
        std.debug.print("[qwen4 E2E single-CB] routes/oq4e PASS: cmd_bufs={d} drains={d} calls={d} top0={d}\n", .{
            rcpt.command_buffers, rcpt.host_sync_drains, rcpt.total_kernel_calls, best_tok,
        });

        // Red-first CallTelemetry check: empty telemetry MUST fail closed!
        const empty_tel: qwen4.call_telemetry.CallTelemetry = .{};
        const plan = try qwen4.routes.forward_plan.planStep(cfg, .oq4e, .decode_batch, M, true);
        try std.testing.expectError(error.InsufficientHotPathCalls, plan.expected_calls.verify(&empty_tel));
    }
}

const SynthTensor = synth_pack.SynthTensor;
const writeSyntheticSafetensors = synth_pack.writeSyntheticSafetensors;
const writeVerifyReady2LayerMtpPack = synth_pack.writeVerifyReady2LayerMtpPack;
const writeVerifyReadyNLayerMtpPack = synth_pack.writeVerifyReadyNLayerMtpPack;

fn noopLog(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
fn noopWake(_: *anyopaque) callconv(.c) void {}

test "qwen4 C-ABI qs_model_vtable_v3 live GPU E2E over real SafeTensors checkpoints (BOTH routes/hint8 AND routes/oq4e)" {
    var probe_ctx = try qs.Context.init(std.testing.allocator);
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    const rt_before_vtable = if (@hasDecl(qs.Device, "runtimeCompileCount")) probe_ctx.dev.runtimeCompileCount() else 0;
    const late_fc_before = qwen4.fc_dispatch.lateFcSpecializations();
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const alloc = std.testing.allocator;
    const vt = qwen4.vtable.loadVtableV3();

    // The oQ4e pack has an MTP head. This test serves both packs without drafts.
    const env = struct {
        extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
        extern "c" fn unsetenv([*:0]const u8) c_int;
    };
    _ = env.setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "0", 1);
    defer _ = env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
    const VOCAB = 1024;

    for ([_]struct { is_hint8: bool, dir: []const u8, opts_json: []const u8 }{
        .{ .is_hint8 = true, .dir = ".zig-cache/test-qwen4-vtable-e2e-hint8", .opts_json = "{\"route\":\"hint8\"}" },
        .{ .is_hint8 = false, .dir = ".zig-cache/test-qwen4-vtable-e2e-oq4e", .opts_json = "{\"route\":\"oq4e\"}" },
    }) |case| {
        defer cwd.deleteTree(io, case.dir) catch {};
        const cfg_json = if (case.is_hint8)
            try writeVerifyReady2LayerMtpPack(alloc, io, case.dir, VOCAB, false, 0x3120)
        else
            try buildOq4ePack(case.dir, .quantized);
        defer alloc.free(cfg_json);

        var dummy_ctx: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
        var probe_v: qwen4.vtable.Verdict = .{};
        try std.testing.expect(vt.probe.?(qwen4.vtable.Str.of(case.dir), qwen4.vtable.Str.of(cfg_json), &probe_v));

        const open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(case.dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 256,
            .max_concurrent = 2,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of(case.opts_json),
            .host = &host,
        };
        var reported_bytes: u64 = 0;
        try std.testing.expect(vt.load_bytes.?(&open_req, &reported_bytes).isOk());

        var info: qwen4.vtable.QsModelInfo = .{};
        var ov: qwen4.vtable.Verdict = .{};
        const handle = vt.open.?(&open_req, &info, &ov) orelse {
            std.debug.print("[qwen4 C-ABI E2E] open failed: code={s} why={s}\n", .{ @tagName(ov.code), ov.whySlice() });
            return error.TestUnexpectedResult;
        };
        defer vt.close.?(handle);
        try std.testing.expect(ov.isOk());
        try std.testing.expect(std.mem.indexOf(u8, info.startupSlice(), "gpu=metal4-kgdag") != null);
        // P11 live GPU proof: `load_bytes` equals the exact sum of GPU arena capacities allocated by `open`.
        try std.testing.expectEqual(reported_bytes, qwen4.vtable.allocatedGpuArenaBytesForTest(handle).?);

        // P11 live GPU proof at production chunk sizes (512 and 18432) on routes/hint8.
        if (case.is_hint8) {
            for ([_]struct { ctx: u32, opts: []const u8 }{
                .{ .ctx = 1024, .opts = "{\"route\":\"hint8\",\"prefill_chunk\":512}" },
                .{ .ctx = 18432, .opts = "{\"route\":\"hint8\",\"prefill_chunk\":18432}" },
            }) |p11| {
                const p11_req: qwen4.vtable.Open = .{
                    .model_dir = qwen4.vtable.Str.of(case.dir),
                    .model_type = qwen4.vtable.Str.of("qwen4_moe"),
                    .config_json = qwen4.vtable.Str.of(cfg_json),
                    .context = p11.ctx,
                    .max_concurrent = 1,
                    .memory_budget = 0,
                    .settings_json = .{},
                    .options_json = qwen4.vtable.Str.of(p11.opts),
                    .host = &host,
                };
                var p11_rep: u64 = 0;
                try std.testing.expect(vt.load_bytes.?(&p11_req, &p11_rep).isOk());
                var p11_info: qwen4.vtable.QsModelInfo = .{};
                var p11_ov: qwen4.vtable.Verdict = .{};
                const p11_h = vt.open.?(&p11_req, &p11_info, &p11_ov) orelse return error.TestUnexpectedResult;
                defer vt.close.?(p11_h);
                try std.testing.expect(p11_ov.isOk());
                try std.testing.expectEqual(p11_rep, qwen4.vtable.allocatedGpuArenaBytesForTest(p11_h).?);
            }
        }

        var slot: u64 = 99;
        var cached: u32 = 99;
        const prompt = [_]u32{ 10, 20, 30, 40 };
        const hint: qwen4.vtable.CacheHint = .{};
        try std.testing.expect(vt.alloc_slot.?(handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &slot, &cached).isOk());
        defer vt.free_slot.?(handle, slot, 0, 0);

        // 1. Prefill (4 tokens, single CB)
        var pf_logits: [VOCAB]f32 = undefined;
        var pf_len: usize = 0;
        const pf_v = vt.prefill.?(handle, slot, qwen4.vtable.Span(u32).of(&prompt), 0, true, &pf_logits, pf_logits.len, &pf_len);
        if (!pf_v.isOk()) {
            std.debug.print("[qwen4 C-ABI E2E] route={s} prefill failed: code={s} why={s}\n", .{ if (case.is_hint8) "hint8" else "oq4e", @tagName(pf_v.code), pf_v.whySlice() });
        }
        try std.testing.expect(pf_v.isOk());
        try std.testing.expectEqual(@as(usize, VOCAB), pf_len);
        for (0..VOCAB) |vi| try std.testing.expect(std.math.isFinite(pf_logits[vi]));

        // 2. Decode step (1 token, single CB)
        const d_slots = [_]u64{slot};
        const d_toks = [_]u32{41};
        var d_logits: [VOCAB]f32 = undefined;
        var d_len: usize = 0;
        try std.testing.expect(vt.decode_step.?(handle, qwen4.vtable.Span(u64).of(&d_slots), qwen4.vtable.Span(u32).of(&d_toks), &d_logits, d_logits.len, &d_len).isOk());
        try std.testing.expectEqual(@as(usize, VOCAB), d_len);

        // 3. Exported C-ABI `qs_model_vtable_v3` reports `max_draft_tokens = 0` (N2) and refuses
        //    `verify_step` fail-closed without mutating slot seq_len, kv_pos, or gdn_buf_idx (V07).
        try std.testing.expectEqual(@as(u32, 0), info.max_draft_tokens);
        const snap_before = qwen4.vtable.slotPositionSnapshotForTest(handle, @intCast(slot));
        try std.testing.expect(snap_before.kv_pos != null);
        const drafts = [_]u32{ 42, 43, 44 };
        var v_logits: [4 * VOCAB]f32 = undefined;
        var v_len: usize = 0;
        const vv = vt.verify_step.?(handle, slot, 41, qwen4.vtable.Span(u32).of(&drafts), &v_logits, v_logits.len, &v_len);
        try std.testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, vv.code);
        try std.testing.expectEqual(@as(usize, 0), v_len);
        const snap_after = qwen4.vtable.slotPositionSnapshotForTest(handle, @intCast(slot));
        try std.testing.expectEqual(snap_before.seq_len, snap_after.seq_len);
        try std.testing.expectEqual(snap_before.kv_pos, snap_after.kv_pos);
        try std.testing.expectEqual(snap_before.gdn_buf_idx, snap_after.gdn_buf_idx);

        // 4. Rewind contract (qwen4#14): slot is at seq_len == 5 (4 prefill + 1 decode).
        //    Partial rewind (0 < 3 < 5) is refused fail-closed as `.unsupported` without mutating
        //    seq_len/kv_pos/gdn_buf_idx; past-end rewind (6 > 5) is refused `.failed`; rewind to
        //    current pos (5) is a no-op `.ok`; rewind to 0 performs a full reset.
        try std.testing.expectEqual(@as(u32, 5), snap_before.seq_len);
        const rw_partial = vt.rewind_slot.?(handle, slot, 3);
        try std.testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, rw_partial.code);
        const snap_post_refuse = qwen4.vtable.slotPositionSnapshotForTest(handle, @intCast(slot));
        try std.testing.expectEqual(snap_before.seq_len, snap_post_refuse.seq_len);
        try std.testing.expectEqual(snap_before.kv_pos, snap_post_refuse.kv_pos);
        try std.testing.expectEqual(snap_before.gdn_buf_idx, snap_post_refuse.gdn_buf_idx);
        try std.testing.expect(snap_post_refuse.usable);
        const rw_past = vt.rewind_slot.?(handle, slot, 6);
        try std.testing.expectEqual(qwen4.vtable.Verdict.Code.failed, rw_past.code);
        try std.testing.expect(vt.rewind_slot.?(handle, slot, snap_before.seq_len).isOk());
        try std.testing.expect(vt.rewind_slot.?(handle, slot, 0).isOk());
        const snap_post_reset = qwen4.vtable.slotPositionSnapshotForTest(handle, @intCast(slot));
        try std.testing.expectEqual(@as(u32, 0), snap_post_reset.seq_len);
        try std.testing.expectEqual(@as(?u32, 0), snap_post_reset.kv_pos);
        try std.testing.expect(snap_post_reset.usable);
        var mem: qwen4.vtable.Memory = .{};
        vt.memory_stats.?(handle, &mem);
        try std.testing.expect(mem.active > 0 and mem.peak >= mem.active);

        var metrics_buf: [1024]u8 = undefined;
        const metrics_n = vt.report_json.?(handle, .metrics, &metrics_buf, metrics_buf.len);
        const metrics = metrics_buf[0..@min(metrics_n, metrics_buf.len)];
        try std.testing.expect(std.mem.indexOf(u8, metrics, "\"cmd_bufs\":1,\"drains\":0") != null);
        std.debug.print("[qwen4 C-ABI SafeTensors GPU E2E] route={s} PASS: active_bytes={d} metrics={s}\n", .{
            if (case.is_hint8) "hint8" else "oq4e", mem.active, metrics,
        });

        // 5. Verify exported `qs_engine_plugin_init_v2` own-thread lifecycle (`qsrv --engine qwen4` ABI)
        {
            const eng = qwen4.engine_entry.loadEngineV2();
            var e_info: qwen4.engine_entry.Info = .{};
            var e_v: qwen4.engine_entry.Verdict = .{};
            const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
            defer eng.close.?(eh);
            try std.testing.expect(e_v.isOk());
            try std.testing.expectEqual(@as(u32, VOCAB), e_info.vocab_size);

            const SinkState = struct {
                mu: std.Io.Mutex = .init,
                cond: std.Io.Condition = .init,
                got_prefilled: bool = false,
                got_finished: bool = false,
                finish_reason: qwen4.engine_entry.Reason = .failed,
                n_tokens: u32 = 0,
                fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
                    const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
                    const test_io = std.Io.Threaded.global_single_threaded.io();
                    st.mu.lockUncancelable(test_io);
                    defer st.mu.unlock(test_io);
                    switch (ev.kind) {
                        .prefilled => st.got_prefilled = true,
                        .tokens => st.n_tokens += @intCast(ev.tokensSlice().len),
                        .finished => {
                            st.got_finished = true;
                            st.finish_reason = ev.reason;
                            st.cond.broadcast(test_io);
                        },
                        .audio => {},
                    }
                    return .go;
                }
            };
            var ss: SinkState = .{};
            const req: qwen4.engine_entry.Request = .{
                .prompt = qwen4.vtable.Span(u32).of(&prompt),
                .max_tokens = 3,
                .sampling = .{ .temperature = 0.0, .seed = 42, .seeded = true },
            };
            try std.testing.expect(eng.submit.?(eh, 7, &req, .{ .ctx = @ptrCast(&ss), .event = SinkState.onEvent }).isOk());
            ss.mu.lockUncancelable(io);
            while (!ss.got_finished) ss.cond.waitUncancelable(io, &ss.mu);
            ss.mu.unlock(io);
            try std.testing.expect(ss.got_prefilled);
            try std.testing.expectEqual(@as(u32, 3), ss.n_tokens);
            try std.testing.expectEqual(qwen4.engine_entry.Reason.length, ss.finish_reason);
            std.debug.print("[qwen4 qs_engine_plugin_init_v2 E2E] route={s} PASS: prefilled=true emitted={d}\n", .{
                if (case.is_hint8) "hint8" else "oq4e", ss.n_tokens,
            });
        }
    }
    try std.testing.expectEqual(late_fc_before, qwen4.fc_dispatch.lateFcSpecializations());
    if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
        var post_ctx = try qs.Context.init(std.testing.allocator);
        defer post_ctx.deinit();
        try std.testing.expectEqual(rt_before_vtable, post_ctx.dev.runtimeCompileCount());
    }
}

test "qwen4_model live GPU parity: MoeRouteSortCore (bf16 & f32) + GdnPrepCore (conv_state+L2+decay) vs f64 oracle" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. MoeRouteSortCore (bf16 & f32): exact 0-mismatch deterministic CSR parity
    const M: u32 = 9;
    const TOPK: u32 = 4;
    const E: u32 = 16;
    const TA: u32 = M * TOPK;
    const r_inds = try arena.allocTensor(&.{@intCast(TA)}, .uint32);
    const r_sc_bf16 = try arena.allocTensor(&.{@intCast(TA)}, .bfloat16);
    const r_sc_f32 = try arena.allocTensor(&.{@intCast(TA)}, .float32);
    const offs_out = try arena.allocTensor(&.{@intCast(E + 1)}, .uint32);
    const toks_out = try arena.allocTensor(&.{@intCast(TA)}, .uint32);
    const rws_out = try arena.allocTensor(&.{@intCast(TA)}, .float32);

    var rng = std.Random.DefaultPrng.init(0xC0DE_4411);
    const r = rng.random();
    for (0..TA) |i| {
        r_inds.hostSlice(u32).?[i] = r.intRangeLessThan(u32, 0, E);
        const f: f32 = r.float(f32);
        r_sc_f32.hostSlice(f32).?[i] = f;
        r_sc_bf16.hostSlice(u16).?[i] = qs.f32ToBf16(f);
    }

    for ([_]bool{ true, false }) |is_bf16| {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeMoeRouteSort(ctx.dev, &ctx.pipelines, &enc, .{
            .r_inds = r_inds,
            .r_scores = if (is_bf16) r_sc_bf16 else r_sc_f32,
            .expert_offsets = offs_out,
            .token_indices = toks_out,
            .sorted_weights = rws_out,
            .m_tokens = M,
            .topk = TOPK,
            .num_experts = E,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Independent CPU reference
        var exp_offs: [E + 1]u32 = @splat(0);
        for (0..TA) |i| exp_offs[r_inds.hostSlice(u32).?[i] + 1] += 1;
        for (0..E) |e| exp_offs[e + 1] += exp_offs[e];
        for (0..E + 1) |e| try std.testing.expectEqual(exp_offs[e], offs_out.hostSlice(u32).?[e]);

        var cursor = exp_offs;
        for (0..TA) |i| {
            const e = r_inds.hostSlice(u32).?[i];
            const pos = cursor[e];
            cursor[e] += 1;
            try std.testing.expectEqual(@as(u32, @intCast(i / TOPK)), toks_out.hostSlice(u32).?[pos]);
            const want_w: f32 = if (is_bf16) bf16ToF32(r_sc_bf16.hostSlice(u16).?[i]) else r_sc_f32.hostSlice(f32).?[i];
            try std.testing.expectEqual(@as(u32, @bitCast(want_w)), @as(u32, @bitCast(rws_out.hostSlice(f32).?[pos])));
        }
    }

    // 1b. Small-M fast path (`M=1,4,16`, `P=8,32,128` -> 1-SG zero-atomic TG=32) + boundary (`M=17`, `P=136`)
    //     + Large-M (`M=333,2048`, `P=2664,16384` -> 16-SG TG=512) with heavy collisions: 100% bit-exact CSR.
    for ([_]u32{ 1, 4, 16, 17, 333, 2048 }) |LM| {
        const LTOPK: u32 = 8;
        const LE: u32 = 256;
        const LTA: u32 = LM * LTOPK;
        var l_arena = try ctx.createArena(16 * 1024 * 1024);
        defer l_arena.deinit();
        const l_inds = try l_arena.allocTensor(&.{@intCast(LTA)}, .uint32);
        const l_sc = try l_arena.allocTensor(&.{@intCast(LTA)}, .bfloat16);
        const l_offs = try l_arena.allocTensor(&.{@intCast(LE + 1)}, .uint32);
        const l_toks = try l_arena.allocTensor(&.{@intCast(LTA)}, .uint32);
        const l_rws = try l_arena.allocTensor(&.{@intCast(LTA)}, .float32);
        for (0..LTA) |i| {
            // Mix heavy collisions (experts 0..3) with full 0..255 spread.
            l_inds.hostSlice(u32).?[i] = if ((i % 7) < 3) @intCast(i % 4) else r.intRangeLessThan(u32, 0, LE);
            l_sc.hostSlice(u16).?[i] = qs.f32ToBf16(r.float(f32));
        }
        var lcb = try ctx.beginCommandBuffer(false);
        var lenc = try lcb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeMoeRouteSort(ctx.dev, &ctx.pipelines, &lenc, .{
            .r_inds = l_inds,
            .r_scores = l_sc,
            .expert_offsets = l_offs,
            .token_indices = l_toks,
            .sorted_weights = l_rws,
            .m_tokens = LM,
            .topk = LTOPK,
            .num_experts = LE,
        });
        lenc.end();
        _ = try lcb.commitAndWait();

        var lexp: [LE + 1]u32 = @splat(0);
        for (0..LTA) |i| lexp[l_inds.hostSlice(u32).?[i] + 1] += 1;
        for (0..LE) |e| lexp[e + 1] += lexp[e];
        for (0..LE + 1) |e| try std.testing.expectEqual(lexp[e], l_offs.hostSlice(u32).?[e]);
        var lcur = lexp;
        for (0..LTA) |i| {
            const e = l_inds.hostSlice(u32).?[i];
            const pos = lcur[e];
            lcur[e] += 1;
            try std.testing.expectEqual(@as(u32, @intCast(i / LTOPK)), l_toks.hostSlice(u32).?[pos]);
            const want_w = bf16ToF32(l_sc.hostSlice(u16).?[i]);
            try std.testing.expectEqual(@as(u32, @bitCast(want_w)), @as(u32, @bitCast(l_rws.hostSlice(f32).?[pos])));
        }
    }

    // 2. GdnConvQkNormCore + GdnDecayBetaCore vs f64 math oracle (2 consecutive steps verifying state!)
    const GM: u32 = 3;
    const HK: u32 = 2;
    const HV: u32 = 4;
    const DK: u32 = 64;
    const CK: u32 = 4;
    const QKV_DIM: u32 = (2 * HK + HV) * DK;
    const qkv_in = try arena.allocTensor(&.{ @intCast(GM), @intCast(QKV_DIM) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(QKV_DIM), @intCast(CK) }, .bfloat16);
    const conv_st = try arena.allocTensor(&.{ @intCast(CK - 1), @intCast(QKV_DIM) }, .bfloat16);
    const q_out = try arena.allocTensor(&.{ 1, @intCast(GM), @intCast(HK), @intCast(DK) }, .bfloat16);
    const k_out = try arena.allocTensor(&.{ 1, @intCast(GM), @intCast(HK), @intCast(DK) }, .bfloat16);
    const v_out = try arena.allocTensor(&.{ 1, @intCast(GM), @intCast(HV), @intCast(DK) }, .bfloat16);
    const a_in = try arena.allocTensor(&.{ @intCast(GM), @intCast(HV) }, .bfloat16);
    const b_in = try arena.allocTensor(&.{ @intCast(GM), @intCast(HV) }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .float32);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const g_out = try arena.allocTensor(&.{ 1, @intCast(GM), @intCast(HV) }, .float32);
    const beta_out = try arena.allocTensor(&.{ 1, @intCast(GM), @intCast(HV) }, .float32);

    fillBf16(qkv_in.hostSlice(u16).?, 0x5511, 0.5);
    fillBf16(conv_w.hostSlice(u16).?, 0x5512, 0.3);
    @memset(conv_st.hostSlice(u16).?, 0);
    fillBf16(a_in.hostSlice(u16).?, 0x5513, 0.7);
    fillBf16(b_in.hostSlice(u16).?, 0x5514, 0.7);
    for (0..HV) |h| {
        a_log.hostSlice(f32).?[h] = -0.5 + 0.2 * @as(f32, @floatFromInt(h));
        dt_bias.hostSlice(u16).?[h] = qs.f32ToBf16(0.1 * @as(f32, @floatFromInt(h)));
    }

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv_in = qkv_in,
        .conv_w = conv_w,
        .conv_state_io = conv_st,
        .q_out = q_out,
        .k_out = k_out,
        .v_out = v_out,
        .m_rows = GM,
        .hk = HK,
        .hv = HV,
        .dk = DK,
        .conv_k = CK,
        .eps = 1e-6,
    });
    _ = try qwen4_model.dispatch.encodeGdnDecayBeta(ctx.dev, &ctx.pipelines, &enc, .{
        .a_in = a_in,
        .b_in = b_in,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .g_out = g_out,
        .beta_out = beta_out,
        .m_rows = GM,
        .hv = HV,
    });
    enc.end();
    _ = try cb.commitAndWait();

    // Verify g_out and beta_out against f64 oracle (`qwen4_math_ref`)
    for (0..GM) |m| {
        for (0..HV) |h| {
            const idx = m * HV + h;
            const av = qwen4.qwen4_math_ref.bf16ToF64(a_in.hostSlice(u16).?[idx]);
            const dtv = qwen4.qwen4_math_ref.bf16ToF64(dt_bias.hostSlice(u16).?[h]);
            const al = @as(f64, a_log.hostSlice(f32).?[h]);
            // Match served plugin `gdn.zig:3235` (`.g_dtype = .float32`): `apd = bf16(a + dt_bias)`,
            // exact F32 log-decay `g = -exp(a_log) * softplus(apd)`.
            const apd = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(av + dtv))));
            const want_g: f64 = -@exp(al) * qwen4.qwen4_math_ref.softplusF64(apd);
            // Exact MLX Metal `Sigmoid<bfloat16_t>` rounding (matches `gdn_prework.metal` / `sigtab[bv]`).
            const bx = qs.bf16ToF32(b_in.hostSlice(u16).?[idx]);
            const bex = qs.bf16ToF32(qs.f32ToBf16(@exp(@abs(bx))));
            const bden = qs.bf16ToF32(qs.f32ToBf16(1.0 + bex));
            const by_b = qs.f32ToBf16(1.0 / bden);
            const want_beta: f64 = @as(f64, qs.bf16ToF32(if (bx < 0.0) by_b else qs.f32ToBf16(1.0 - qs.bf16ToF32(by_b))));
            try std.testing.expect(@abs(@as(f64, g_out.hostSlice(f32).?[idx]) - want_g) < 1e-4);
            try std.testing.expect(@abs(@as(f64, beta_out.hostSlice(f32).?[idx]) - want_beta) < 1e-5);
        }
    }
    // Verify conv_st[CK-2] equals last input row qkv_in[GM-1] bit-for-bit!
    for (0..QKV_DIM) |c| {
        const st_last = conv_st.hostSlice(u16).?[(CK - 2) * QKV_DIM + c];
        const in_last = qkv_in.hostSlice(u16).?[(GM - 1) * QKV_DIM + c];
        try std.testing.expectEqual(in_last, st_last);
    }
    // Verify K head 0 row 0 L2 norm is ~1.0 and Q head 0 row 0 L2 norm is ~1/sqrt(DK)
    var k_sq: f64 = 0.0;
    var q_sq: f64 = 0.0;
    for (0..DK) |d| {
        const kv = qwen4.qwen4_math_ref.bf16ToF64(k_out.hostSlice(u16).?[d]);
        const qv = qwen4.qwen4_math_ref.bf16ToF64(q_out.hostSlice(u16).?[d]);
        k_sq += kv * kv;
        q_sq += qv * qv;
    }
    try std.testing.expect(@abs(@sqrt(k_sq) - 1.0) < 2e-2);
    try std.testing.expect(@abs(@sqrt(q_sq) - 1.0 / @sqrt(@as(f64, @floatFromInt(DK)))) < 2e-2);
    std.debug.print("[qwen4_model GPU parity] MoeRouteSortCore(bf16+f32) + GdnPrepCore(conv+L2+decay): PASS\n", .{});
}

test "qwen4 forward_dataflow live GPU parity: encodeHcRead + encodeHcWrite vs f64 qwen4_math_ref oracle" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 3;
    const HC: i32 = 4;
    const H: i32 = 256;
    const KH: i32 = HC * H;
    const LR: i32 = 64;
    const eps: f32 = 1e-6;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));

    const h_in = try arena.allocTensor(&.{ M, HC, H }, .bfloat16);
    const hc_norm = try arena.allocTensor(&.{ HC, H }, .bfloat16);
    const w_down_gpu = try arena.allocTensor(&.{ LR, KH }, .bfloat16);
    const w_up_gpu = try arena.allocTensor(&.{ KH, LR }, .bfloat16);
    const w_inj_gpu = try arena.allocTensor(&.{ HC, KH }, .bfloat16);
    const mixed_out = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const inj_out = try arena.allocTensor(&.{ M, HC }, .bfloat16);
    const branch_out = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const h_next_out = try arena.allocTensor(&.{ M, HC, H }, .bfloat16);

    fillBf16(h_in.hostSlice(u16).?, 0xA101, 0.7);
    fillBf16(hc_norm.hostSlice(u16).?, 0xA102, 0.3);
    fillBf16(w_down_gpu.hostSlice(u16).?, 0xA103, 0.15);
    fillBf16(w_up_gpu.hostSlice(u16).?, 0xA104, 0.15);
    fillBf16(w_inj_gpu.hostSlice(u16).?, 0xA105, 0.15);
    fillBf16(branch_out.hostSlice(u16).?, 0xA106, 0.5);

    // Save raw weights in f64 BEFORE load-time delta/+1 and inv_hc scaling so oracle checks full pipeline!
    const alloc = std.testing.allocator;
    const norm_f64 = try alloc.alloc(f64, @intCast(KH));
    defer alloc.free(norm_f64);
    const wdown_f64 = try alloc.alloc(f64, @intCast(LR * KH));
    defer alloc.free(wdown_f64);
    const wup_f64 = try alloc.alloc(f64, @intCast(KH * LR));
    defer alloc.free(wup_f64);
    const winj_f64 = try alloc.alloc(f64, @intCast(HC * KH));
    defer alloc.free(winj_f64);

    for (hc_norm.hostSlice(u16).?, norm_f64) |*g, *r| {
        r.* = qwen4.qwen4_math_ref.bf16ToF64(g.*);
        g.* = qs.f32ToBf16(bf16ToF32(g.*) + 1.0); // delta_one == true
    }
    for (w_down_gpu.hostSlice(u16).?, wdown_f64) |*g, *r| {
        r.* = qwen4.qwen4_math_ref.bf16ToF64(g.*);
        g.* = qs.f32ToBf16(bf16ToF32(g.*) * inv_hc);
    }
    for (w_up_gpu.hostSlice(u16).?, wup_f64) |g, *r| r.* = qwen4.qwen4_math_ref.bf16ToF64(g);
    for (w_inj_gpu.hostSlice(u16).?, winj_f64) |*g, *r| {
        r.* = qwen4.qwen4_math_ref.bf16ToF64(g.*);
        g.* = qs.f32ToBf16(bf16ToF32(g.*) * inv_hc);
    }

    const ones_lr = try arena.allocTensor(&.{ M, LR }, .bfloat16);
    @memset(ones_lr.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const two_s = try arena.allocTensor(&.{1}, .bfloat16);
    two_s.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);
    const hc_sc: qwen4.routes.forward_dataflow.HcScratch = .{
        .n4_unit = try arena.allocTensor(&.{ M, HC, H }, .bfloat16),
        .n4 = try arena.allocTensor(&.{ M, HC, H }, .bfloat16),
        .down = try arena.allocTensor(&.{ M, LR }, .bfloat16),
        .act = try arena.allocTensor(&.{ M, LR }, .bfloat16),
        .ones_lr = ones_lr,
        .up = try arena.allocTensor(&.{ M, KH }, .bfloat16),
        .mix = try arena.allocTensor(&.{ M, HC, H }, .bfloat16),
        .prod = try arena.allocTensor(&.{ M, HC, H }, .bfloat16),
        .raw_inj = try arena.allocTensor(&.{ M, HC }, .bfloat16),
        .sig_inj = try arena.allocTensor(&.{ M, HC }, .bfloat16),
        .two_s = two_s,
        .add4 = try arena.allocTensor(&.{ M, HC, H }, .bfloat16),
        .lin_scratch_kh = .{},
        .lin_scratch_lr = .{},
    };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qwen4.routes.forward_dataflow.encodeHcRead(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, h_in, .{
        .hc_norm = hc_norm,
        .down = .{ .bf16 = w_down_gpu },
        .up = .{ .bf16 = w_up_gpu },
        .inject = .{ .bf16 = w_inj_gpu },
    }, eps, mixed_out, inj_out, hc_sc);
    try qwen4.routes.forward_dataflow.encodeHcWrite(ctx.dev, &ctx.pipelines, &enc, h_in, branch_out, inj_out, h_next_out, hc_sc.add4.?);
    enc.end();
    _ = try cb.commitAndWait();

    // Compare every row against independent pure-Zig f64 oracle (`qwen4_math_ref`)
    var max_mix_err: f64 = 0.0;
    var max_inj_err: f64 = 0.0;
    var max_nxt_err: f64 = 0.0;
    var stream_row: [@intCast(KH)]f64 = undefined;
    var ref_mixed: [@intCast(H)]f64 = undefined;
    var ref_inj: [@intCast(HC)]f64 = undefined;
    var ref_br: [@intCast(H)]f64 = undefined;

    for (0..@as(usize, @intCast(M))) |row| {
        for (0..@as(usize, @intCast(KH))) |k| {
            stream_row[k] = qwen4.qwen4_math_ref.bf16ToF64(h_in.hostSlice(u16).?[row * @as(usize, @intCast(KH)) + k]);
        }
        try qwen4.qwen4_math_ref.hcReadRowRef(alloc, &stream_row, norm_f64, wdown_f64, wup_f64, winj_f64, @intCast(HC), @intCast(H), @intCast(LR), eps, true, &ref_mixed, &ref_inj);
        for (0..@as(usize, @intCast(H))) |d| {
            const got = qwen4.qwen4_math_ref.bf16ToF64(mixed_out.hostSlice(u16).?[row * @as(usize, @intCast(H)) + d]);
            max_mix_err = @max(max_mix_err, @abs(got - ref_mixed[d]));
            ref_br[d] = qwen4.qwen4_math_ref.bf16ToF64(branch_out.hostSlice(u16).?[row * @as(usize, @intCast(H)) + d]);
        }
        for (0..@as(usize, @intCast(HC))) |s| {
            const got = qwen4.qwen4_math_ref.bf16ToF64(inj_out.hostSlice(u16).?[row * @as(usize, @intCast(HC)) + s]);
            max_inj_err = @max(max_inj_err, @abs(got - ref_inj[s]));
        }
        qwen4.qwen4_math_ref.hcWriteRowRef(&stream_row, &ref_br, &ref_inj, @intCast(HC), @intCast(H));
        for (0..@as(usize, @intCast(KH))) |k| {
            const got = qwen4.qwen4_math_ref.bf16ToF64(h_next_out.hostSlice(u16).?[row * @as(usize, @intCast(KH)) + k]);
            max_nxt_err = @max(max_nxt_err, @abs(got - stream_row[k]));
        }
    }
    std.debug.print("[qwen4 HC GPU parity vs f64] max_mix_err={d:.5} max_inj_err={d:.5} max_nxt_err={d:.5}\n", .{ max_mix_err, max_inj_err, max_nxt_err });
    try std.testing.expect(max_mix_err < 3e-2);
    try std.testing.expect(max_inj_err < 3e-2);
    try std.testing.expect(max_nxt_err < 4e-2);
}

fn makeTinyBf16Linear(arena: *qs.Arena, out_dim: i32, in_dim: i32, seed: u64, scale: f32) !qwen4.model_weights.LinearTensor {
    const t = try arena.allocTensor(&.{ out_dim, in_dim }, .bfloat16);
    fillBf16(t.hostSlice(u16).?, seed, scale);
    return .{ .bf16 = t };
}

fn makeTinyHint8Linear(arena: *qs.Arena, out_dim: i32, in_dim: i32, seed: u64) !qwen4.model_weights.LinearTensor {
    const wq = try arena.allocTensor(&.{ out_dim, in_dim }, .int8);
    const ws = try arena.allocTensor(&.{ @divExact(in_dim, 256), out_dim }, .float32);
    var s: u64 = seed;
    for (wq.hostSlice(i8).?) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        v.* = @intCast(@as(i32, @intCast((s >> 57) & 31)) - 16);
    }
    for (ws.hostSlice(f32).?) |*v| v.* = 0.002;
    return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
}

fn makeTinyHcBlock(arena: *qs.Arena, hc: i32, h: i32, lr: i32, with_inject: bool, seed: u64) !qwen4.model_weights.HcTensorBlock {
    const norm = try arena.allocTensor(&.{ hc, h }, .bfloat16);
    for (norm.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
    return .{
        .hc_norm = norm,
        .down = try makeTinyBf16Linear(arena, lr, hc * h, seed + 1, 0.02),
        .up = try makeTinyBf16Linear(arena, hc * h, lr, seed + 2, 0.02),
        .inject = if (with_inject) try makeTinyBf16Linear(arena, hc, hc * h, seed + 3, 0.02) else null,
    };
}

fn makeTinyMoeBlock(arena: *qs.Arena, h: i32, e_cnt: i32, i_moe: i32, sh_inter: i32, seed: u64) !qwen4.model_weights.MoeTensorBlock {
    const router_values = try std.testing.allocator.alloc(u16, @intCast(h * e_cnt));
    defer std.testing.allocator.free(router_values);
    fillBf16(router_values, seed + 1, 0.05);
    const router = try storedRouter(arena, @intCast(e_cnt), @intCast(h), router_values);
    const sg =try arena.allocTensor(&.{ 1, h }, .bfloat16);
    fillBf16(sg.hostSlice(u16).?, seed + 2, 0.05);

    const gu_w = try arena.allocTensor(&.{ e_cnt, 2 * i_moe, h }, .int8);
    const gu_s = try arena.allocTensor(&.{ e_cnt, @divExact(h, 256), 2 * i_moe }, .float32);
    const dn_w = try arena.allocTensor(&.{ e_cnt, h, i_moe }, .int8);
    const dn_s = try arena.allocTensor(&.{ e_cnt, @divExact(i_moe, 256), h }, .float32);
    var s: u64 = seed + 3;
    for (gu_w.hostSlice(i8).?) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        v.* = @intCast(@as(i32, @intCast((s >> 57) & 31)) - 16);
    }
    for (gu_s.hostSlice(f32).?) |*v| v.* = 0.002;
    for (dn_w.hostSlice(i8).?) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        v.* = @intCast(@as(i32, @intCast((s >> 57) & 31)) - 16);
    }
    for (dn_s.hostSlice(f32).?) |*v| v.* = 0.002;

    return .{
        .router = router,
        .experts = .{ .hint8 = .{ .gu_w = gu_w, .gu_s = gu_s, .dn_w = dn_w, .dn_s = dn_s } },
        .shared_gate = try makeTinyHint8Linear(arena, sh_inter, h, seed + 10),
        .shared_up = try makeTinyHint8Linear(arena, sh_inter, h, seed + 11),
        .shared_down = try makeTinyHint8Linear(arena, h, sh_inter, seed + 12),
        .shared_expert_gate = .{ .bf16 = sg },
    };
}

/// Two layers of the served sizes with random weights, built in memory, without joined matrices.
const TinyQwen4Fixture = struct {
    cfg: qwen4.config.Config,
    weights_arena: qs.Arena,
    state_arena: qs.Arena,
    scratch_arena: qs.Arena,
    weights: qwen4.model_weights.LoadedQwen4Weights,
    slot: qwen4.routes.forward_dataflow.SlotDataflowState,

    fn init(ctx: *qs.Context, allocator: std.mem.Allocator) !TinyQwen4Fixture {
        const cfg_json =
            \\{"model_type":"qwen4_moe","text_config":{"vocab_size":512,"hidden_size":2048,"num_hidden_layers":2,
            \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":4096,
            \\"full_attention_interval":2,"hc_count":4,"hc_lowrank":256,"num_experts":16,"num_experts_per_tok":8,
            \\"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
            \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4},
            \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
        ;
        const cfg = try qwen4.config.parseConfigJson(allocator, cfg_json);

        const H: i32 = 2048;
        const INTER: i32 = 512;
        const HC: i32 = 4;
        const LR: i32 = 256;
        const VOCAB: i32 = 512;
        const HQ: i32 = 16;
        const HKV: i32 = 2;
        const HD: i32 = 256;
        const GDN_HK: i32 = 16;
        const GDN_HV: i32 = 32;
        const GDN_DK: i32 = 128;
        const GDN_CK: i32 = 4;
        const QKV_DIM: i32 = (2 * GDN_HK + GDN_HV) * GDN_DK;
        const VAL_DIM: i32 = GDN_HV * GDN_DK;
        const QSA_NH: i32 = 4;
        const QSA_HD: i32 = 128;
        const QSA_BLK: u32 = 4;
        const CTX_WIN: u32 = 4096;
        const QSA_NB: u32 = CTX_WIN / QSA_BLK;

        var weights_arena = try ctx.createArena(256 * 1024 * 1024);
        errdefer weights_arena.deinit();

        const emb = try weights_arena.allocTensor(&.{ VOCAB, H }, .bfloat16);
        fillBf16(emb.hostSlice(u16).?, 0xB001, 0.1);
        const lm_head = try makeTinyBf16Linear(&weights_arena, VOCAB, H, 0xB002, 0.05);
        const final_mixer = try makeTinyHcBlock(&weights_arena, HC, H, LR, false, 0xB010);

        const layers = try allocator.alloc(qwen4.model_weights.LayerTensors, 2);
        errdefer allocator.free(layers);

        // Layer 0: GDN
        const conv_w = try weights_arena.allocTensor(&.{ QKV_DIM, GDN_CK }, .bfloat16);
        fillBf16(conv_w.hostSlice(u16).?, 0xB101, 0.1);
        const a_log = try weights_arena.allocTensor(&.{GDN_HV}, .float32);
        for (a_log.hostSlice(f32).?) |*v| v.* = -0.5;
        const dt_bias = try weights_arena.allocTensor(&.{GDN_HV}, .bfloat16);
        for (dt_bias.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.1);
        const gdn_norm = try weights_arena.allocTensor(&.{GDN_DK}, .bfloat16);
        for (gdn_norm.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);

        layers[0] = .{
            .hc_attn = try makeTinyHcBlock(&weights_arena, HC, H, LR, true, 0xB110),
            .hc_mlp = try makeTinyHcBlock(&weights_arena, HC, H, LR, true, 0xB120),
            .attn = .{ .linear = .{
                .in_proj_qkv = try makeTinyHint8Linear(&weights_arena, QKV_DIM, H, 0xB130),
                .in_proj_z = try makeTinyHint8Linear(&weights_arena, VAL_DIM, H, 0xB131),
                .in_proj_a = try makeTinyBf16Linear(&weights_arena, GDN_HV, H, 0xB132, 0.05),
                .in_proj_b = try makeTinyBf16Linear(&weights_arena, GDN_HV, H, 0xB133, 0.05),
                .out_proj = try makeTinyHint8Linear(&weights_arena, H, VAL_DIM, 0xB134),
                .conv1d_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .norm_w = gdn_norm,
            } },
            .moe = try makeTinyMoeBlock(&weights_arena, H, 16, INTER, INTER, 0xB140),
        };

        // Layer 1: Full-Attention + QSA
        const q_norm = try weights_arena.allocTensor(&.{HD}, .bfloat16);
        for (q_norm.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
        const k_norm = try weights_arena.allocTensor(&.{HD}, .bfloat16);
        for (k_norm.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
        const idx_q_norm = try weights_arena.allocTensor(&.{QSA_HD}, .bfloat16);
        for (idx_q_norm.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
        const idx_k_norm = try weights_arena.allocTensor(&.{QSA_HD}, .bfloat16);
        for (idx_k_norm.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);

        layers[1] = .{
            .hc_attn = try makeTinyHcBlock(&weights_arena, HC, H, LR, true, 0xB210),
            .hc_mlp = try makeTinyHcBlock(&weights_arena, HC, H, LR, true, 0xB220),
            .attn = .{ .full = .{
                .q_proj = try makeTinyHint8Linear(&weights_arena, HQ * HD * 2, H, 0xB230),
                .k_proj = try makeTinyHint8Linear(&weights_arena, HKV * HD, H, 0xB231),
                .v_proj = try makeTinyHint8Linear(&weights_arena, HKV * HD, H, 0xB232),
                .o_proj = try makeTinyHint8Linear(&weights_arena, H, HQ * HD, 0xB233),
                .q_norm = q_norm,
                .k_norm = k_norm,
                .idx_qk = try makeTinyBf16Linear(&weights_arena, (QSA_NH + 1) * QSA_HD, H, 0xB234, 0.05),
                .idx_q_norm = idx_q_norm,
                .idx_k_norm = idx_k_norm,
            } },
            .moe = try makeTinyMoeBlock(&weights_arena, H, 16, INTER, INTER, 0xB240),
        };

        var state_arena = try ctx.createArena(32 * 1024 * 1024);
        errdefer state_arena.deinit();

        const gdn_states = try allocator.alloc(qwen4.quickweights.GdnStateDvDk, 1);
        const gdn_convs = try allocator.alloc(qs.Tensor, 1);
        const kv_ks = try allocator.alloc(qs.Tensor, 1);
        const kv_vs = try allocator.alloc(qs.Tensor, 1);
        const qsa_pools = try allocator.alloc(qs.Tensor, 1);
        const qsa_tails = try allocator.alloc(qs.Tensor, 1);
        const qsa_tlens = try allocator.alloc(u32, 1);
        const qsa_nbs = try allocator.alloc(u32, 1);
        qsa_tlens[0] = 0;
        qsa_nbs[0] = 0;

        const gdn_st0 = try state_arena.allocTensor(&.{ 1, GDN_HV, GDN_DK, GDN_DK }, .bfloat16);
        @memset(gdn_st0.hostSlice(u16).?, 0);
        gdn_states[0] = .{ .raw = gdn_st0 };
        gdn_convs[0] = try state_arena.allocTensor(&.{ GDN_CK - 1, QKV_DIM }, .bfloat16);
        @memset(gdn_convs[0].hostSlice(u16).?, 0);
        kv_ks[0] = try state_arena.allocTensor(&.{ 1, HKV, @intCast(CTX_WIN), HD }, .bfloat16);
        kv_vs[0] = try state_arena.allocTensor(&.{ 1, HKV, @intCast(CTX_WIN), HD }, .bfloat16);
        @memset(kv_ks[0].hostSlice(u16).?, 0);
        @memset(kv_vs[0].hostSlice(u16).?, 0);
        qsa_pools[0] = try state_arena.allocTensor(&.{ @intCast(QSA_NB), QSA_HD }, .bfloat16);
        qsa_tails[0] = try state_arena.allocTensor(&.{ @intCast(QSA_BLK), QSA_HD }, .bfloat16);
        @memset(qsa_pools[0].hostSlice(u16).?, 0);
        @memset(qsa_tails[0].hostSlice(u16).?, 0);
        const logits_f32 = try state_arena.allocTensor(&.{ 64, VOCAB }, .float32);
        @memset(logits_f32.hostSlice(f32).?, 0.0);

        const scratch_bytes = qwen4.routes.forward_dataflow.computeExecutorScratchBytes(
            cfg,
            .hint8,
            CTX_WIN,
            512, // the largest prompt step of these tests
            qwen4.metal_executor.MAX_STEP_TOKENS,
            @intCast(GDN_HV),
            @intCast(GDN_HK),
            @intCast(GDN_DK),
            @intCast(INTER),
            @intCast(H),
            2,
            false,
            1,
        );
        var scratch_arena = try ctx.createArena(@intCast(scratch_bytes));
        errdefer scratch_arena.deinit();

        return .{
            .cfg = cfg,
            .weights_arena = weights_arena,
            .state_arena = state_arena,
            .scratch_arena = scratch_arena,
            .weights = .{
                .allocator = allocator,
                .prefix = "model",
                .active_route = .hint8,
                .embed_tokens = .{ .bf16 = emb },
                .lm_head = lm_head,
                .final_mixer = final_mixer,
                .layers = layers,
            },
            .slot = .{
                .gdn_states = gdn_states,
                .gdn_conv_states = gdn_convs,
                .kv_k_caches = kv_ks,
                .kv_v_caches = kv_vs,
                .qsa_k_pools = qsa_pools,
                .qsa_k_raw_tails = qsa_tails,
                .qsa_k_tail_lens = qsa_tlens,
                .qsa_nb_cached = qsa_nbs,
                .kv_pos = 0,
                .logits_f32 = logits_f32,
            },
        };
    }

    fn resetSlot(self: *TinyQwen4Fixture) void {
        @memset(self.slot.gdn_states[0].raw.hostSlice(u16).?, 0);
        @memset(self.slot.gdn_conv_states[0].hostSlice(u16).?, 0);
        @memset(self.slot.kv_k_caches[0].hostSlice(u16).?, 0);
        @memset(self.slot.kv_v_caches[0].hostSlice(u16).?, 0);
        @memset(self.slot.qsa_k_pools[0].hostSlice(u16).?, 0);
        @memset(self.slot.qsa_k_raw_tails[0].hostSlice(u16).?, 0);
        self.slot.qsa_k_tail_lens[0] = 0;
        self.slot.qsa_nb_cached[0] = 0;
        self.slot.kv_pos = 0;
    }

    fn argmaxLastLogits(self: *const TinyQwen4Fixture, vocab: usize) u32 {
        const row = self.slot.logits_f32.hostSlice(f32).?[0..vocab];
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (row, 0..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = @intCast(i);
            }
        }
        return best_i;
    }

    fn deinit(self: *TinyQwen4Fixture, allocator: std.mem.Allocator) void {
        allocator.free(self.slot.gdn_states);
        allocator.free(self.slot.gdn_conv_states);
        allocator.free(self.slot.kv_k_caches);
        allocator.free(self.slot.kv_v_caches);
        allocator.free(self.slot.qsa_k_pools);
        allocator.free(self.slot.qsa_k_raw_tails);
        allocator.free(self.slot.qsa_k_tail_lens);
        allocator.free(self.slot.qsa_nb_cached);
        self.weights.deinit();
        self.scratch_arena.deinit();
        self.state_arena.deinit();
        self.weights_arena.deinit();
    }
};

test "qwen4 forward_dataflow live GPU: multi-chunk prefill crossing QSA sparse threshold + uneven last chunk + sparse decode" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var fx = try TinyQwen4Fixture.init(&ctx, std.testing.allocator);
    defer fx.deinit(std.testing.allocator);

    // 2877 tokens = 5 full chunks of 512 (chunks 0..3 dense SDPA, chunk 4 crosses budget=2048 into sparse QSA + DET5)
    //             + 1 uneven final chunk of 317 tokens (sparse QSA + DET_I32 + emit_logits)
    //             + 1 decode token (m=1 sparse QSA decode).
    const prompt_len: usize = 5 * 512 + 317;
    const prompt = try std.testing.allocator.alloc(u32, prompt_len);
    defer std.testing.allocator.free(prompt);
    for (prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % 512);

    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    var pos: usize = 0;
    while (pos < prompt.len) {
        const end = @min(pos + 512, prompt.len);
        const is_last = (end == prompt.len);
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(
            qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
            &fx.scratch_arena,
            &fx.weights,
            fx.cfg,
            .hint8,
            .prefill,
            prompt[pos..end],
            &fx.slot,
            is_last,
            null,
            null,
            &tel,
        );
        pos = end;
    }
    try std.testing.expectEqual(@as(u32, @intCast(prompt_len)), fx.slot.kv_pos);
    const pf_logits = fx.slot.logits_f32.hostSlice(f32).?[0..512];
    for (pf_logits) |v| try std.testing.expect(std.math.isFinite(v));

    // Follow up with a single sparse-QSA decode token (m = 1, kv_pos = 2877)
    const pf_top = fx.argmaxLastLogits(512);
    const dec_tok = [_]u32{pf_top};
    _ = try qwen4.routes.forward_dataflow.executeForwardStep(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &fx.scratch_arena,
        &fx.weights,
        fx.cfg,
        .hint8,
        .decode_batch,
        &dec_tok,
        &fx.slot,
        true,
        null,
        null,
        &tel,
    );
    try std.testing.expectEqual(@as(u32, @intCast(prompt_len + 1)), fx.slot.kv_pos);
    for (fx.slot.logits_f32.hostSlice(f32).?[0..512]) |v| try std.testing.expect(std.math.isFinite(v));
    std.debug.print("[qwen4 multi-chunk sparse QSA + uneven tail + decode] PASS kv_pos={d} top={d}\n", .{ fx.slot.kv_pos, fx.argmaxLastLogits(512) });
}

test "qwen4 forward_dataflow live GPU: executePrefillAllLogits matches serving prefill 0-ULP on last row and causal decode on every row" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const prompt = [_]u32{ 3, 17, 5, 29, 11, 41, 7, 53, 2, 19 };
    const vocab: usize = 512;

    // 1. Multi-chunk executePrefillAllLogits (chunks [0..6) and [6..10)) captures all 10 rows.
    var fx_all = try TinyQwen4Fixture.init(&ctx, alloc);
    defer fx_all.deinit(alloc);
    const all_rows = try alloc.alloc(f32, prompt.len * vocab);
    defer alloc.free(all_rows);
    @memset(all_rows, std.math.nan(f32));

    const CollectCtx = struct {
        dst: []f32,
        base_row: usize,
        rows_seen: usize = 0,

        fn onRows(raw: *anyopaque, row_start: usize, n_rows: usize, logits_f32: []const f32) anyerror!void {
            const c: *@This() = @ptrCast(@alignCast(raw));
            const off = (c.base_row + row_start) * vocab;
            @memcpy(c.dst[off .. off + n_rows * vocab], logits_f32);
            c.rows_seen += n_rows;
        }
    };

    var tel_all: qwen4.call_telemetry.CallTelemetry = .{};
    var c1: CollectCtx = .{ .dst = all_rows, .base_row = 0 };
    _ = try qwen4.routes.forward_dataflow.executePrefillAllLogits(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &fx_all.scratch_arena,
        &fx_all.weights,
        fx_all.cfg,
        .hint8,
        prompt[0..6],
        &fx_all.slot,
        null,
        null,
        null,
        &tel_all,
        .{ .ctx = @ptrCast(&c1), .on_rows = CollectCtx.onRows },
    );
    try std.testing.expectEqual(@as(usize, 6), c1.rows_seen);

    var c2: CollectCtx = .{ .dst = all_rows, .base_row = 6 };
    _ = try qwen4.routes.forward_dataflow.executePrefillAllLogits(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &fx_all.scratch_arena,
        &fx_all.weights,
        fx_all.cfg,
        .hint8,
        prompt[6..10],
        &fx_all.slot,
        null,
        null,
        null,
        &tel_all,
        .{ .ctx = @ptrCast(&c2), .on_rows = CollectCtx.onRows },
    );
    try std.testing.expectEqual(@as(usize, 4), c2.rows_seen);
    try std.testing.expectEqual(@as(u32, @intCast(prompt.len)), fx_all.slot.kv_pos);

    // 2. Normal serving executeForwardStep prefill on the same chunks must match row 9 bit-for-bit (0-ULP).
    var fx_ref = try TinyQwen4Fixture.init(&ctx, alloc);
    defer fx_ref.deinit(alloc);
    var tel_ref: qwen4.call_telemetry.CallTelemetry = .{};
    _ = try qwen4.routes.forward_dataflow.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &fx_ref.scratch_arena, &fx_ref.weights, fx_ref.cfg, .hint8, .prefill, prompt[0..6], &fx_ref.slot, false, null, null, &tel_ref);
    _ = try qwen4.routes.forward_dataflow.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &fx_ref.scratch_arena, &fx_ref.weights, fx_ref.cfg, .hint8, .prefill, prompt[6..10], &fx_ref.slot, true, null, null, &tel_ref);
    const ref_last = fx_ref.slot.logits_f32.hostSlice(f32).?[0..vocab];
    const all_last = all_rows[9 * vocab .. 10 * vocab];
    for (all_last, ref_last) |g, w| {
        try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    }

    // 3. Token-by-token causal decode must closely match every row 0..9 (proving causal intermediate rows).
    var fx_step = try TinyQwen4Fixture.init(&ctx, alloc);
    defer fx_step.deinit(alloc);
    var tel_step: qwen4.call_telemetry.CallTelemetry = .{};
    var worst_diff: f32 = 0.0;
    for (prompt, 0..) |tok, pos| {
        const one = [_]u32{tok};
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &fx_step.scratch_arena, &fx_step.weights, fx_step.cfg, .hint8, .decode_batch, &one, &fx_step.slot, true, null, null, &tel_step);
        const step_row = fx_step.slot.logits_f32.hostSlice(f32).?[0..vocab];
        const all_row = all_rows[pos * vocab .. (pos + 1) * vocab];
        for (all_row, step_row) |g, w| {
            try std.testing.expect(std.math.isFinite(g));
            const d = @abs(g - w);
            if (d > worst_diff) worst_diff = d;
        }
    }
    try std.testing.expect(worst_diff < 0.05);
}

test "qwen4 forward_dataflow live GPU: executePrefillAllLogits served-shape 0-ULP parity (HINT8 248320 + oQ4e Q6/Q8)" {
    var probe_ctx = try qs.Context.init(std.testing.allocator);
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const prompt = [_]u32{ 11, 29, 7, 13 };

    const CollectCtx = struct {
        dst: []f32,
        vocab: usize,
        rows_seen: usize = 0,
        fn onRows(raw: *anyopaque, row_start: usize, n_rows: usize, logits_f32: []const f32) anyerror!void {
            const c: *@This() = @ptrCast(@alignCast(raw));
            const off = row_start * c.vocab;
            @memcpy(c.dst[off .. off + n_rows * c.vocab], logits_f32);
            c.rows_seen += n_rows;
        }
    };

    // 1. HINT8 served shape: H=2048, hc=4, vocab=248320 (isServedLmHeadShape == true).
    //    Must match M=1 serving prefill 0-ULP (including BF16 logit rounding) on every k=1..4
    //    and every row of m=4 (fails on tiled lm_direct_f32 paths).
    {
        const vocab: usize = 248320;
        const dir = ".zig-cache/test-qwen4-prompt-logits-hint8-served";
        defer cwd.deleteTree(io, dir) catch {};
        const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, vocab, false, 0x7800_0001);
        defer alloc.free(cfg_json);

        const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
        try std.testing.expectEqual(@as(u32, 2048), cfg.hidden_size);
        try std.testing.expectEqual(@as(u32, 4), cfg.hc_count);
        try std.testing.expect(turbonax_nax_int8.dispatch.isServedLmHeadShape(cfg.vocab_size, cfg.hidden_size));

        var exec = try qwen4.metal_executor.MetalExecutor.init(
            alloc,
            dir,
            cfg,
            .hint8,
            64,
            8,
            1,
            8 * 1024 * 1024 * 1024,
            null,
            null,
        );
        defer exec.deinit();
        try std.testing.expect(exec.weights.lm_head == .hint8);
        try std.testing.expect(exec.weights.final_mixer.down == .hint8);
        const late_before = qwen4.fc_dispatch.lateFcSpecializations();
        const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;

        const all_buf = try alloc.alloc(f32, prompt.len * vocab);
        defer alloc.free(all_buf);
        const ref_rows = try alloc.alloc(f32, prompt.len * vocab);
        defer alloc.free(ref_rows);

        // Compare executePrefillAllLogits(prompt[0..k]) row k-1 0-ULP against plain serving prefill
        // executeForwardStep(prompt[0..k], .prefill, emit_logits=true) for k=1..4.
        for (1..prompt.len + 1) |k| {
            const sub = prompt[0..k];
            exec.resetSlotState(0);
            var tel_ref: qwen4.call_telemetry.CallTelemetry = .{};
            _ = try qwen4.routes.forward_dataflow.executeForwardStep(
                exec.fcCtx(),
                &exec.scratch_arena,
                &exec.weights,
                exec.cfg,
                .hint8,
                .prefill,
                sub,
                &exec.slot_states[0],
                true,
                null,
                null,
                &tel_ref,
            );
            const ref_slice = ref_rows[(k - 1) * vocab .. k * vocab];
            @memcpy(ref_slice, exec.slot_states[0].logits_f32.hostSlice(f32).?[0..vocab]);

            exec.resetSlotState(0);
            @memset(all_buf[0 .. k * vocab], std.math.nan(f32));
            var cctx: CollectCtx = .{ .dst = all_buf[0 .. k * vocab], .vocab = vocab };
            var tel_all: qwen4.call_telemetry.CallTelemetry = .{};
            _ = try qwen4.routes.forward_dataflow.executePrefillAllLogits(
                exec.fcCtx(),
                &exec.scratch_arena,
                &exec.weights,
                exec.cfg,
                .hint8,
                sub,
                &exec.slot_states[0],
                null,
                null,
                null,
                &tel_all,
                .{ .ctx = @ptrCast(&cctx), .on_rows = CollectCtx.onRows },
            );
            try std.testing.expectEqual(k, cctx.rows_seen);

            // Row k-1 must be 0-ULP bit-equal to plain serving prefill ending at k-1.
            const got_last = all_buf[(k - 1) * vocab .. k * vocab];
            for (got_last, ref_slice) |g, w| {
                try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
            }
        }

        // For the m=4 call still in `all_buf`, verify EVERY row j in 0..4 has exact M=1 BF16
        // logit rounding (`(bits & 0xFFFF) == 0`) and matches plain serving prefill of prompt[0..j+1].
        var worst_causal_diff: f32 = 0.0;
        for (0..prompt.len) |j| {
            const got_row = all_buf[j * vocab .. (j + 1) * vocab];
            const ref_row = ref_rows[j * vocab .. (j + 1) * vocab];
            for (got_row, ref_row) |g, w| {
                try std.testing.expect(std.math.isFinite(g));
                try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(g)) & 0xFFFF);
                const d = @abs(g - w);
                if (d > worst_causal_diff) worst_causal_diff = d;
            }
        }
        try std.testing.expect(worst_causal_diff < 0.05);
        try std.testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
        if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
            try std.testing.expectEqual(rt_before, exec.ctx.dev.runtimeCompileCount());
        }
        std.debug.print("[qwen4 executePrefillAllLogits served HINT8 248320] PASS: k=1..4 0-ULP bit-exact, all 4 rows BF16-rounded, worst_causal_diff={d:.6}, late_fc=0, rt_jit=0\n", .{worst_causal_diff});
    }

    // 2. oQ4e served shape: H=2048, hc=4, real-layout Q6-G64 lm_head + Q8-G64 final_mixer.
    {
        const dir = ".zig-cache/test-qwen4-prompt-logits-oq4e-served";
        defer cwd.deleteTree(io, dir) catch {};
        const cfg_json = try buildOq4ePack(dir, .quantized);
        defer alloc.free(cfg_json);

        const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
        const vocab: usize = cfg.vocab_size;
        try std.testing.expectEqual(@as(u32, 2048), cfg.hidden_size);
        try std.testing.expectEqual(@as(u32, 4), cfg.hc_count);

        var ple_ngram = try qwen4.ple_hash.NgramHash.init(
            cfg.vocab_size,
            3,
            8,
            61,
            512,
            (qwen4.ple_hash.PleConfig{}).seed,
            0,
            248044,
        );
        var exec = try qwen4.metal_executor.MetalExecutor.init(
            alloc,
            dir,
            cfg,
            .oq4e,
            64,
            8,
            1,
            8 * 1024 * 1024 * 1024,
            &ple_ngram,
            null,
        );
        defer exec.deinit();
        try std.testing.expect(qwen4.model_weights.isAffineQ6G64(exec.weights.lm_head));
        try std.testing.expect(qwen4.model_weights.isAffineQ8G64(exec.weights.final_mixer.down));
        try std.testing.expect(qwen4.model_weights.isAffineQ8G64(exec.weights.final_mixer.up));
        const late_before = qwen4.fc_dispatch.lateFcSpecializations();
        const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;

        const all_buf = try alloc.alloc(f32, prompt.len * vocab);
        defer alloc.free(all_buf);
        const ref_rows = try alloc.alloc(f32, prompt.len * vocab);
        defer alloc.free(ref_rows);

        for (1..prompt.len + 1) |k| {
            const sub = prompt[0..k];
            exec.resetSlotState(0);
            var tel_ref: qwen4.call_telemetry.CallTelemetry = .{};
            _ = try qwen4.routes.forward_dataflow.executeForwardStep(
                exec.fcCtx(),
                &exec.scratch_arena,
                &exec.weights,
                exec.cfg,
                .oq4e,
                .prefill,
                sub,
                &exec.slot_states[0],
                true,
                null,
                &ple_ngram,
                &tel_ref,
            );
            const ref_slice = ref_rows[(k - 1) * vocab .. k * vocab];
            @memcpy(ref_slice, exec.slot_states[0].logits_f32.hostSlice(f32).?[0..vocab]);

            exec.resetSlotState(0);
            @memset(all_buf[0 .. k * vocab], std.math.nan(f32));
            var cctx: CollectCtx = .{ .dst = all_buf[0 .. k * vocab], .vocab = vocab };
            var tel_all: qwen4.call_telemetry.CallTelemetry = .{};
            _ = try qwen4.routes.forward_dataflow.executePrefillAllLogits(
                exec.fcCtx(),
                &exec.scratch_arena,
                &exec.weights,
                exec.cfg,
                .oq4e,
                sub,
                &exec.slot_states[0],
                null,
                null,
                &ple_ngram,
                &tel_all,
                .{ .ctx = @ptrCast(&cctx), .on_rows = CollectCtx.onRows },
            );
            try std.testing.expectEqual(k, cctx.rows_seen);

            const got_last = all_buf[(k - 1) * vocab .. k * vocab];
            for (got_last, ref_slice) |g, w| {
                try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
            }
        }

        var worst_causal_diff: f32 = 0.0;
        for (0..prompt.len) |j| {
            const got_row = all_buf[j * vocab .. (j + 1) * vocab];
            const ref_row = ref_rows[j * vocab .. (j + 1) * vocab];
            for (got_row, ref_row) |g, w| {
                try std.testing.expect(std.math.isFinite(g));
                const d = @abs(g - w);
                if (d > worst_causal_diff) worst_causal_diff = d;
            }
        }
        try std.testing.expect(worst_causal_diff < 0.05);
        try std.testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
        if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
            try std.testing.expectEqual(rt_before, exec.ctx.dev.runtimeCompileCount());
        }
        std.debug.print("[qwen4 executePrefillAllLogits served oQ4e Q6/Q8] PASS: k=1..4 0-ULP bit-exact, worst_causal_diff={d:.6}, late_fc=0, rt_jit=0\n", .{worst_causal_diff});
    }
}

test "qwen4_model live GPU: PleGateSigCore 0-ULP bit-exact vs CPU reference" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    const n: usize = 259; // non-multiple of 256 to exercise tail guard
    const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, 2048.0));
    const gate_sum = try arena.allocTensor(&.{@intCast(n)}, .bfloat16);
    const g_sig_out = try arena.allocTensor(&.{@intCast(n)}, .bfloat16);

    const in_u16 = gate_sum.hostSlice(u16).?;
    for (0..n) |i| {
        const v: f32 = if (i == 0) 0.0 else if (i == 1) -1e-7 else if (i == 2) 1e-7 else (@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 130)) * 3.75);
        in_u16[i] = qs.f32ToBf16(v);
    }
    @memset(g_sig_out.hostSlice(u16).?, 0xDEAD);

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try qwen4_model.dispatch.encodePleGateSig(ctx.dev, &ctx.pipelines, &enc, .{
        .gate_sum = gate_sum,
        .g_sig_out = g_sig_out,
        .inv_sqrt_h = inv_sqrt_h,
    });
    enc.end();
    _ = try cb.commitAndWait();

    const out_u16 = g_sig_out.hostSlice(u16).?;
    const g_floor = qs.bf16ToF32(qs.f32ToBf16(1e-6));
    var mismatches: usize = 0;
    for (0..n) |i| {
        const g_sc = qs.bf16ToF32(qs.f32ToBf16(qs.bf16ToF32(in_u16[i]) * inv_sqrt_h));
        const g_max = @max(@abs(g_sc), g_floor);
        const g_sqrt = qs.bf16ToF32(qs.f32ToBf16(@sqrt(g_max)));
        const g_sign: f32 = if (g_sc > 0.0) 1.0 else if (g_sc < 0.0) -1.0 else 0.0;
        const g_signed = qs.bf16ToF32(qs.f32ToBf16(g_sqrt * g_sign));
        // Exact MLX Metal `Sigmoid<bfloat>` step-by-step BF16 rounding (Rule F8).
        const ex_bf = qs.bf16ToF32(qs.f32ToBf16(@exp(@abs(g_signed))));
        const den_bf = qs.bf16ToF32(qs.f32ToBf16(1.0 + ex_bf));
        const y_u16 = qs.f32ToBf16(1.0 / den_bf);
        const expected = if (g_signed < 0.0) y_u16 else qs.f32ToBf16(1.0 - qs.bf16ToF32(y_u16));
        if (out_u16[i] != expected) mismatches += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), mismatches);
    std.debug.print("[qwen4 PleGateSigCore 0-ULP parity] PASS n={d}\n", .{n});
}

test "qwen4 forward_dataflow live GPU: failed prefill and bad idx_qk shape fail closed and recover cleanly" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var fx = try TinyQwen4Fixture.init(&ctx, std.testing.allocator);
    defer fx.deinit(std.testing.allocator);

    // 1. Mismatched idx_qk shape MUST fail closed with error.InvalidShape (never silently zero qsa_q_rot)
    const saved_idx_qk = fx.weights.layers[1].attn.full.idx_qk;
    const bad_idx_qk = try fx.weights_arena.allocTensor(&.{ 128, 2048 }, .bfloat16);
    fx.weights.layers[1].attn.full.idx_qk = .{ .bf16 = bad_idx_qk };
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    const bad_toks = [_]u32{ 1, 2, 3, 4 };
    try std.testing.expectError(error.InvalidShape, qwen4.routes.forward_dataflow.executeForwardStep(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &fx.scratch_arena,
        &fx.weights,
        fx.cfg,
        .hint8,
        .prefill,
        &bad_toks,
        &fx.slot,
        true,
        null,
        null,
        &tel,
    ));
    fx.weights.layers[1].attn.full.idx_qk = saved_idx_qk;

    // A value that no kernel serves: one step size would use it, and another would use 1e-6.
    var other_eps = fx.cfg;
    other_eps.rms_norm_eps = 1e-5;
    try std.testing.expectError(error.ModelValueNotServed, qwen4.routes.forward_dataflow.executeForwardStep(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &fx.scratch_arena,
        &fx.weights,
        other_eps,
        .hint8,
        .prefill,
        &bad_toks,
        &fx.slot,
        true,
        null,
        null,
        &tel,
    ));

    // 2. Inject a mid-encoding error AFTER beginCommandBuffer/beginCompute and scratch bindings:
    // replace layer 1 o_proj with a wrong input dimension so encodeLinear returns InvalidShape mid-CB.
    const saved_o_proj = fx.weights.layers[1].attn.full.o_proj;
    const bad_w = try fx.weights_arena.allocTensor(&.{ 2048, 2048 }, .bfloat16);
    fx.weights.layers[1].attn.full.o_proj = .{ .bf16 = bad_w };

    const fail_res = qwen4.routes.forward_dataflow.executeForwardStep(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &fx.scratch_arena,
        &fx.weights,
        fx.cfg,
        .hint8,
        .prefill,
        &bad_toks,
        &fx.slot,
        true,
        null,
        null,
        &tel,
    );
    try std.testing.expectError(error.InvalidShape, fail_res);

    // Restore valid weight, reset slot, and verify the next request succeeds cleanly (MUST NOT return Busy!).
    fx.weights.layers[1].attn.full.o_proj = saved_o_proj;
    fx.resetSlot();
    const good_toks = [_]u32{ 5, 6, 7, 8 };
    _ = try qwen4.routes.forward_dataflow.executeForwardStep(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &fx.scratch_arena,
        &fx.weights,
        fx.cfg,
        .hint8,
        .prefill,
        &good_toks,
        &fx.slot,
        true,
        null,
        null,
        &tel,
    );
    try std.testing.expectEqual(@as(u32, 4), fx.slot.kv_pos);
    for (fx.slot.logits_f32.hostSlice(f32).?[0..512]) |v| try std.testing.expect(std.math.isFinite(v));
    std.debug.print("[qwen4 failed-prefill + bad-idx_qk recovery (no Busy)] PASS top={d}\n", .{fx.argmaxLastLogits(512)});
}

test "qwen4 Step 3 live GPU: turbonax_gdn WY prefill (S=70) -> encodeGdnChunk decode continuity & parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const s_pre: i32 = 70; // 1 full chunk (64) + uneven tail (6)
    const n_chunks: i32 = 2;
    const s_qk: i32 = n_chunks * 64;

    const qkvz = try arena.allocTensor(&.{ 1, s_pre, 12288 }, .bfloat16);
    const qkv_only = try arena.allocTensor(&.{ s_pre, 8192 }, .bfloat16);
    const z_only = try arena.allocTensor(&.{ s_pre, 32, 128 }, .bfloat16);
    const ab_joined = try arena.allocTensor(&.{ 1, s_pre, 64 }, .bfloat16);
    const a_only = try arena.allocTensor(&.{ s_pre, 32 }, .bfloat16);
    const b_only = try arena.allocTensor(&.{ s_pre, 32 }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{32}, .float32);
    const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
    const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
    q_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / 128.0);
    k_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / @sqrt(128.0));

    // Deterministic pseudo-random inputs
    var rng = std.Random.DefaultPrng.init(0x51E3_6D14);
    const r = rng.random();
    const qkvz_s = qkvz.hostSlice(u16).?;
    const qkv_s = qkv_only.hostSlice(u16).?;
    const z_s = z_only.hostSlice(u16).?;
    for (0..@as(usize, @intCast(s_pre))) |row| {
        for (0..12288) |col| {
            const fv: f32 = (r.float(f32) - 0.5) * 0.6;
            const bv = qs.f32ToBf16(fv);
            qkvz_s[row * 12288 + col] = bv;
            if (col < 8192) {
                qkv_s[row * 8192 + col] = bv;
            } else {
                z_s[row * 4096 + (col - 8192)] = bv;
            }
        }
    }
    const ab_s = ab_joined.hostSlice(u16).?;
    const a_s = a_only.hostSlice(u16).?;
    const b_s = b_only.hostSlice(u16).?;
    for (0..@as(usize, @intCast(s_pre))) |row| {
        for (0..32) |hi| {
            const av = qs.f32ToBf16((r.float(f32) - 0.5) * 0.5);
            const bv = qs.f32ToBf16((r.float(f32) - 0.5) * 0.5);
            ab_s[row * 64 + hi] = av;
            ab_s[row * 64 + 32 + hi] = bv;
            a_s[row * 32 + hi] = av;
            b_s[row * 32 + hi] = bv;
        }
    }
    for (conv_w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.4);
    for (a_log.hostSlice(f32).?) |*v| v.* = -1.5 + (r.float(f32) - 0.5) * 0.8;
    for (dt_bias.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.3);
    for (norm_w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.8 + r.float(f32) * 0.4);

    // Arm 1 (Step 3 turbonax_gdn WY prefill)
    const wy_w = try arena.allocTensor(&.{ 1, 32, n_chunks, 64, 128 }, .bfloat16);
    const wy_u = try arena.allocTensor(&.{ 1, 32, n_chunks, 64, 128 }, .bfloat16);
    const wy_a = try arena.allocTensor(&.{ 1, 32, n_chunks, 64, 64 }, .bfloat16);
    const wy_gc = try arena.allocTensor(&.{ 1, 32, n_chunks, 64 }, .float32);
    const wy_q = try arena.allocTensor(&.{ 1, s_qk, 16, 128 }, .bfloat16);
    const wy_k = try arena.allocTensor(&.{ 1, s_qk, 16, 128 }, .bfloat16);
    const conv_fast = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
    const state_fast = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .float32);
    const y_fast = try arena.allocTensor(&.{ 1, s_pre, 32, 128 }, .bfloat16);

    // Arm 2 (Step 2 fallback encodeGdnConvQkNorm + encodeGdnDecayBeta + encodeGdnChunk)
    const conv_ref = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
    const state_ref = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .float32);
    @memset(conv_ref.hostSlice(u16).?, 0);
    @memset(state_ref.hostSlice(f32).?, 0.0);
    const q_ref = try arena.allocTensor(&.{ 1, s_pre, 16, 128 }, .bfloat16);
    const k_ref = try arena.allocTensor(&.{ 1, s_pre, 16, 128 }, .bfloat16);
    const v_ref = try arena.allocTensor(&.{ 1, s_pre, 32, 128 }, .bfloat16);
    const g_ref = try arena.allocTensor(&.{ 1, s_pre, 32 }, .float32);
    const b_ref = try arena.allocTensor(&.{ 1, s_pre, 32 }, .float32);
    const y_ref = try arena.allocTensor(&.{ 1, s_pre, 32, 128 }, .bfloat16);

    // 1 decode follow-up token on BOTH states to verify zero-transpose [B, HV, DV, DK] handoff!
    const dec_qkv = try arena.allocTensor(&.{ 1, 8192 }, .bfloat16);
    const dec_a = try arena.allocTensor(&.{ 1, 32 }, .bfloat16);
    const dec_b = try arena.allocTensor(&.{ 1, 32 }, .bfloat16);
    for (dec_qkv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.6);
    for (dec_a.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.5);
    for (dec_b.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.5);

    const dec_q = try arena.allocTensor(&.{ 1, 1, 16, 128 }, .bfloat16);
    const dec_k = try arena.allocTensor(&.{ 1, 1, 16, 128 }, .bfloat16);
    const dec_v = try arena.allocTensor(&.{ 1, 1, 32, 128 }, .bfloat16);
    const dec_g = try arena.allocTensor(&.{ 1, 1, 32 }, .float32);
    const dec_beta = try arena.allocTensor(&.{ 1, 1, 32 }, .float32);
    const y_dec_fast = try arena.allocTensor(&.{ 1, 1, 32, 128 }, .bfloat16);
    const y_dec_ref = try arena.allocTensor(&.{ 1, 1, 32, 128 }, .bfloat16);

    // Norm-gate-quant prefill parity (fused turbonax_gdn vs general Bf16GdnNormGate + QuantB256)
    const ngq_q_fast = try arena.allocTensor(&.{ s_pre, 4096 }, .int8);
    const ngq_s_fast = try arena.allocTensor(&.{ 16, s_pre }, .float32);
    const ngq_gated_ref = try arena.allocTensor(&.{ s_pre, 32, 128 }, .bfloat16);
    const ngq_q_ref = try arena.allocTensor(&.{ s_pre, 4096 }, .int8);
    const ngq_s_ref = try arena.allocTensor(&.{ 16, s_pre }, .float32);

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    // Arm 1 prefill
    _ = try turbonax_gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv = qkvz,
        .conv_state = null,
        .conv_w = conv_w,
        .a_in = ab_joined,
        .b_in = ab_joined,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .q_scale = q_scale,
        .k_scale = k_scale,
        .w = wy_w,
        .u = wy_u,
        .a = wy_a,
        .g_cum = wy_gc,
        .q_out = wy_q,
        .k_out = wy_k,
        .conv_out = conv_fast,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_gdn.encodeWyStateOutV6Dv8(ctx.dev, &ctx.pipelines, &enc, .{
        .q = wy_q,
        .k = wy_k,
        .w = wy_w,
        .u = wy_u,
        .a = wy_a,
        .g_cum = wy_gc,
        .state_in = null,
        .y = y_fast,
        .state_out = state_fast,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_gdn.encodeNormGateUnifiedQuant(ctx.dev, &ctx.pipelines, &enc, .{
        .y_in = y_fast,
        .z_buf = qkvz,
        .norm_w = norm_w,
        .xq_out = ngq_q_fast,
        .xs_out = ngq_s_fast,
        .z_off = 8192,
        .eps = 1e-6,
    });
    const y_fast_3d = try qs.Tensor.initContiguous(y_fast.mtlBuf(), y_fast.byteOffset(), y_fast.hostPtr(), &.{ s_pre, 32, 128 }, .bfloat16);
    _ = try turbonax_gdn.encodeNormGateUnifiedBf16(ctx.dev, &ctx.pipelines, &enc, .{
        .y_in = y_fast_3d,
        .z_buf = z_only,
        .norm_w = norm_w,
        .y_out = ngq_gated_ref,
        .z_off = 0,
        .eps = 1e-6,
    });
    enc.memoryBarrierBuffers();
    const ngq_gated_2d = try qs.Tensor.initContiguous(ngq_gated_ref.mtlBuf(), ngq_gated_ref.byteOffset(), ngq_gated_ref.hostPtr(), &.{ s_pre, 4096 }, .bfloat16);
    _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
        .x = ngq_gated_2d,
        .q = ngq_q_ref,
        .s = ngq_s_ref,
        .variant = .auto,
        .floor_s = 1e-20,
    });

    // Arm 2 prefill
    _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv_in = qkv_only,
        .conv_w = conv_w,
        .conv_state_io = conv_ref,
        .q_out = q_ref,
        .k_out = k_ref,
        .v_out = v_ref,
        .m_rows = @intCast(s_pre),
        .hk = 16,
        .hv = 32,
        .dk = 128,
        .conv_k = 4,
        .eps = 1e-6,
    });
    _ = try qwen4_model.dispatch.encodeGdnDecayBeta(ctx.dev, &ctx.pipelines, &enc, .{
        .a_in = a_only,
        .b_in = b_only,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .g_out = g_ref,
        .beta_out = b_ref,
        .m_rows = @intCast(s_pre),
        .hv = 32,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, &enc, .{
        .q_in = q_ref,
        .k_in = k_ref,
        .v_in = v_ref,
        .g_in = g_ref,
        .beta_in = b_ref,
        .state_io = state_ref,
        .y_out = y_ref,
    });
    enc.memoryBarrierBuffers();

    // Decode step on Arm 1 state (using conv_fast + state_fast!)
    const conv_fast_2d = try qs.Tensor.initContiguous(conv_fast.mtlBuf(), conv_fast.byteOffset(), conv_fast.hostPtr(), &.{ 3, 8192 }, .bfloat16);
    _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv_in = dec_qkv,
        .conv_w = conv_w,
        .conv_state_io = conv_fast_2d,
        .q_out = dec_q,
        .k_out = dec_k,
        .v_out = dec_v,
        .m_rows = 1,
        .hk = 16,
        .hv = 32,
        .dk = 128,
        .conv_k = 4,
        .eps = 1e-6,
    });
    _ = try qwen4_model.dispatch.encodeGdnDecayBeta(ctx.dev, &ctx.pipelines, &enc, .{
        .a_in = dec_a,
        .b_in = dec_b,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .g_out = dec_g,
        .beta_out = dec_beta,
        .m_rows = 1,
        .hv = 32,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, &enc, .{
        .q_in = dec_q,
        .k_in = dec_k,
        .v_in = dec_v,
        .g_in = dec_g,
        .beta_in = dec_beta,
        .state_io = state_fast,
        .y_out = y_dec_fast,
    });
    enc.memoryBarrierBuffers();

    // Decode step on Arm 2 state
    _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv_in = dec_qkv,
        .conv_w = conv_w,
        .conv_state_io = conv_ref,
        .q_out = dec_q,
        .k_out = dec_k,
        .v_out = dec_v,
        .m_rows = 1,
        .hk = 16,
        .hv = 32,
        .dk = 128,
        .conv_k = 4,
        .eps = 1e-6,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, &enc, .{
        .q_in = dec_q,
        .k_in = dec_k,
        .v_in = dec_v,
        .g_in = dec_g,
        .beta_in = dec_beta,
        .state_io = state_ref,
        .y_out = y_dec_ref,
    });
    enc.end();
    _ = try cb.commitAndWait();

    var max_y_diff: f32 = 0.0;
    for (y_fast.hostSlice(u16).?, y_ref.hostSlice(u16).?) |a_v, b_v| {
        const d = @abs(qs.bf16ToF32(a_v) - qs.bf16ToF32(b_v));
        if (d > max_y_diff) max_y_diff = d;
    }
    var max_dec_diff: f32 = 0.0;
    for (y_dec_fast.hostSlice(u16).?, y_dec_ref.hostSlice(u16).?) |a_v, b_v| {
        const d = @abs(qs.bf16ToF32(a_v) - qs.bf16ToF32(b_v));
        if (d > max_dec_diff) max_dec_diff = d;
    }
    var max_st_diff: f32 = 0.0;
    for (state_fast.hostSlice(f32).?, state_ref.hostSlice(f32).?) |a_v, b_v| {
        const d = @abs(a_v - b_v);
        if (d > max_st_diff) max_st_diff = d;
    }
    var ngq_max_q_diff: i32 = 0;
    for (ngq_q_fast.hostSlice(i8).?, ngq_q_ref.hostSlice(i8).?) |a_v, b_v| {
        const d: i32 = @intCast(@abs(@as(i32, a_v) - @as(i32, b_v)));
        if (d > ngq_max_q_diff) ngq_max_q_diff = d;
    }
    try std.testing.expect(max_y_diff < 5e-2);
    try std.testing.expect(max_dec_diff < 5e-2);
    try std.testing.expect(max_st_diff < 5e-2);
    try std.testing.expect(ngq_max_q_diff <= 1);
    std.debug.print(
        "[qwen4 Step 3 GDN WY prefill->decode parity] PASS max_y={d:.5} max_dec={d:.5} max_state={d:.5} ngq_q_diff={d}\n",
        .{ max_y_diff, max_dec_diff, max_st_diff, ngq_max_q_diff },
    );
}

test "qwen4 Step 3 live GPU: turbonax_qsa NAX INT8 prefill + split-KV decode (NS=64 & NS=65) parity vs BF16 QSA" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const m_pre: i32 = 64;
    const total_kv_65: u32 = 2065; // nb_after=516 >= 512, tail=1 -> NS=65
    const total_kv_64: u32 = 2064; // nb_after=516 >= 512, tail=0 -> NS=64
    const nb: u32 = 516;
    const l_pad: u32 = ((total_kv_65 + 3) / 4) * 4; // 2068
    const kv_cap: i32 = 2112;
    const scale: f32 = 1.0 / @sqrt(256.0);

    const qk_in = try arena.allocTensor(&.{ 1, m_pre, 640 }, .bfloat16);
    const idx_q_norm = try arena.allocTensor(&.{128}, .bfloat16);
    const pos_i32 = try arena.allocTensor(&.{1}, .int32);
    pos_i32.hostSlice(i32).?[0] = 0;
    const qsa_q_rot = try arena.allocTensor(&.{ 1, 4, m_pre, 128 }, .bfloat16);
    const k_pool = try arena.allocTensor(&.{ 1, @intCast(nb), 128 }, .bfloat16);

    const attn_q = try arena.allocTensor(&.{ 1, 16, m_pre, 256 }, .bfloat16);
    const kv_k = try arena.allocTensor(&.{ 1, 2, kv_cap, 256 }, .bfloat16);
    const kv_v = try arena.allocTensor(&.{ 1, 2, kv_cap, 256 }, .bfloat16);

    var rng = std.Random.DefaultPrng.init(0x51E3_05A1);
    const r = rng.random();
    for (qk_in.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 1.2);
    for (idx_q_norm.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.8 + r.float(f32) * 0.4);
    for (k_pool.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 1.2);
    for (attn_q.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.8);
    for (kv_k.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.8);
    for (kv_v.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.8);

    const q_q = try arena.allocTensor(&.{ 1, 4, m_pre, 128 }, .int8);
    const q_s = try arena.allocTensor(&.{4 * m_pre}, .float32);
    const pool_q = try arena.allocTensor(&.{ 1, @intCast(nb), 128 }, .int8);
    const pool_s = try arena.allocTensor(&.{@intCast(nb)}, .float32);
    const scores_f16 = try arena.allocTensor(&.{ 1, m_pre, @intCast(nb) }, .float16);
    const ids_fast = try arena.allocTensor(&.{ 1, m_pre, 512 }, .int32);

    const kv_splits = try turbonax_qsa.planKvStatsSplits(total_kv_65);
    const kv_part = try arena.allocTensor(&.{ 2, 2, @intCast(kv_splits), 256 }, .float32);
    const k_mu = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
    const vm = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
    const kq = try arena.allocTensor(&.{ 1, 2, @intCast(l_pad), 256 }, .int8);
    const vq = try arena.allocTensor(&.{ 1, 2, @intCast(l_pad), 256 }, .int8);
    const ks = try arena.allocTensor(&.{@intCast(2 * l_pad)}, .float32);
    const attn_qq = try arena.allocTensor(&.{ 1, 16, m_pre, 256 }, .int8);
    const attn_qs = try arena.allocTensor(&.{16 * m_pre}, .float32);

    const out_pre_fast = try arena.allocTensor(&.{ 1, 16, m_pre, 256 }, .bfloat16);
    const out_pre_ref = try arena.allocTensor(&.{ 1, 16, m_pre, 256 }, .bfloat16);

    // S=1 decode (NS=65 and NS=64)
    const dec_q = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
    for (dec_q.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.8);
    const dec_ids = try arena.allocTensor(&.{ 1, 1, 512 }, .int32);
    for (0..512) |bi| dec_ids.hostSlice(i32).?[bi] = @intCast(bi);
    const pacc65 = try arena.allocTensor(&.{ 16, 65, 256 }, .float32);
    const pml65 = try arena.allocTensor(&.{ 16, 65, 2 }, .float32);
    const out_dec65_fast = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
    const out_dec65_ref = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
    const pacc64 = try arena.allocTensor(&.{ 16, 64, 256 }, .float32);
    const pml64 = try arena.allocTensor(&.{ 16, 64, 2 }, .float32);
    const out_dec64_fast = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);

    var kv_k_act = kv_k;
    kv_k_act.shape[2] = @intCast(total_kv_65);
    var kv_v_act = kv_v;
    kv_v_act.shape[2] = @intCast(total_kv_65);

    const q_offset: i32 = @intCast(total_kv_65 - @as(u32, @intCast(m_pre)));

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try turbonax_qsa.encodePrepIdxQ(ctx.dev, &ctx.pipelines, &enc, .{
        .qk = qk_in,
        .q_norm = idx_q_norm,
        .pos = pos_i32,
        .out = qsa_q_rot,
        .rope_dims = 64,
        .rope_theta = 10_000_000.0,
        .eps = 1e-6,
        .use_offset = true,
        .offset = q_offset,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.int8.encodeInt8RowQuant(ctx.dev, &ctx.pipelines, &enc, .{
        .src = qsa_q_rot,
        .q_out = q_q,
        .s_out = q_s,
    });
    _ = try turbonax_qsa.int8.encodeInt8RowQuant(ctx.dev, &ctx.pipelines, &enc, .{
        .src = k_pool,
        .q_out = pool_q,
        .s_out = pool_s,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.encodeScoreI8(ctx.dev, &ctx.pipelines, &enc, .{
        .q_q = q_q,
        .q_s = q_s,
        .pool_q = pool_q,
        .pool_s = pool_s,
        .out = scores_f16,
        .causal_off = q_offset,
        .causal_ratio = 4,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
        .scores = scores_f16,
        .ids = ids_fast,
        .q_offset = q_offset,
        .ratio = 4,
        .policy = .f16_t128_k512_d8,
    });
    enc.memoryBarrierBuffers();

    _ = try turbonax_qsa.encodeKvStatsPart(ctx.dev, &ctx.pipelines, &enc, .{
        .k = kv_k_act,
        .v = kv_v_act,
        .part = kv_part,
    });
    _ = try turbonax_qsa.int8.encodeInt8RowQuantD256(ctx.dev, &ctx.pipelines, &enc, .{
        .src = attn_q,
        .q_out = attn_qq,
        .s_out = attn_qs,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.encodeKvStatsMerge(ctx.dev, &ctx.pipelines, &enc, .{
        .part = kv_part,
        .k_mu = k_mu,
        .vm = vm,
        .k_len = total_kv_65,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.encodeKvPrep256(ctx.dev, &ctx.pipelines, &enc, .{
        .k = kv_k_act,
        .v = kv_v_act,
        .k_mu = k_mu,
        .vm = vm,
        .kq = kq,
        .ks = ks,
        .vq = vq,
        .blk_kv = true,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.encodePrefillNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, .{
        .q_q = attn_qq,
        .q_s = attn_qs,
        .k_q = kq,
        .k_s = ks,
        .v_q = vq,
        .vm = vm,
        .blocks = ids_fast,
        .out = out_pre_fast,
        .offset = q_offset,
        .k_len = total_kv_65,
        .scale = scale,
    });
    // Reference BF16 prefill on the exact same selected block IDs
    const ids_2d = try qs.Tensor.initContiguous(ids_fast.mtlBuf(), ids_fast.byteOffset(), ids_fast.hostPtr(), &.{ m_pre, 512 }, .int32);
    _ = try turbonax_qsa.bf16.encodeQsaGatherPrefill(ctx.dev, &ctx.pipelines, &enc, .{
        .q = attn_q,
        .k = kv_k_act,
        .v = kv_v_act,
        .blk_ids = ids_2d,
        .out = out_pre_ref,
    }, .{
        .blk_size = 4,
        .q_offset = @intCast(q_offset),
        .local_tail = true,
        .scale = scale,
    });

    // Decode NS=65 (`total_kv = 2065`, tail = 1) vs BF16 decode
    const plan65 = try turbonax_qsa.QsaDecodeSplitPlan.init(total_kv_65, 512, 4);
    try std.testing.expectEqual(@as(u32, 65), plan65.n_splits);
    _ = try turbonax_qsa.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
        .q = dec_q,
        .k = kv_k,
        .v = kv_v,
        .blocks = dec_ids,
        .pacc = pacc65,
        .pml = pml65,
        .scale = scale,
        .plan = plan65,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
        .pacc = pacc65,
        .pml = pml65,
        .out = out_dec65_fast,
        .plan = plan65,
    });
    enc.memoryBarrierBuffers();

    // BF16 decode reference (uses QSA_DECODE_MERGE_NS)
    const fb_ns: i32 = @intCast(turbonax_qsa.bf16.QSA_DECODE_MERGE_NS);
    const fb_pacc = try qs.Tensor.initContiguous(pacc65.mtlBuf(), pacc65.byteOffset(), pacc65.hostPtr(), &.{ 16, fb_ns, 256 }, .float32);
    const fb_pml = try qs.Tensor.initContiguous(pml65.mtlBuf(), pml65.byteOffset(), pml65.hostPtr(), &.{ 16, fb_ns, 2 }, .float32);
    const dec_ids_2d = try qs.Tensor.initContiguous(dec_ids.mtlBuf(), dec_ids.byteOffset(), dec_ids.hostPtr(), &.{ 1, 512 }, .int32);
    _ = try turbonax_qsa.bf16.encodeQsaGatherDecodePartial(ctx.dev, &ctx.pipelines, &enc, .{
        .q = dec_q,
        .k = kv_k_act,
        .v = kv_v_act,
        .blocks = dec_ids_2d,
        .pacc = fb_pacc,
        .pml = fb_pml,
    }, .{
        .ratio = 4,
        .k_len = total_kv_65,
        .n_splits = turbonax_qsa.bf16.QSA_DECODE_MERGE_NS,
        .scale = scale,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
        .pacc = fb_pacc,
        .pml = fb_pml,
        .out = out_dec65_ref,
    });

    // Decode NS=64 (`total_kv = 2064`, tail = 0)
    const plan64 = try turbonax_qsa.QsaDecodeSplitPlan.init(total_kv_64, 512, 4);
    try std.testing.expectEqual(@as(u32, 64), plan64.n_splits);
    _ = try turbonax_qsa.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
        .q = dec_q,
        .k = kv_k,
        .v = kv_v,
        .blocks = dec_ids,
        .pacc = pacc64,
        .pml = pml64,
        .scale = scale,
        .plan = plan64,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
        .pacc = pacc64,
        .pml = pml64,
        .out = out_dec64_fast,
        .plan = plan64,
    });
    enc.end();
    _ = try cb.commitAndWait();

    var max_pre_diff: f32 = 0.0;
    for (out_pre_fast.hostSlice(u16).?, out_pre_ref.hostSlice(u16).?) |a_v, b_v| {
        const d = @abs(qs.bf16ToF32(a_v) - qs.bf16ToF32(b_v));
        if (d > max_pre_diff) max_pre_diff = d;
    }
    var max_dec_diff: f32 = 0.0;
    for (out_dec65_fast.hostSlice(u16).?, out_dec65_ref.hostSlice(u16).?) |a_v, b_v| {
        const d = @abs(qs.bf16ToF32(a_v) - qs.bf16ToF32(b_v));
        if (d > max_dec_diff) max_dec_diff = d;
    }
    for (out_dec64_fast.hostSlice(u16).?) |v| try std.testing.expect(std.math.isFinite(qs.bf16ToF32(v)));
    try std.testing.expect(max_pre_diff < 3e-2);
    try std.testing.expect(max_dec_diff < 5e-3);
    std.debug.print(
        "[qwen4 Step 3 QSA NAX INT8 prefill + split-KV decode NS=64/65 parity] PASS max_pre={d:.5} max_dec65={d:.5}\n",
        .{ max_pre_diff, max_dec_diff },
    );
}

test "qwen4 Step 3 live GPU: dryRunVerifyScratch lockstep with full Qwen4-35B-A3B GDN+QSA dims" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const cfg = qwen4.served_model.withServedSizes(.{
        .model_type = "qwen4_moe",
        .pack_format = .hint8,
        .vocab_size = 248320,
        .num_hidden_layers = 40,
        .full_attention_interval = 4,
        .has_ple = true,
        .hint8 = .{ .enabled = true, .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
    });
    const ctx_win: u32 = 4096;
    const chunk: u32 = 512;
    const bytes = qwen4.routes.forward_dataflow.computeExecutorScratchBytes(cfg, .hint8, ctx_win, chunk, 16, 32, 16, 128, 512, 2048, 4, true, 16);
    var scratch = try ctx.createArena(@intCast(bytes));
    defer scratch.deinit();

    const pre_spec: qwen4.routes.forward_dataflow.StepScratchSpec = .{
        .cfg = cfg,
        .active_route = .hint8,
        .regime = .prefill,
        .tokens_in_step = chunk,
        .qsa_nb = ctx_win / 4,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 4,
        .has_ple = true,
        .ple_n_heads = 16,
        .ple_ngram_size = 2,
        .emit_logits = true,
    };
    const used_pre = try qwen4.routes.forward_dataflow.dryRunVerifyScratch(&scratch, pre_spec);
    const exact_pre = qwen4.routes.forward_dataflow.exactStepScratchBytes(pre_spec);
    try std.testing.expect(used_pre <= exact_pre);

    var dec_spec = pre_spec;
    dec_spec.regime = .tree_verify;
    dec_spec.tokens_in_step = 16;
    const used_dec = try qwen4.routes.forward_dataflow.dryRunVerifyScratch(&scratch, dec_spec);
    const exact_dec = qwen4.routes.forward_dataflow.exactStepScratchBytes(dec_spec);
    try std.testing.expect(used_dec <= exact_dec);

    // Also verify 32K ctx / 18432 chunk math stays strictly finite and real fast-caps stays < 2.5 GiB.
    const big_bytes = qwen4.routes.forward_dataflow.computeExecutorScratchBytes(cfg, .hint8, 32768, 18432, 16, 32, 16, 128, 512, 2048, 4, true, 16);
    const fast_big_bytes = qwen4.routes.forward_dataflow.computeExecutorScratchBytesWithCaps(cfg, .hint8, 32768, 18432, 16, 32, 16, 128, 512, 2048, 4, true, 16, qwen4.routes.forward_dataflow.FastWeightCaps.all_fast);
    try std.testing.expect(big_bytes > 1024 * 1024 * 1024);
    try std.testing.expect(big_bytes < 16 * @as(u64, 1024 * 1024 * 1024));
    try std.testing.expect(fast_big_bytes < 2500 * 1024 * 1024);
    std.debug.print("[qwen4 Step 3 dryRunVerifyScratch exact 1:1 lockstep] PASS pre={d}B dec={d}B fallback_18432={d}MiB fast_18432={d}MiB\n", .{
        used_pre, used_dec, big_bytes / (1024 * 1024), fast_big_bytes / (1024 * 1024),
    });
}

test "qwen4 Step 4 live GPU parity: linear_dispatch hint8 uses turbonax_nax_int8.encodeGemv for M=1,4,12" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const K: i32 = 2048;
    const N: i32 = 512;
    const lin = try makeTinyHint8Linear(&arena, N, K, 0x9182_7364);

    for ([_]i32{ 1, 4, 12 }) |M| {
        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        fillBf16(x.hostSlice(u16).?, 0x5500 +% @as(u64, @intCast(M)), 0.35);

        const x_rot_ref = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const y_got = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_ref = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const lin_sc: qwen4.linear_dispatch.LinearScratch = .{
            .rot_bf16 = try arena.allocTensor(&.{ M, K }, .bfloat16),
            .quant_i8 = try arena.allocTensor(&.{ M, K }, .int8),
            .quant_s = try arena.allocTensor(&.{ @divExact(K, 256), M }, .float32),
        };
        var act_cache: qwen4.linear_dispatch.ActCache = .{};

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x, lin, y_got, &act_cache, lin_sc);
        enc.memoryBarrierBuffers();
        // Direct turbonax_nax_int8.encodeGemv reference on the same H256-rotated activation
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .x_rot = x_rot_ref,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_rot_ref,
            .w_q = lin.hint8.w_q,
            .w_s = lin.hint8.w_s,
            .y_out = y_ref,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Must have populated x_rot_bf16 (and NOT quantized to INT8) for all M in {1, 4, 12}!
        try std.testing.expect(act_cache.x_rot_bf16 != null);
        try std.testing.expect(act_cache.x_q == null);
        try std.testing.expectEqualSlices(u16, y_ref.hostSlice(u16).?, y_got.hostSlice(u16).?);
    }
    std.debug.print("[qwen4 Step 4 turbonax_nax_int8.encodeGemv BM=1,4,12 0-ULP parity] PASS\n", .{});
}

test "qwen4#174: a HINT8 linear with a partial column tile writes every column, M=13 and 16" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    // N = 96 is one and a half column tiles. The reference has 32 more output columns, so a core
    // computes it in whole tiles; its first 96 columns are the expected bits. Above K = 256 the
    // two cores add the weight blocks in a different order, so there the reference is the same core.
    const N = 96;
    const N_REF = 128;
    // Up to 12 rows take the GEMV kernels; 13 to 16 rows are where the dense core is chosen.
    const Case = struct { M: i32, K: i32, ref: turbonax_nax_int8.generic_dispatch.CoreKind };
    for ([_]Case{
        .{ .M = 13, .K = 256, .ref = .narrow_m16_bn64 },
        .{ .M = 16, .K = 256, .ref = .narrow_m16_bn64 },
        .{ .M = 13, .K = 512, .ref = .dense_bm64 },
        .{ .M = 16, .K = 512, .ref = .dense_bm64 },
    }) |c| {
        const M = c.M;
        const K = c.K;
        const wide = try makeTinyHint8Linear(&arena, N_REF, K, 0x174);
        for (wide.hint8.w_s.hostSlice(f32).?, 0..) |*v, i| v.* = 0.001 + 0.00001 * @as(f32, @floatFromInt(i));
        const lin = try makeTinyHint8Linear(&arena, N, K, 0x174);
        const w_q = lin.hint8.w_q.hostSlice(i8).?;
        @memcpy(w_q, wide.hint8.w_q.hostSlice(i8).?[0..w_q.len]);
        for (0..@intCast(@divExact(K, 256))) |b| {
            @memcpy(lin.hint8.w_s.hostSlice(f32).?[b * N ..][0..N], wide.hint8.w_s.hostSlice(f32).?[b * N_REF ..][0..N]);
        }

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        fillBf16(x.hostSlice(u16).?, 0x1740 +% @as(u64, @intCast(M)), 0.35);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_ref = try arena.allocTensor(&.{ M, N_REF }, .bfloat16);
        @memset(y.hostSlice(u16).?, 0xA5A5);
        const lin_sc: qwen4.linear_dispatch.LinearScratch = .{
            .quant_i8 = try arena.allocTensor(&.{ M, K }, .int8),
            .quant_s = try arena.allocTensor(&.{ @divExact(K, 256), M }, .float32),
        };
        var act_cache: qwen4.linear_dispatch.ActCache = .{};

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x, lin, y, &act_cache, lin_sc);
        _ = try turbonax_nax_int8.generic_dispatch.encodeDense(ctx.dev, &ctx.pipelines, &enc, c.ref, .{
            .x_q = act_cache.x_q.?,
            .x_scales = act_cache.x_s.?,
        }, .{ .i8_b256f = .{ .w_q = wide.hint8.w_q, .w_s = wide.hint8.w_s } }, .none, y_ref);
        enc.end();
        _ = try cb.commitAndWait();

        for (0..@intCast(M)) |row| {
            try std.testing.expectEqualSlices(u16, y_ref.hostSlice(u16).?[row * N_REF ..][0..N], y.hostSlice(u16).?[row * N ..][0..N]);
        }
    }
}

test "qwen4 MoE Stage-2 DET_I32=2 vs bounded det5 overflow: >262144 Q22 overflows poison det5 with NaN while unbounded DET_I32=2 stays exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // M=256, H=2048 -> 524,288 elements (> DET5_LOG_CAP=262,144), all forced to overflow Q22 (|v| >= 32.0).
    // Proves bounded det5 trips ht_stat bit 1 and poisons output with NaN (caught by verifyFiniteLogits),
    // while qwen4's unbounded DET_I32=2 path produces exact, finite results matching f64.
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 256;
    const H: i32 = 2048;
    const K: i32 = 256; // 1 block of 256
    const total_elems: usize = @intCast(M * H);

    const x_q = try arena.allocTensor(&.{ M, K }, .int8);
    const x_s = try arena.allocTensor(&.{ 1, M }, .float32);
    const w_q = try arena.allocTensor(&.{ H, K }, .int8); // E=1 flattened [E*H, K]
    const w_s = try arena.allocTensor(&.{ 1, H }, .float32); // E=1 flattened [E*nb, H]
    const offs = try arena.allocTensor(&.{2}, .uint32);
    const toks = try arena.allocTensor(&.{M}, .uint32);
    const rws = try arena.allocTensor(&.{M}, .float32);
    const shared = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const gate = try arena.allocTensor(&.{M}, .bfloat16);

    @memset(x_q.hostSlice(i8).?, 127);
    @memset(x_s.hostSlice(f32).?, 1.0);
    @memset(w_q.hostSlice(i8).?, 127);
    @memset(w_s.hostSlice(f32).?, 0.0001); // 256 * 127 * 127 * 0.0001 = 412.9024 >> 32.0 (Q22 overflow on EVERY element!)
    offs.hostSlice(u32).?[0] = 0;
    offs.hostSlice(u32).?[1] = @intCast(M);
    for (0..@as(usize, @intCast(M))) |i| toks.hostSlice(u32).?[i] = @intCast(i);
    @memset(rws.hostSlice(f32).?, 1.0);
    @memset(shared.hostSlice(u16).?, qs.f32ToBf16(2.0));
    @memset(gate.hostSlice(u16).?, qs.f32ToBf16(0.0)); // sigmoid(0) = 0.5 -> +1.0

    const y_acc_d5 = try arena.allocTensor(&.{ M, H }, .int32);
    const d5_ovf_idx = try arena.allocTensor(&.{262144}, .uint32);
    const d5_ovf_val = try arena.allocTensor(&.{262144}, .int32);
    const d5_ovf_cnt = try arena.allocTensor(&.{1}, .uint32);
    const d5_ht_key = try arena.allocTensor(&.{524288}, .uint32);
    const d5_ht_val = try arena.allocTensor(&.{524288}, .int32);
    const d5_bloom = try arena.allocTensor(&.{4096}, .uint32);
    const d5_ht_stat = try arena.allocTensor(&.{1}, .uint32);
    const y_out_d5 = try arena.allocTensor(&.{ M, H }, .bfloat16);

    const y_acc_d2 = try arena.allocTensor(&.{ M, H }, .int32);
    const y_hi_d2 = try arena.allocTensor(&.{ M, H }, .int32);
    const y_ovf_d2 = try arena.allocTensor(&.{1}, .uint32);
    const y_rovf_d2 = try arena.allocTensor(&.{@divExact(M, 32)}, .uint32);
    const y_out_d2 = try arena.allocTensor(&.{ M, H }, .bfloat16);

    @memset(y_acc_d5.hostSlice(i32).?, 0);
    @memset(d5_ovf_cnt.hostSlice(u32).?, 0);
    @memset(d5_ht_key.hostSlice(u32).?, 0);
    @memset(d5_ht_val.hostSlice(i32).?, 0);
    @memset(d5_bloom.hostSlice(u32).?, 0);
    @memset(d5_ht_stat.hostSlice(u32).?, 0);

    @memset(y_acc_d2.hostSlice(i32).?, 0);
    @memset(y_hi_d2.hostSlice(i32).?, 0);
    @memset(y_ovf_d2.hostSlice(u32).?, 0);
    @memset(y_rovf_d2.hostSlice(u32).?, 0);

    const w_spec: turbonax_nax_int8.generic_dispatch.WeightSpec = .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } };
    const max_m_tiles: u32 = @intCast(@divExact(M, 32));

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    // 1) Bounded det5: overflows 262,144-entry log -> ht_stat bit 1 -> NaN poison
    _ = try turbonax_nax_int8.generic_dispatch.encodeMoe(ctx.dev, &ctx.pipelines, &enc, .{ .expert_offsets = offs, .token_indices = toks }, .{ .x_q = x_q, .x_scales = x_s }, w_spec, .{ .det5_scatter = .{
        .scatter_indices = toks,
        .route_weights = rws,
        .ovf_idx = d5_ovf_idx,
        .ovf_val = d5_ovf_val,
        .ovf_cnt = d5_ovf_cnt,
    } }, y_acc_d5, max_m_tiles);
    enc.memoryBarrierBuffers();
    _ = try turbonax_nax_int8.moe_det_i32.encodeDet5HashBuild(ctx.dev, &ctx.pipelines, &enc, .{
        .ovf_idx = d5_ovf_idx,
        .ovf_val = d5_ovf_val,
        .ovf_cnt = d5_ovf_cnt,
        .ht_key = d5_ht_key,
        .ht_val = d5_ht_val,
        .ovf_bloom = d5_bloom,
        .ht_stat = d5_ht_stat,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_nax_int8.moe_det_i32.encodeDet5FinalizeShared(ctx.dev, &ctx.pipelines, &enc, .{
        .y_acc = y_acc_d5,
        .ht_key = d5_ht_key,
        .ht_val = d5_ht_val,
        .ovf_bloom = d5_bloom,
        .ht_stat = d5_ht_stat,
        .shared = shared,
        .gate = gate,
        .y_out = y_out_d5,
    });

    // 2) Unbounded DET_I32=2: exact finite output with zero fixed-table limit
    _ = try turbonax_nax_int8.generic_dispatch.encodeMoe(ctx.dev, &ctx.pipelines, &enc, .{ .expert_offsets = offs, .token_indices = toks }, .{ .x_q = x_q, .x_scales = x_s }, w_spec, .{ .det_i32_scatter = .{
        .scatter_indices = toks,
        .route_weights = rws,
        .y_hi = y_hi_d2,
        .y_ovf = y_ovf_d2,
        .y_row_ovf = y_rovf_d2,
    } }, y_acc_d2, max_m_tiles);
    enc.memoryBarrierBuffers();
    _ = try turbonax_nax_int8.moe_det_i32.encodeDetI32FinalizeShared(ctx.dev, &ctx.pipelines, &enc, .{
        .y_acc = y_acc_d2,
        .y_hi = y_hi_d2,
        .y_ovf = y_ovf_d2,
        .y_row_ovf = y_rovf_d2,
        .shared = shared,
        .gate = gate,
        .y_out = y_out_d2,
    });
    enc.end();
    _ = try cb.commitAndWait();

    // Verify bounded det5 overflowed and poisoned outputs with NaN
    const ovf_cnt = d5_ovf_cnt.hostSlice(u32).?[0];
    const ht_stat = d5_ht_stat.hostSlice(u32).?[0];
    try std.testing.expect(ovf_cnt == total_elems and ovf_cnt > 262144);
    try std.testing.expect((ht_stat & 2) != 0);
    const d5_out = y_out_d5.hostSlice(u16).?;
    try std.testing.expect(std.math.isNan(bf16ToF32(d5_out[0])));
    try std.testing.expectError(error.NonFiniteLogits, qwen4.routes.forward_dataflow.verifyFiniteLogits(&.{bf16ToF32(d5_out[0])}));

    // Verify unbounded DET_I32=2 handled all 524,288 Q22 overflows cleanly with exact finite output
    try std.testing.expect(y_ovf_d2.hostSlice(u32).?[0] != 0);
    const expected_f32: f32 = 256.0 * 127.0 * 127.0 * 0.0001 + 1.0; // 413.9024 -> bf16 414.0
    const expected_bf16: u16 = qs.f32ToBf16(expected_f32);
    const d2_out = y_out_d2.hostSlice(u16).?;
    for (d2_out) |bits| {
        const v = bf16ToF32(bits);
        try std.testing.expect(std.math.isFinite(v));
        const diff_ulp = @abs(@as(i32, bits) - @as(i32, expected_bf16));
        try std.testing.expect(diff_ulp <= 1);
    }
    std.debug.print("[qwen4 DET_I32=2 vs det5 overflow] PASS det5(ovf_cnt={d},ht_stat={d})->NaN; det_i32=2(ovf={d})->{d:.2} exact\n", .{
        ovf_cnt, ht_stat, y_ovf_d2.hostSlice(u32).?[0], bf16ToF32(d2_out[0]),
    });
}

test "qwen4 Stage 2: QkviSplitCore 0-ULP bit-exact parity across M=1,7,137" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    for ([_]u32{ 1, 7, 137 }) |m_u32| {
        try arena.reset();
        const m: i32 = @intCast(m_u32);
        const qkvi = try arena.allocTensor(&.{ m, 9856 }, .bfloat16);
        const q_raw = try arena.allocTensor(&.{ m, 16, 256 }, .bfloat16);
        const q_gate = try arena.allocTensor(&.{ m, 16, 256 }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ m, 2, 256 }, .bfloat16);
        const v_raw = try arena.allocTensor(&.{ m, 2, 256 }, .bfloat16);
        const qsa_qk = try arena.allocTensor(&.{ m, 640 }, .bfloat16);
        const qsa_k = try arena.allocTensor(&.{ m, 128 }, .bfloat16);

        const src = qkvi.hostSlice(u16).?;
        for (0..m_u32) |r| {
            for (0..9856) |c| {
                // Deterministic non-repeating bit pattern per (row, col)
                src[r * 9856 + c] = @truncate((r * 9857 + c * 31 + 17) ^ 0x3C00);
            }
        }
        @memset(q_raw.hostSlice(u16).?, 0);
        @memset(q_gate.hostSlice(u16).?, 0);
        @memset(k_raw.hostSlice(u16).?, 0);
        @memset(v_raw.hostSlice(u16).?, 0);
        @memset(qsa_qk.hostSlice(u16).?, 0);
        @memset(qsa_k.hostSlice(u16).?, 0);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeQkviSplit(ctx.dev, &ctx.pipelines, &enc, .{
            .qkvi = qkvi,
            .q_raw = q_raw,
            .q_gate = q_gate,
            .k_raw = k_raw,
            .v_raw = v_raw,
            .qsa_qk_raw = qsa_qk,
            .qsa_k_raw = qsa_k,
            .m_rows = m_u32,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const qr_s = q_raw.hostSlice(u16).?;
        const qg_s = q_gate.hostSlice(u16).?;
        const kr_s = k_raw.hostSlice(u16).?;
        const vr_s = v_raw.hostSlice(u16).?;
        const qk_s = qsa_qk.hostSlice(u16).?;
        const sk_s = qsa_k.hostSlice(u16).?;

        for (0..m_u32) |r| {
            const row = src[r * 9856 .. (r + 1) * 9856];
            for (0..16) |h_i| {
                for (0..256) |d_i| {
                    try std.testing.expectEqual(row[(h_i * 2) * 256 + d_i], qr_s[(r * 16 + h_i) * 256 + d_i]);
                    try std.testing.expectEqual(row[(h_i * 2 + 1) * 256 + d_i], qg_s[(r * 16 + h_i) * 256 + d_i]);
                }
            }
            for (0..512) |c| {
                try std.testing.expectEqual(row[8192 + c], kr_s[r * 512 + c]);
                try std.testing.expectEqual(row[8704 + c], vr_s[r * 512 + c]);
            }
            for (0..640) |c| {
                try std.testing.expectEqual(row[9216 + c], qk_s[r * 640 + c]);
            }
            for (0..128) |c| {
                try std.testing.expectEqual(row[9728 + c], sk_s[r * 128 + c]);
            }
        }
    }
    std.debug.print("[qwen4 Stage 2 QkviSplitCore 0-ULP parity] PASS M=1,7,137\n", .{});
}

test "qwen4 Stage 2: NaN-poisoned unused KV/QSA caches produce bit-exact logits on prefill (>2048 QSA) and decode" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var fx_clean = try TinyQwen4Fixture.init(&ctx, std.testing.allocator);
    defer fx_clean.deinit(std.testing.allocator);

    var fx_nan = try TinyQwen4Fixture.init(&ctx, std.testing.allocator);
    defer fx_nan.deinit(std.testing.allocator);

    // Poison 100% of KV caches, QSA K-pools, and QSA raw tails with BF16 quiet NaN (0x7FC0).
    // Skipping the 640 MB KV memset in `resetSlotState` is only safe if zero unused tail slots
    // are ever read during dense SDPA, sparse QSA (>2048), or decode steps.
    const BF16_QNAN: u16 = 0x7FC0;
    for (fx_nan.slot.kv_k_caches) |kc| @memset(kc.hostSlice(u16).?, BF16_QNAN);
    for (fx_nan.slot.kv_v_caches) |vc| @memset(vc.hostSlice(u16).?, BF16_QNAN);
    for (fx_nan.slot.qsa_k_pools) |kp| @memset(kp.hostSlice(u16).?, BF16_QNAN);
    for (fx_nan.slot.qsa_k_raw_tails) |kt| @memset(kt.hostSlice(u16).?, BF16_QNAN);

    // Multi-chunk prefill crossing QSA sparse budget (2048) with uneven final chunk: 2317 tokens.
    const prompt_len: usize = 4 * 512 + 269;
    const prompt = try std.testing.allocator.alloc(u32, prompt_len);
    defer std.testing.allocator.free(prompt);
    for (prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 3) % 512);

    var tel_clean: qwen4.call_telemetry.CallTelemetry = .{};
    var tel_nan: qwen4.call_telemetry.CallTelemetry = .{};
    var pos: usize = 0;
    while (pos < prompt.len) {
        const end = @min(pos + 512, prompt.len);
        const is_last = (end == prompt.len);
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(
            qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
            &fx_clean.scratch_arena,
            &fx_clean.weights,
            fx_clean.cfg,
            .hint8,
            .prefill,
            prompt[pos..end],
            &fx_clean.slot,
            is_last,
            null,
            null,
            &tel_clean,
        );
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(
            qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
            &fx_nan.scratch_arena,
            &fx_nan.weights,
            fx_nan.cfg,
            .hint8,
            .prefill,
            prompt[pos..end],
            &fx_nan.slot,
            is_last,
            null,
            null,
            &tel_nan,
        );
        pos = end;
    }

    const pf_clean = fx_clean.slot.logits_f32.hostSlice(f32).?[0..512];
    const pf_nan = fx_nan.slot.logits_f32.hostSlice(f32).?[0..512];
    for (pf_clean, pf_nan) |a, b| {
        try std.testing.expect(std.math.isFinite(a));
        try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }

    // Sparse QSA decode step (m = 1, kv_pos = 2317) while unused KV/QSA tail remains NaN-poisoned.
    const tok = [_]u32{fx_clean.argmaxLastLogits(512)};
    _ = try qwen4.routes.forward_dataflow.executeForwardStep(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &fx_clean.scratch_arena,
        &fx_clean.weights,
        fx_clean.cfg,
        .hint8,
        .decode_batch,
        &tok,
        &fx_clean.slot,
        true,
        null,
        null,
        &tel_clean,
    );
    _ = try qwen4.routes.forward_dataflow.executeForwardStep(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &fx_nan.scratch_arena,
        &fx_nan.weights,
        fx_nan.cfg,
        .hint8,
        .decode_batch,
        &tok,
        &fx_nan.slot,
        true,
        null,
        null,
        &tel_nan,
    );

    const dec_clean = fx_clean.slot.logits_f32.hostSlice(f32).?[0..512];
    const dec_nan = fx_nan.slot.logits_f32.hostSlice(f32).?[0..512];
    for (dec_clean, dec_nan) |a, b| {
        try std.testing.expect(std.math.isFinite(a));
        try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }
    std.debug.print("[qwen4 Stage 2 NaN-poisoned KV/QSA tail parity] PASS bit-exact prefill+decode kv_pos={d}\n", .{fx_nan.slot.kv_pos});
}

test "qwen4 Stage 2: AOT qwen4_served.metallib covers all served kernels with zero runtime JIT compiles" {
    const aot = qwen4.metal_executor.served_aot;
    try std.testing.expect(aot.enabled);
    try std.testing.expect(aot.unit_count >= 100);
    try std.testing.expect(aot.archives.len >= 1);
    var total_manifest_entries: usize = 0;
    for (aot.archives) |arch| {
        try std.testing.expect(std.mem.startsWith(u8, arch.metallib, "MTLB"));
        try std.testing.expect(arch.manifest.len > 0);
        total_manifest_entries += arch.manifest.len;
    }
    try std.testing.expectEqual(aot.unit_count, total_manifest_entries);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    const rt_before: u64 = if (@hasDecl(qs.Device, "runtimeCompileCount")) ctx.dev.runtimeCompileCount() else 0;
    const misses_before: u64 = catalog.precompiled_catalog.missCount();
    const w_h8 = try qwen4.served_capture.warmServedPipelines(std.testing.allocator, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture());
    const w_o4 = try qwen4.served_capture.warmServedPipelines(std.testing.allocator, &ctx, .oq4e, qwen4.step_forms.ServedKeys.forAotCapture());
    try std.testing.expect(w_h8 > 0 and w_o4 > 0);

    // Explicitly exercise EVERY reachable sparse QSA decode split (`NS=64` & `NS=65`, `rem in 0..RATIO_SERVED`)
    // AND every `selectQsaPackedPolicy` (`f16_t128_k512_d8`, `f16_t512_k512_d8`, `f16_t512_k512_d11`)
    // on the live Metal device to prove 0 runtime JIT compiles on long prompts (`total_kv >= 2052`).
    {
        var qsa_arena = try ctx.createArena(64 * 1024 * 1024);
        defer qsa_arena.deinit();
        const q_t = try qsa_arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const k_t = try qsa_arena.allocTensor(&.{ 1, 2, 2060, 256 }, .bfloat16);
        const v_t = try qsa_arena.allocTensor(&.{ 1, 2, 2060, 256 }, .bfloat16);
        const blks = try qsa_arena.allocTensor(&.{ 1, 1, 512 }, .int32);
        const pacc65 = try qsa_arena.allocTensor(&.{ 16, 65, 256 }, .float32);
        const pml65 = try qsa_arena.allocTensor(&.{ 16, 65, 2 }, .float32);
        const out_t = try qsa_arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const sc_d8_s = try qsa_arena.allocTensor(&.{ 1, 1, 513 }, .float16);
        const sc_d8_l = try qsa_arena.allocTensor(&.{ 1, 1, 4097 }, .float16);
        const sc_d11 = try qsa_arena.allocTensor(&.{ 1, 1, 8193 }, .float16);
        @memset(q_t.hostSlice(u16).?, 0);
        @memset(k_t.hostSlice(u16).?, 0);
        @memset(v_t.hostSlice(u16).?, 0);
        for (blks.hostSlice(i32).?, 0..) |*b, bi| b.* = @intCast(bi);
        @memset(sc_d8_s.hostSlice(u16).?, 0);
        @memset(sc_d8_l.hostSlice(u16).?, 0);
        @memset(sc_d11.hostSlice(u16).?, 0);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        for (0..turbonax_qsa.graphs.RATIO_SERVED) |rem| {
            const total_kv: u32 = 2052 + @as(u32, @intCast(rem));
            const dec_plan = try turbonax_qsa.QsaDecodeSplitPlan.init(total_kv, 512, turbonax_qsa.graphs.RATIO_SERVED);
            const pacc_v = try qs.Tensor.initContiguous(pacc65.mtlBuf(), pacc65.byteOffset(), pacc65.hostPtr(), &.{ 16, @intCast(dec_plan.n_splits), 256 }, .float32);
            const pml_v = try qs.Tensor.initContiguous(pml65.mtlBuf(), pml65.byteOffset(), pml65.hostPtr(), &.{ 16, @intCast(dec_plan.n_splits), 2 }, .float32);
            _ = try turbonax_qsa.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .k = k_t,
                .v = v_t,
                .blocks = blks,
                .pacc = pacc_v,
                .pml = pml_v,
                .scale = 1.0 / 16.0,
                .plan = dec_plan,
            });
            enc.memoryBarrierBuffers();
            _ = try turbonax_qsa.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc_v,
                .pml = pml_v,
                .out = out_t,
                .plan = dec_plan,
            });
            enc.memoryBarrierBuffers();
        }
        _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{ .scores = sc_d8_s, .ids = blks, .q_offset = 2052, .ratio = 4, .policy = .f16_t128_k512_d8 });
        _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{ .scores = sc_d8_l, .ids = blks, .q_offset = 16388, .ratio = 4, .policy = .f16_t512_k512_d8 });
        _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{ .scores = sc_d11, .ids = blks, .q_offset = 32772, .ratio = 4, .policy = .f16_t512_k512_d11 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    if (@hasDecl(qs.Device, "runtimeCompileCount")) {
        const rt_after = ctx.dev.runtimeCompileCount();
        if (rt_after != rt_before) {
            var buf: [128]u8 = undefined;
            var idx: u64 = rt_before;
            while (idx < rt_after) : (idx += 1) {
                std.debug.print(
                    "FAIL: served kernel missed AOT metallib and triggered runtime JIT #{d}: fn={s}\n",
                    .{ idx + 1, ctx.dev.runtimeCompileName(idx, &buf) },
                );
            }
            return error.UnexpectedRuntimeJitCompile;
        }
    }
    try std.testing.expectEqual(misses_before, catalog.precompiled_catalog.missCount());
    std.debug.print(
        "[qwen4 Stage 2 AOT served metallib] PASS units={d} archives={d} warmed_h8={d} warmed_oq4e={d} misses={d}\n",
        .{ aot.unit_count, aot.archives.len, w_h8, w_o4, catalog.precompiled_catalog.missCount() - misses_before },
    );
}

test "qwen4 Stage 2: Hint4lUnpackG16U64Core 0-ULP GPU parity vs exact HINT4_LUT_G16" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const LUT: [256]i8 = .{
        -36,  -27, -21, -16, -12, -9,  -5,  -2,  2,   5,   9,   12,  16,  21,  27,  36,
        -42,  -32, -25, -19, -14, -10, -6,  -2,  2,   6,   10,  14,  19,  25,  32,  42,
        -48,  -36, -28, -22, -16, -11, -7,  -2,  2,   7,   11,  16,  22,  28,  36,  48,
        -54,  -41, -32, -25, -19, -13, -8,  -3,  3,   8,   13,  19,  25,  32,  41,  54,
        -60,  -45, -35, -28, -21, -14, -9,  -3,  3,   9,   14,  21,  28,  35,  45,  60,
        -66,  -50, -39, -30, -23, -16, -9,  -3,  3,   9,   16,  23,  30,  39,  50,  66,
        -72,  -55, -43, -33, -25, -17, -10, -3,  3,   10,  17,  25,  33,  43,  55,  72,
        -78,  -59, -46, -36, -27, -19, -11, -4,  4,   11,  19,  27,  36,  46,  59,  78,
        -83,  -64, -50, -39, -29, -20, -12, -4,  4,   12,  20,  29,  39,  50,  64,  83,
        -90,  -68, -54, -42, -31, -22, -13, -4,  4,   13,  22,  31,  42,  54,  68,  90,
        -100, -71, -57, -44, -33, -23, -14, -5,  5,   14,  23,  33,  44,  57,  71,  100,
        -94,  -78, -61, -47, -35, -25, -15, -5,  5,   15,  25,  35,  47,  61,  78,  94,
        -110, -76, -64, -50, -37, -26, -15, -5,  5,   15,  26,  37,  50,  64,  76,  110,
        -104, -84, -68, -53, -40, -28, -16, -5,  5,   16,  28,  40,  53,  68,  84,  104,
        -117, -88, -73, -56, -42, -29, -17, -6,  6,   17,  29,  42,  56,  73,  88,  117,
        -127, -91, -75, -58, -44, -31, -18, -6,  6,   18,  31,  44,  58,  75,  91,  127,
    };

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    for ([_]struct { rows: u32, k: u32 }{
        .{ .rows = 37, .k = 512 },   // tail-only (< 8192 chunks16)
        .{ .rows = 19, .k = 2048 },  // tail-only (< 8192 chunks16)
        .{ .rows = 128, .k = 2048 }, // fast_full exact (2 TGs = 16384 chunks16)
        .{ .rows = 263, .k = 512 },  // fast_full + partial tail (8416 chunks16)
    }) |tc| {
        try arena.reset();
        const w_pack = try arena.allocTensor(&.{ @intCast(tc.rows), @intCast(tc.k / 2) }, .uint8);
        const m_scales = try arena.allocTensor(&.{ @intCast(tc.rows), @intCast(tc.k / 256) }, .uint64);
        const q_out = try arena.allocTensor(&.{ @intCast(tc.rows), @intCast(tc.k) }, .int8);

        var rng = std.Random.DefaultPrng.init(0x41A7_4100 + tc.k);
        const r = rng.random();
        const wp = w_pack.hostSlice(u8).?;
        const ms = m_scales.hostSlice(u64).?;
        for (wp, 0..) |*b, i| b.* = if (i < 256) @intCast(i) else r.int(u8);
        for (ms, 0..) |*m, i| m.* = if (i == 0) 0xFEDCBA9876543210 else r.int(u64);
        @memset(q_out.hostSlice(i8).?, 0);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeHint4lUnpackG16U64(ctx.dev, &ctx.pipelines, &enc, .{
            .w_pack = w_pack,
            .m_scales = m_scales,
            .q_out = q_out,
            .total_rows = tc.rows,
            .k_dim = tc.k,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const got = q_out.hostSlice(i8).?;
        const ng: usize = tc.k / 256;
        for (0..tc.rows) |row| {
            for (0..ng) |blk| {
                const mword = ms[row * ng + blk];
                for (0..16) |g| {
                    const sc4: usize = @intCast((mword >> @intCast(g * 4)) & 0xF);
                    const base_k = blk * 256 + g * 16;
                    for (0..8) |bi| {
                        const packed_byte = wp[row * (tc.k / 2) + base_k / 2 + bi];
                        const lo = LUT[sc4 * 16 + (packed_byte & 0xF)];
                        const hi = LUT[sc4 * 16 + (packed_byte >> 4)];
                        try std.testing.expectEqual(lo, got[row * tc.k + base_k + bi * 2]);
                        try std.testing.expectEqual(hi, got[row * tc.k + base_k + bi * 2 + 1]);
                    }
                }
            }
        }
    }
    std.debug.print("[qwen4 Stage 2 Hint4lUnpackG16U64Core 0-ULP parity] PASS K=512,2048\n", .{});
}

test "qwen4 Stage 3 + #54 Decode MoE live GPU: StepScope.flushAsync + HINT4L-G16 inline-shared (M=1,2)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // 1. StepScope.flushAsync 3-CB 0-ULP parity + abort drain
    {
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();
        const n: i32 = 4096;
        const x = try arena.allocTensor(&.{n}, .bfloat16);
        const y = try arena.allocTensor(&.{n}, .bfloat16);
        const z1 = try arena.allocTensor(&.{n}, .bfloat16);
        const z2 = try arena.allocTensor(&.{n}, .bfloat16);
        const ref_out = try arena.allocTensor(&.{n}, .bfloat16);
        const pipe_out = try arena.allocTensor(&.{n}, .bfloat16);
        var rng0 = std.Random.DefaultPrng.init(0x57A6_E303);
        const r0 = rng0.random();
        for (0..@as(usize, @intCast(n))) |i| {
            x.hostSlice(u16).?[i] = qs.f32ToBf16((r0.float(f32) - 0.5) * 4.0);
            y.hostSlice(u16).?[i] = qs.f32ToBf16((r0.float(f32) - 0.5) * 4.0);
        }
        {
            var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
            errdefer s.abort();
            try qs_ops.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &s.enc, x, y, z1, .add);
            s.enc.memoryBarrierBuffers();
            try qs_ops.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &s.enc, z1, x, z2, .mul);
            s.enc.memoryBarrierBuffers();
            try qs_ops.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &s.enc, z2, y, ref_out, .add);
            _ = try s.commitAndWait();
            try std.testing.expectEqual(@as(u32, 1), s.total_cbs);
        }
        {
            var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
            errdefer s.abort();
            try qs_ops.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &s.enc, x, y, z1, .add);
            try s.flushAsync(&ctx);
            try qs_ops.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &s.enc, z1, x, z2, .mul);
            try s.flushAsync(&ctx);
            try qs_ops.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &s.enc, z2, y, pipe_out, .add);
            _ = try s.commitAndWait();
            try std.testing.expectEqual(@as(u32, 3), s.total_cbs);
        }
        for (ref_out.hostSlice(u16).?, pipe_out.hostSlice(u16).?) |a, b| try std.testing.expectEqual(a, b);
        {
            var sc_arena = try ctx.createArena(1024 * 1024);
            defer sc_arena.deinit();
            const tmp = try sc_arena.allocTensor(&.{n}, .bfloat16);
            var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, &sc_arena);
            try qs_ops.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &s.enc, x, y, tmp, .add);
            try s.flushAsync(&ctx);
            s.abort();
            try std.testing.expectEqual(@as(usize, 0), s.pending_count);
        }
    }

    // 2. Decode MoE #54 (L79/L95 S1 + SwiGLU-Rot + L80/L96 S2 inline-shared) M=1,2 parity
    const e_cnt: i32 = 16;
    const h: i32 = 2048;
    const inter: i32 = 512;
    const n_gu: i32 = 1024;
    const topk: i32 = 8;
    const nb_k: i32 = 8;
    const nb_i: i32 = 2;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const gu_w = try arena.allocTensor(&.{ e_cnt, n_gu, h / 2 }, .uint8);
    const gu_m = try arena.allocTensor(&.{ e_cnt, n_gu, nb_k }, .uint64);
    const gu_s_enb = try arena.allocTensor(&.{ e_cnt, n_gu, nb_k }, .float32);
    const gu_s_ebn = try arena.allocTensor(&.{ e_cnt, nb_k, n_gu }, .float32);
    const dn_w = try arena.allocTensor(&.{ e_cnt, h, inter / 2 }, .uint8);
    const dn_m = try arena.allocTensor(&.{ e_cnt, h, nb_i }, .uint64);
    const dn_s_enb = try arena.allocTensor(&.{ e_cnt, h, nb_i }, .float32);
    const dn_s_ebn = try arena.allocTensor(&.{ e_cnt, nb_i, h }, .float32);
    const sg_w = try arena.allocTensor(&.{ inter, h }, .int8);
    const sg_s = try arena.allocTensor(&.{ nb_k, inter }, .float32);
    const su_w = try arena.allocTensor(&.{ inter, h }, .int8);
    const su_s = try arena.allocTensor(&.{ nb_k, inter }, .float32);
    const sgu_w = try arena.allocTensor(&.{ n_gu, h }, .int8);
    const sgu_s = try arena.allocTensor(&.{ nb_k, n_gu }, .float32);
    const sdn_w = try arena.allocTensor(&.{ h, inter }, .int8);
    const sdn_s = try arena.allocTensor(&.{ nb_i, h }, .float32);

    var rng = std.Random.DefaultPrng.init(0x54D3_C0DE);
    const r = rng.random();
    for (gu_w.hostSlice(u8).?) |*v| v.* = r.int(u8);
    for (gu_m.hostSlice(u64).?) |*v| v.* = r.int(u64) & 0x7777_7777_7777_7777;
    for (dn_w.hostSlice(u8).?) |*v| v.* = r.int(u8);
    for (dn_m.hostSlice(u64).?) |*v| v.* = r.int(u64) & 0x7777_7777_7777_7777;
    for (0..@as(usize, @intCast(e_cnt))) |ei| {
        for (0..@as(usize, @intCast(n_gu))) |ni| {
            for (0..@as(usize, @intCast(nb_k))) |bi| {
                const sv: f32 = 0.005 + r.float(f32) * 0.015;
                gu_s_enb.hostSlice(f32).?[(ei * @as(usize, @intCast(n_gu)) + ni) * @as(usize, @intCast(nb_k)) + bi] = sv;
                gu_s_ebn.hostSlice(f32).?[(ei * @as(usize, @intCast(nb_k)) + bi) * @as(usize, @intCast(n_gu)) + ni] = sv;
            }
        }
        for (0..@as(usize, @intCast(h))) |ni| {
            for (0..@as(usize, @intCast(nb_i))) |bi| {
                const sv: f32 = 0.005 + r.float(f32) * 0.015;
                dn_s_enb.hostSlice(f32).?[(ei * @as(usize, @intCast(h)) + ni) * @as(usize, @intCast(nb_i)) + bi] = sv;
                dn_s_ebn.hostSlice(f32).?[(ei * @as(usize, @intCast(nb_i)) + bi) * @as(usize, @intCast(h)) + ni] = sv;
            }
        }
    }
    for (sg_w.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -64, 64));
    for (su_w.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -64, 64));
    for (sg_s.hostSlice(f32).?) |*v| v.* = 0.005 + r.float(f32) * 0.01;
    for (su_s.hostSlice(f32).?) |*v| v.* = 0.005 + r.float(f32) * 0.01;
    @memcpy(sgu_w.hostSlice(i8).?[0 .. @as(usize, @intCast(inter * h))], sg_w.hostSlice(i8).?);
    @memcpy(sgu_w.hostSlice(i8).?[@as(usize, @intCast(inter * h))..], su_w.hostSlice(i8).?);
    for (0..@as(usize, @intCast(nb_k))) |bi| {
        @memcpy(sgu_s.hostSlice(f32).?[bi * 1024 .. bi * 1024 + 512], sg_s.hostSlice(f32).?[bi * 512 .. (bi + 1) * 512]);
        @memcpy(sgu_s.hostSlice(f32).?[bi * 1024 + 512 .. (bi + 1) * 1024], su_s.hostSlice(f32).?[bi * 512 .. (bi + 1) * 512]);
    }
    for (sdn_w.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -64, 64));
    for (sdn_s.hostSlice(f32).?) |*v| v.* = 0.005 + r.float(f32) * 0.01;

    for ([_]i32{ 1, 2 }) |m| {
        const ta: i32 = m * topk;
        const x_in = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const x_rot = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const x_q = try arena.allocTensor(&.{ m, h }, .int8);
        const x_s = try arena.allocTensor(&.{ nb_k, m }, .float32);
        const inds = try arena.allocTensor(&.{ta}, .uint32);
        const scores = try arena.allocTensor(&.{ta}, .bfloat16);
        const gate = try arena.allocTensor(&.{m}, .bfloat16);
        for (x_in.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 1.5);
        for (0..@as(usize, @intCast(m))) |ti| {
            var sw_sum: f32 = 0.0;
            var sw_raw: [8]f32 = undefined;
            for (0..8) |ki| {
                inds.hostSlice(u32).?[ti * 8 + ki] = @intCast((ti * 5 + ki * 2) % @as(usize, @intCast(e_cnt)));
                sw_raw[ki] = 0.05 + r.float(f32) * 0.25;
                sw_sum += sw_raw[ki];
            }
            for (0..8) |ki| scores.hostSlice(u16).?[ti * 8 + ki] = qs.f32ToBf16(sw_raw[ki] / sw_sum);
            gate.hostSlice(u16).?[ti] = qs.f32ToBf16((r.float(f32) - 0.5) * 2.0);
        }

        const u_sw = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.moe_unified.verifySwScratchElems(.hint4l, @intCast(m), @intCast(inter), @intCast(inter)))}, .float32);
        const u_act = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.moe_unified.verifyActScratchElems(.hint4l, @intCast(m), @intCast(inter), @intCast(inter)))}, .bfloat16);
        const out_fast = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const moe_offs = try arena.allocTensor(&.{e_cnt + 1}, .uint32);
        const moe_toks = try arena.allocTensor(&.{ta}, .uint32);
        const moe_id_toks = try arena.allocTensor(&.{ta}, .uint32);
        for (0..@as(usize, @intCast(ta))) |i| moe_id_toks.hostSlice(u32).?[i] = @intCast(i);
        const moe_rws = try arena.allocTensor(&.{ta}, .float32);
        const moe_y1 = try arena.allocTensor(&.{ ta, n_gu }, .bfloat16);
        const moe_g = try arena.allocTensor(&.{ ta, inter }, .bfloat16);
        const moe_u = try arena.allocTensor(&.{ ta, inter }, .bfloat16);
        const moe_mid = try arena.allocTensor(&.{ ta, inter }, .bfloat16);
        const moe_mid_q = try arena.allocTensor(&.{ ta, inter }, .int8);
        const moe_mid_s = try arena.allocTensor(&.{ nb_i, ta }, .float32);
        const moe_y2_acc = try arena.allocTensor(&.{ m, h }, .int32);
        const moe_y2_hi = try arena.allocTensor(&.{ m, h }, .int32);
        const moe_y2_ovf = try arena.allocTensor(&.{1}, .uint32);
        const moe_y2_rovf = try arena.allocTensor(&.{1}, .uint32);
        const sh_g = try arena.allocTensor(&.{ m, inter }, .bfloat16);
        const sh_u = try arena.allocTensor(&.{ m, inter }, .bfloat16);
        const sh_act = try arena.allocTensor(&.{ m, inter }, .bfloat16);
        const sh_rot = try arena.allocTensor(&.{ m, inter }, .bfloat16);
        const sh_down = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const out_ref = try arena.allocTensor(&.{ m, h }, .bfloat16);

        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        const enc = &s.enc;
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, enc, .{ .x = x_in, .x_rot = x_rot });
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, enc, .{ .x = x_in, .q = x_q, .s = x_s, .variant = .auto, .floor_s = 1e-20 });
        enc.memoryBarrierBuffers();

        if (m == 1) {
            _ = try turbonax_nax_int8.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, enc, .{
                .pack = .hint4l,
                .k_dim = @intCast(h),
                .inter = @intCast(inter),
                .ns = @intCast(inter),
                .e_dim = @intCast(e_cnt),
                .x_in = x_rot,
                .inds = inds,
                .w_q = gu_w,
                .w_ms = gu_m,
                .w_s = gu_s_enb,
                .w_sgu = sgu_w,
                .ws_sgu = sgu_s,
                .sw_scratch_f32 = u_sw,
                .act_out = u_act,
            });
            enc.memoryBarrierBuffers();
            _ = try turbonax_nax_int8.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, enc, .{
                .pack = .hint4l,
                .h_dim = @intCast(h),
                .inter = @intCast(inter),
                .ns = @intCast(inter),
                .e_dim = @intCast(e_cnt),
                .act_in = u_act,
                .inds = inds,
                .scores = scores,
                .gate = gate,
                .w_q = dn_w,
                .w_ms = dn_m,
                .w_s = dn_s_enb,
                .w_sdn = sdn_w,
                .ws_sdn = sdn_s,
                .out = out_fast,
            });
        } else {
            _ = try turbonax_nax_int8.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, enc, .{
                .pack = .hint4l,
                .m_rows = @intCast(m),
                .k_dim = @intCast(h),
                .h_dim = @intCast(h),
                .inter = @intCast(inter),
                .ns = @intCast(inter),
                .e_dim = @intCast(e_cnt),
                .x_in = x_rot,
                .inds = inds,
                .scores = scores,
                .gate = gate,
                .w_gu_q = gu_w,
                .w_gu_ms = gu_m,
                .w_gu_s = gu_s_enb,
                .w_sgu = sgu_w,
                .ws_sgu = sgu_s,
                .w_dn_q = dn_w,
                .w_dn_ms = dn_m,
                .w_dn_s = dn_s_enb,
                .w_sdn = sdn_w,
                .ws_sdn = sdn_s,
                .sw_scratch_f32 = u_sw,
                .act_scratch = u_act,
                .out = out_fast,
            });
        }

        try qs_ops.ops.fillU32(ctx.dev, &ctx.pipelines, enc, try qs.Tensor.initContiguous(moe_y2_acc.mtlBuf(), moe_y2_acc.byteOffset(), moe_y2_acc.hostPtr(), &.{m * h}, .uint32), 0);
        try qs_ops.ops.fillU32(ctx.dev, &ctx.pipelines, enc, try qs.Tensor.initContiguous(moe_y2_hi.mtlBuf(), moe_y2_hi.byteOffset(), moe_y2_hi.hostPtr(), &.{m * h}, .uint32), 0);
        try qs_ops.ops.fillU32(ctx.dev, &ctx.pipelines, enc, moe_y2_ovf, 0);
        try qs_ops.ops.fillU32(ctx.dev, &ctx.pipelines, enc, moe_y2_rovf, 0);
        _ = try qwen4_model.dispatch.encodeMoeRouteSort(ctx.dev, &ctx.pipelines, enc, .{
            .r_inds = inds, .r_scores = scores, .expert_offsets = moe_offs, .token_indices = moe_toks, .sorted_weights = moe_rws,
            .m_tokens = @intCast(m), .topk = @intCast(topk), .num_experts = @intCast(e_cnt),
        });
        _ = try turbonax_nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, enc, .{ .x_in = x_rot, .w_q = sg_w, .w_s = sg_s, .y_out = sh_g });
        _ = try turbonax_nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, enc, .{ .x_in = x_rot, .w_q = su_w, .w_s = su_s, .y_out = sh_u });
        enc.memoryBarrierBuffers();
        const w1_spec: turbonax_nax_int8.generic_dispatch.WeightSpec = .{ .hint4l_g16 = .{
            .w_packed = try qs.Tensor.initContiguous(gu_w.mtlBuf(), gu_w.byteOffset(), gu_w.hostPtr(), &.{ e_cnt * n_gu, h / 2 }, .uint8),
            .mscales = try qs.Tensor.initContiguous(gu_m.mtlBuf(), gu_m.byteOffset(), gu_m.hostPtr(), &.{ e_cnt * n_gu, nb_k }, .uint64),
            .w_s = try qs.Tensor.initContiguous(gu_s_ebn.mtlBuf(), gu_s_ebn.byteOffset(), gu_s_ebn.hostPtr(), &.{ e_cnt * nb_k, n_gu }, .float32),
        } };
        const w2_spec: turbonax_nax_int8.generic_dispatch.WeightSpec = .{ .hint4l_g16 = .{
            .w_packed = try qs.Tensor.initContiguous(dn_w.mtlBuf(), dn_w.byteOffset(), dn_w.hostPtr(), &.{ e_cnt * h, inter / 2 }, .uint8),
            .mscales = try qs.Tensor.initContiguous(dn_m.mtlBuf(), dn_m.byteOffset(), dn_m.hostPtr(), &.{ e_cnt * h, nb_i }, .uint64),
            .w_s = try qs.Tensor.initContiguous(dn_s_ebn.mtlBuf(), dn_s_ebn.byteOffset(), dn_s_ebn.hostPtr(), &.{ e_cnt * nb_i, h }, .float32),
        } };
        _ = try turbonax_nax_int8.generic_dispatch.encodeMoe(ctx.dev, &ctx.pipelines, enc, .{ .expert_offsets = moe_offs, .token_indices = moe_toks }, .{ .x_q = x_q, .x_scales = x_s }, w1_spec, .grouped_bf16, moe_y1, 1);
        try qs_ops.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, enc, sh_g, sh_u, sh_act, .silu_mul);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.stridedSliceCopyBf16(ctx.dev, &ctx.pipelines, enc, moe_y1, moe_g, @intCast(ta), 2, 0, 1, @intCast(inter));
        try qs_ops.ops.stridedSliceCopyBf16(ctx.dev, &ctx.pipelines, enc, moe_y1, moe_u, @intCast(ta), 2, 1, 1, @intCast(inter));
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, enc, .{ .x = sh_act, .x_rot = sh_rot });
        enc.memoryBarrierBuffers();
        try qs_ops.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, enc, moe_g, moe_u, moe_mid, .silu_mul);
        _ = try turbonax_nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, enc, .{ .x_in = sh_rot, .w_q = sdn_w, .w_s = sdn_s, .y_out = sh_down });
        enc.memoryBarrierBuffers();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, enc, .{ .x = moe_mid, .q = moe_mid_q, .s = moe_mid_s, .variant = .auto, .floor_s = 1e-20 });
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.generic_dispatch.encodeMoe(ctx.dev, &ctx.pipelines, enc, .{ .expert_offsets = moe_offs, .token_indices = moe_id_toks }, .{ .x_q = moe_mid_q, .x_scales = moe_mid_s }, w2_spec, .{ .det_i32_scatter = .{
            .scatter_indices = moe_toks, .route_weights = moe_rws, .y_hi = moe_y2_hi, .y_ovf = moe_y2_ovf, .y_row_ovf = moe_y2_rovf,
        } }, moe_y2_acc, 1);
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.moe_det_i32.encodeDetI32FinalizeShared(ctx.dev, &ctx.pipelines, enc, .{
            .y_acc = moe_y2_acc, .y_hi = moe_y2_hi, .y_ovf = moe_y2_ovf, .y_row_ovf = moe_y2_rovf, .shared = sh_down, .gate = gate, .y_out = out_ref,
        });
        _ = try s.commitAndWait();

        var dot: f64 = 0.0;
        var na: f64 = 0.0;
        var nb: f64 = 0.0;
        for (out_fast.hostSlice(u16).?, out_ref.hostSlice(u16).?) |ab, bb| {
            const a = qs.bf16ToF32(ab);
            const b = qs.bf16ToF32(bb);
            try std.testing.expect(std.math.isFinite(a));
            dot += @as(f64, a) * @as(f64, b);
            na += @as(f64, a) * @as(f64, a);
            nb += @as(f64, b) * @as(f64, b);
        }
        const cos = dot / @max(@sqrt(na * nb), 1e-12);
        std.debug.print("[qwen4 AOT+Stage3+#54 Decode MoE M={d}] PASS cos={d:.6}\n", .{ m, cos });
        try std.testing.expect(cos >= 0.998);
    }
}

test "qwen4 live GPU: unified GdnStepSplit4Decode2Disp (TL=1 & TL=8, joined QKVZ, BF16 ping-pong state) parity vs 4-pass reference" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var rng = std.Random.DefaultPrng.init(0xD3C0_DE55);
    const r = rng.random();

    inline for ([_]i32{ 1, 8 }) |tl| {
        const qkvz = try arena.allocTensor(&.{ tl, 12288 }, .bfloat16);
        const qkv_ref = try arena.allocTensor(&.{ tl, 8192 }, .bfloat16);
        const z_ref = try arena.allocTensor(&.{ tl, 4096 }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ tl, 32 }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ tl, 32 }, .bfloat16);
        const conv_in = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        const conv_out_fast = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        const conv_io_ref = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        const st_in_bf16 = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const st_out_bf16 = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const st_io_f32 = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .float32);
        const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        const a_log_f32 = try arena.allocTensor(&.{32}, .float32);
        const a_log_bf16 = try arena.allocTensor(&.{32}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
        const x_rot_fast = try arena.allocTensor(&.{ tl, 4096 }, .bfloat16);
        const x_rot_ref = try arena.allocTensor(&.{ tl, 4096 }, .bfloat16);
        const gdn_q = try arena.allocTensor(&.{ 1, tl, 16, 128 }, .bfloat16);
        const gdn_k = try arena.allocTensor(&.{ 1, tl, 16, 128 }, .bfloat16);
        const gdn_v = try arena.allocTensor(&.{ 1, tl, 32, 128 }, .bfloat16);
        const gdn_g = try arena.allocTensor(&.{ 1, tl, 32 }, .float32);
        const gdn_beta = try arena.allocTensor(&.{ 1, tl, 32 }, .float32);
        const gdn_y = try arena.allocTensor(&.{ 1, tl, 32, 128 }, .bfloat16);

        const qkvz_s = qkvz.hostSlice(u16).?;
        const qkv_s = qkv_ref.hostSlice(u16).?;
        const z_s = z_ref.hostSlice(u16).?;
        for (0..@intCast(tl)) |row| {
            for (0..8192) |c| {
                const bv = qs.f32ToBf16((r.float(f32) - 0.5) * 0.8);
                qkvz_s[row * 12288 + c] = bv;
                qkv_s[row * 8192 + c] = bv;
            }
            for (0..4096) |c| {
                const bv = qs.f32ToBf16((r.float(f32) - 0.5) * 0.8);
                qkvz_s[row * 12288 + 8192 + c] = bv;
                z_s[row * 4096 + c] = bv;
            }
        }
        for (a_in.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.8);
        for (b_in.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.8);
        for (conv_in.hostSlice(u16).?, conv_io_ref.hostSlice(u16).?) |*a_v, *b_v| {
            const bv = qs.f32ToBf16((r.float(f32) - 0.5) * 0.6);
            a_v.* = bv;
            b_v.* = bv;
        }
        for (st_in_bf16.hostSlice(u16).?, st_io_f32.hostSlice(f32).?) |*a_v, *b_v| {
            const bv = qs.f32ToBf16((r.float(f32) - 0.5) * 0.3);
            a_v.* = bv;
            b_v.* = qs.bf16ToF32(bv);
        }
        for (conv_w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.4);
        for (a_log_f32.hostSlice(f32).?, a_log_bf16.hostSlice(u16).?) |*af, *ab| {
            const bv = qs.f32ToBf16(-1.0 - r.float(f32) * 2.0);
            ab.* = bv;
            af.* = qs.bf16ToF32(bv);
        }
        for (dt_bias.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.5);
        for (norm_w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.8 + r.float(f32) * 0.4);
        q_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / 128.0);
        k_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / @sqrt(128.0));

        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        const enc = &s.enc;

        const gdn_y_fast = try arena.allocTensor(&.{ 1, tl, 32, 128 }, .bfloat16);
        _ = try turbonax_gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, enc, .{
            .step = .{
                .qkv = qkvz,
                .a_in = a_in,
                .b_in = b_in,
                .conv_state = conv_in,
                .state_in = st_in_bf16,
                .conv_w = conv_w,
                .a_log = a_log_bf16,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .y_out = gdn_y_fast,
                .conv_out = conv_out_fast,
                .state_out = st_out_bf16,
                .a_off = 0,
                .b_off = 0,
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .out = x_rot_fast,
            .epilogue = .fwht256_rot,
            .z_off = 8192,
            .eps = 1e-6,
        });

        _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(ctx.dev, &ctx.pipelines, enc, .{
            .qkv_in = qkv_ref,
            .conv_w = conv_w,
            .conv_state_io = conv_io_ref,
            .q_out = gdn_q,
            .k_out = gdn_k,
            .v_out = gdn_v,
            .m_rows = @intCast(tl),
            .hk = 16,
            .hv = 32,
            .dk = 128,
            .conv_k = 4,
            .eps = 1e-6,
        });
        _ = try qwen4_model.dispatch.encodeGdnDecayBeta(ctx.dev, &ctx.pipelines, enc, .{
            .a_in = a_in,
            .b_in = b_in,
            .a_log = a_log_f32,
            .dt_bias = dt_bias,
            .g_out = gdn_g,
            .beta_out = gdn_beta,
            .m_rows = @intCast(tl),
            .hv = 32,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, enc, .{
            .q_in = gdn_q,
            .k_in = gdn_k,
            .v_in = gdn_v,
            .g_in = gdn_g,
            .beta_in = gdn_beta,
            .state_io = st_io_f32,
            .y_out = gdn_y,
        });
        enc.memoryBarrierBuffers();
        const gdn_y_3d = try qs.Tensor.initContiguous(gdn_y.mtlBuf(), gdn_y.byteOffset(), gdn_y.hostPtr(), &.{ tl, 32, 128 }, .bfloat16);
        _ = try turbonax_gdn.encodeNormGateUnifiedRot(ctx.dev, &ctx.pipelines, enc, .{
            .y_in = gdn_y_3d,
            .z_buf = z_ref,
            .norm_w = norm_w,
            .x_rot_out = x_rot_ref,
            .z_off = 0,
            .eps = 1e-6,
        });
        _ = try s.commitAndWait();

        var max_xr: f32 = 0.0;
        for (x_rot_fast.hostSlice(u16).?, x_rot_ref.hostSlice(u16).?) |a_v, b_v| {
            const d = @abs(qs.bf16ToF32(a_v) - qs.bf16ToF32(b_v));
            if (d > max_xr) max_xr = d;
        }
        var max_st: f32 = 0.0;
        for (st_out_bf16.hostSlice(u16).?, st_io_f32.hostSlice(f32).?) |a_v, b_v| {
            const d = @abs(qs.bf16ToF32(a_v) - b_v);
            if (d > max_st) max_st = d;
        }
        var conv_bad: usize = 0;
        for (conv_out_fast.hostSlice(u16).?, conv_io_ref.hostSlice(u16).?) |a_v, b_v| {
            if (a_v != b_v) conv_bad += 1;
        }
        std.debug.print("[qwen4 GDN StepSplit4Decode2Disp BF16 state TL={d}] PASS max_xrot={d:.5} max_st={d:.5} conv_bad={d}\n", .{ tl, max_xr, max_st, conv_bad });
        try std.testing.expect(max_xr < 5e-2);
        try std.testing.expect(max_st < 2e-2);
        try std.testing.expectEqual(@as(usize, 0), conv_bad);
    }
}

test "qwen4 GPU parity: encodeHcReadFused at M=2..64 matches M=1 row by row bit-for-bit (0-ULP)" {
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    for ([_]i32{ 2, 8, 9, 15, 16, 17, 24, 25, 32, 33, 62, 64 }) |m| try expectHcReadMatchesSingleRows(&ctx, m);
}

fn expectHcReadMatchesSingleRows(ctx: *qs.Context, m: i32) !void {
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const h_in = try arena.allocTensor(&.{ m, 4, 2048 }, .bfloat16);
    const prev_out = try arena.allocTensor(&.{ m, 2048 }, .bfloat16);
    const prev_inj = try arena.allocTensor(&.{ m, 4 }, .bfloat16);
    const h_next_tiled = try arena.allocTensor(&.{ m, 4, 2048 }, .bfloat16);
    const mix_tiled = try arena.allocTensor(&.{ m, 2048 }, .bfloat16);
    const inj_tiled = try arena.allocTensor(&.{ m, 4 }, .bfloat16);
    const h_next_ref = try arena.allocTensor(&.{ m, 4, 2048 }, .bfloat16);
    const mix_ref = try arena.allocTensor(&.{ m, 2048 }, .bfloat16);
    const inj_ref = try arena.allocTensor(&.{ m, 4 }, .bfloat16);

    const hc_norm = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const down_q = try arena.allocTensor(&.{ 256, 8192 }, .int8);
    const down_s = try arena.allocTensor(&.{ 32, 256 }, .float32);
    const up_q = try arena.allocTensor(&.{ 8192, 256 }, .int8);
    const up_s = try arena.allocTensor(&.{ 1, 8192 }, .float32);
    const up_jhs_q = try arena.allocTensor(&.{ 2048, 4, 256 }, .int8);
    const up_jhs_s = try arena.allocTensor(&.{ 2048, 4 }, .float32);
    const inject_t = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);

    var rng = std.Random.DefaultPrng.init(0xC462_0001);
    const r = rng.random();
    for (h_in.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.8);
    for (prev_out.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.6);
    for (prev_inj.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.5 + r.float(f32));
    for (hc_norm.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.8 + r.float(f32) * 0.4);
    for (down_q.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -120, 120));
    for (down_s.hostSlice(f32).?) |*v| v.* = 0.002 + r.float(f32) * 0.004;
    for (up_q.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -120, 120));
    for (up_s.hostSlice(f32).?) |*v| v.* = 0.002 + r.float(f32) * 0.004;
    for (up_jhs_q.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -120, 120));
    for (up_jhs_s.hostSlice(f32).?) |*v| v.* = 0.002 + r.float(f32) * 0.004;
    for (inject_t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.05);

    const hc_blk: qwen4.model_weights.HcTensorBlock = .{
        .hc_norm = hc_norm,
        .down = .{ .hint8 = .{ .w_q = down_q, .w_s = down_s } },
        .up = .{ .hint8 = .{ .w_q = up_q, .w_s = up_s } },
        .up_jhs_q = up_jhs_q,
        .up_jhs_s = up_jhs_s,
        .inject_t = .{ .raw = inject_t },
    };

    const dummy_t = try arena.allocTensor(&.{1}, .bfloat16);
    const round_rows = qwen4.routes.forward_dataflow.HC_DEC_ROUND_ROWS;
    const n4_sc = try arena.allocTensor(&.{ round_rows, 4, 2048 }, .bfloat16);
    const dp_sc = try arena.allocTensor(&.{ round_rows, 4, 256 }, .float32);
    const ip_sc = try arena.allocTensor(&.{ round_rows, 4, 4 }, .float32);
    const hc_sc: qwen4.routes.forward_dataflow.HcScratch = .{
        .n4_unit = dummy_t,
        .n4 = n4_sc,
        .down = dummy_t,
        .act = dummy_t,
        .ones_lr = dummy_t,
        .up = dummy_t,
        .mix = dummy_t,
        .prod = dummy_t,
        .raw_inj = dummy_t,
        .sig_inj = dummy_t,
        .two_s = dummy_t,
        .add4 = dummy_t,
        .lin_scratch_kh = .{},
        .lin_scratch_lr = .{},
        .down_part_f32 = dp_sc,
        .inj_part_f32 = ip_sc,
    };

    var s = try qwen4.routes.gpu_step.StepScope.begin(ctx, null);
    errdefer s.abort();
    const enc = &s.enc;
    try qwen4.routes.forward_dataflow.encodeHcReadFused(
        ctx.dev,
        qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
        enc,
        h_in,
        hc_blk,
        1e-6,
        mix_tiled,
        inj_tiled,
        .{ .prev_out = prev_out, .prev_inj = prev_inj, .h_next = h_next_tiled },
        hc_sc,
    );
    for (0..@as(usize, @intCast(m))) |row| {
        const h_row = try qs.Tensor.initContiguous(h_in.mtlBuf(), h_in.byteOffset() + row * 4 * 2048 * 2, null, &.{ 1, 4, 2048 }, .bfloat16);
        const po_row = try qs.Tensor.initContiguous(prev_out.mtlBuf(), prev_out.byteOffset() + row * 2048 * 2, null, &.{ 1, 2048 }, .bfloat16);
        const pi_row = try qs.Tensor.initContiguous(prev_inj.mtlBuf(), prev_inj.byteOffset() + row * 4 * 2, null, &.{ 1, 4 }, .bfloat16);
        const hn_row = try qs.Tensor.initContiguous(h_next_ref.mtlBuf(), h_next_ref.byteOffset() + row * 4 * 2048 * 2, null, &.{ 1, 4, 2048 }, .bfloat16);
        const mx_row = try qs.Tensor.initContiguous(mix_ref.mtlBuf(), mix_ref.byteOffset() + row * 2048 * 2, null, &.{ 1, 2048 }, .bfloat16);
        const ij_row = try qs.Tensor.initContiguous(inj_ref.mtlBuf(), inj_ref.byteOffset() + row * 4 * 2, null, &.{ 1, 4 }, .bfloat16);
        try qwen4.routes.forward_dataflow.encodeHcReadFused(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            enc,
            h_row,
            hc_blk,
            1e-6,
            mx_row,
            ij_row,
            .{ .prev_out = po_row, .prev_inj = pi_row, .h_next = hn_row },
            hc_sc,
        );
    }
    _ = try s.commitAndWait();

    var bad_mix: usize = 0;
    for (mix_tiled.hostSlice(u16).?, mix_ref.hostSlice(u16).?) |a, b| if (a != b) { bad_mix += 1; };
    var bad_inj: usize = 0;
    for (inj_tiled.hostSlice(u16).?, inj_ref.hostSlice(u16).?) |a, b| if (a != b) { bad_inj += 1; };
    var bad_hn: usize = 0;
    for (h_next_tiled.hostSlice(u16).?, h_next_ref.hostSlice(u16).?) |a, b| if (a != b) { bad_hn += 1; };
    std.debug.print("[qwen4 HC M={d} vs M=1] bad_mix={d} bad_inj={d} bad_hn={d}\n", .{ m, bad_mix, bad_inj, bad_hn });
    try std.testing.expectEqual(@as(usize, 0), bad_mix);
    try std.testing.expectEqual(@as(usize, 0), bad_inj);
    try std.testing.expectEqual(@as(usize, 0), bad_hn);
}

test "gpu: qwen4 GDN strided m=62 conv+qknorm+decay+beta matches gdn_core_prework 0-ULP" {
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();

    const m: usize = 62;
    const hk: usize = 16;
    const hv: usize = 32;
    const dk: usize = 128;
    const qkv_dim: usize = (2 * hk + hv) * dk; // 8192
    const qkv_stride: usize = 12288;
    const ab_stride: usize = 64;
    const eps: f32 = 1e-6;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const qkvz = try arena.allocTensor(&.{ @intCast(m), @intCast(qkv_stride) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(qkv_dim), 4 }, .bfloat16);
    const conv_st = try arena.allocTensor(&.{ 3, @intCast(qkv_dim) }, .bfloat16);
    const q_out = try arena.allocTensor(&.{ 1, @intCast(m), @intCast(hk), @intCast(dk) }, .bfloat16);
    const k_out = try arena.allocTensor(&.{ 1, @intCast(m), @intCast(hk), @intCast(dk) }, .bfloat16);
    const v_out = try arena.allocTensor(&.{ 1, @intCast(m), @intCast(hv), @intCast(dk) }, .bfloat16);
    const ab = try arena.allocTensor(&.{ @intCast(m), @intCast(ab_stride) }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(hv)}, .float32);
    const dt_bias = try arena.allocTensor(&.{@intCast(hv)}, .bfloat16);
    const g_out = try arena.allocTensor(&.{ 1, @intCast(m), @intCast(hv) }, .float32);
    const beta_out = try arena.allocTensor(&.{ 1, @intCast(m), @intCast(hv) }, .float32);

    var prng = std.Random.DefaultPrng.init(0x62C0_9D11);
    const rnd = prng.random();
    for (qkvz.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
    for (conv_w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
    @memset(conv_st.hostSlice(u16).?, 0);
    for (ab.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((rnd.float(f32) - 0.5) * 3.0);
    for (a_log.hostSlice(f32).?) |*v| v.* = (rnd.float(f32) - 0.5) * 1.5;
    for (dt_bias.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((rnd.float(f32) - 0.5) * 1.0);

    var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
    errdefer s.abort();
    const enc = &s.enc;
    const q4m = @import("qwen4_model");
    _ = try q4m.dispatch.encodeGdnConvQkNorm(ctx.dev, &ctx.pipelines, enc, .{
        .qkv_in = qkvz,
        .conv_w = conv_w,
        .conv_state_io = conv_st,
        .q_out = q_out,
        .k_out = k_out,
        .v_out = v_out,
        .m_rows = @intCast(m),
        .hk = @intCast(hk),
        .hv = @intCast(hv),
        .dk = @intCast(dk),
        .conv_k = 4,
        .eps = eps,
        .qkv_stride = @intCast(qkv_stride),
    });
    _ = try q4m.dispatch.encodeGdnDecayBeta(ctx.dev, &ctx.pipelines, enc, .{
        .a_in = ab,
        .b_in = ab,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .g_out = g_out,
        .beta_out = beta_out,
        .m_rows = @intCast(m),
        .hv = @intCast(hv),
        .a_stride = @intCast(ab_stride),
        .b_stride = @intCast(ab_stride),
        .b_off = @intCast(hv),
    });
    _ = try s.commitAndWait();

    // CPU reference matching `gdn_core_prework.metal` exactly.
    const qkvz_sl = qkvz.hostSlice(u16).?;
    const cw_sl = conv_w.hostSlice(u16).?;
    const q_sl = q_out.hostSlice(u16).?;
    const k_sl = k_out.hostSlice(u16).?;
    const v_sl = v_out.hostSlice(u16).?;
    const q_sc = qs.bf16ToF32(qs.f32ToBf16(1.0 / @as(f32, @floatFromInt(dk))));
    const k_sc = qs.bf16ToF32(qs.f32ToBf16(1.0 / @sqrt(@as(f32, @floatFromInt(dk)))));

    var bad_q: usize = 0;
    var bad_k: usize = 0;
    var bad_v: usize = 0;
    const total_heads = 2 * hk + hv;
    for (0..total_heads) |hg| {
        const kind: usize = if (hg < hk) 0 else if (hg < 2 * hk) 1 else 2;
        const hl: usize = if (kind == 0) hg else if (kind == 1) hg - hk else hg - 2 * hk;
        const n_ho: usize = if (kind < 2) hk else hv;
        const sc_f: f32 = if (kind == 0) q_sc else k_sc;
        var st_h: [dk][3]f32 = @splat(.{ 0, 0, 0 });
        for (0..m) |row| {
            var act: [dk]f32 = undefined;
            var sumsq: f32 = 0.0;
            for (0..dk) |d| {
                const ch = hg * dk + d;
                const x_cur = qs.bf16ToF32(qkvz_sl[row * qkv_stride + ch]);
                var acc: f32 = 0.0;
                acc = @mulAdd(f32, st_h[d][0], qs.bf16ToF32(cw_sl[ch * 4 + 0]), acc);
                acc = @mulAdd(f32, st_h[d][1], qs.bf16ToF32(cw_sl[ch * 4 + 1]), acc);
                acc = @mulAdd(f32, st_h[d][2], qs.bf16ToF32(cw_sl[ch * 4 + 2]), acc);
                acc = @mulAdd(f32, x_cur, qs.bf16ToF32(cw_sl[ch * 4 + 3]), acc);
                st_h[d][0] = st_h[d][1];
                st_h[d][1] = st_h[d][2];
                st_h[d][2] = x_cur;
                const conv_f = qs.bf16ToF32(qs.f32ToBf16(acc));
                const c_ex = qs.bf16ToF32(qs.f32ToBf16(@exp(@abs(conv_f))));
                const c_den = qs.bf16ToF32(qs.f32ToBf16(1.0 + c_ex));
                const c_y = qs.f32ToBf16(1.0 / c_den);
                const sig_f = qs.bf16ToF32(if (conv_f < 0.0) c_y else qs.f32ToBf16(1.0 - qs.bf16ToF32(c_y)));
                act[d] = qs.bf16ToF32(qs.f32ToBf16(conv_f * sig_f));
                sumsq = @mulAdd(f32, act[d], act[d], sumsq);
            }
            const inv: f32 = if (kind < 2) 1.0 / @sqrt(sumsq / @as(f32, @floatFromInt(dk)) + eps) else 1.0;
            for (0..dk) |d| {
                const off = (row * n_ho + hl) * dk + d;
                if (kind < 2) {
                    const rms_f = qs.bf16ToF32(qs.f32ToBf16(act[d] * inv));
                    const ref_f = qs.bf16ToF32(qs.f32ToBf16(sc_f * rms_f));
                    const got_f = qs.bf16ToF32(if (kind == 0) q_sl[off] else k_sl[off]);
                    const tol = @max(@as(f32, 1e-4), 0.016 * @abs(ref_f));
                    if (@abs(got_f - ref_f) > tol) {
                        if (kind == 0) bad_q += 1 else bad_k += 1;
                    }
                } else {
                    const ref_f = act[d];
                    const got_f = qs.bf16ToF32(v_sl[off]);
                    const tol = @max(@as(f32, 1e-4), 0.016 * @abs(ref_f));
                    if (@abs(got_f - ref_f) > tol) bad_v += 1;
                }
            }
        }
    }

    // Check trailing 3 rows of conv_state_io exact match
    var bad_st: usize = 0;
    const cs_sl = conv_st.hostSlice(u16).?;
    for (0..3) |si| {
        for (0..qkv_dim) |ch| {
            if (cs_sl[si * qkv_dim + ch] != qkvz_sl[(m - 3 + si) * qkv_stride + ch]) bad_st += 1;
        }
    }

    // Check g and BF16-rounded beta
    var max_dg: f32 = 0.0;
    var bad_beta: usize = 0;
    const ab_sl = ab.hostSlice(u16).?;
    const al_sl = a_log.hostSlice(f32).?;
    const dt_sl = dt_bias.hostSlice(u16).?;
    const g_sl = g_out.hostSlice(f32).?;
    const b_sl = beta_out.hostSlice(f32).?;
    for (0..m) |row| {
        for (0..hv) |h| {
            const x = qs.bf16ToF32(qs.f32ToBf16(qs.bf16ToF32(ab_sl[row * ab_stride + h]) + qs.bf16ToF32(dt_sl[h])));
            const sp: f32 = if (x > 20.0) x else if (x < -20.0) @exp(x) else @log(1.0 + @exp(x));
            const ref_g: f32 = -(@exp(al_sl[h]) * sp);
            max_dg = @max(max_dg, @abs(g_sl[row * hv + h] - ref_g));

            const bf = qs.bf16ToF32(ab_sl[row * ab_stride + hv + h]);
            const b_ex = qs.bf16ToF32(qs.f32ToBf16(@exp(@abs(bf))));
            const b_den = qs.bf16ToF32(qs.f32ToBf16(1.0 + b_ex));
            const b_y = qs.f32ToBf16(1.0 / b_den);
            const ref_b = qs.bf16ToF32(if (bf < 0.0) b_y else qs.f32ToBf16(1.0 - qs.bf16ToF32(b_y)));
            if (b_sl[row * hv + h] != ref_b) bad_beta += 1;
        }
    }
    std.debug.print("[qwen4 GDN strided m=62 prework] PASS bad_q={d} bad_k={d} bad_v={d} bad_st={d} bad_beta={d} max_dg={e:.2}\n", .{ bad_q, bad_k, bad_v, bad_st, bad_beta, max_dg });
    try std.testing.expectEqual(@as(usize, 0), bad_q);
    try std.testing.expectEqual(@as(usize, 0), bad_k);
    try std.testing.expectEqual(@as(usize, 0), bad_v);
    try std.testing.expectEqual(@as(usize, 0), bad_st);
    try std.testing.expectEqual(@as(usize, 0), bad_beta);
    try std.testing.expect(max_dg < 1e-4);
}

fn argmaxF32Slice(xs: []const f32) u32 {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    for (xs, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = @intCast(i);
        }
    }
    return best_i;
}

test "qwen4 live GPU MTP + quickdraft E2E: read-only verify invariance, 0/1/2/3-accept atomic commit, and qs_engine_v1 exact parity" {
    var probe_ctx = try qs.Context.init(std.testing.allocator);
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const alloc = std.testing.allocator;
    const dir = ".zig-cache/test-qwen4-mtp-quickdraft-e2e";
    defer cwd.deleteTree(io, dir) catch {};
    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, 512, false, 0x1100_0000);
    defer alloc.free(cfg_json);

    const prompt = [_]u32{ 11, 23, 37, 53, 71 };

    // Verify drafting is OFF by default (`MLX_SERVE_QWEN4_MTP_DEPTH` unset -> 0), then opt-in to depth 2.
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
    try std.testing.expectEqual(@as(u32, 0), qwen4.metal_executor.MetalExecutor.configuredMtpDepth());
    try std.testing.expectEqual(@as(c_int, 0), c_env.setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1));
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
    const costs = CheapDrafts.set();
    defer costs.restore();

    // ── PART A & B: Direct MetalExecutor Read-Only Invariance + Forced 0/1/2/3-Accept Atomic Commit via quickdraft ──
    {
        const parsed_cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
        var exec = try qwen4.metal_executor.MetalExecutor.init(
            alloc,
            dir,
            parsed_cfg,
            .hint8,
            256,
            64,
            2,
            2 * 1024 * 1024 * 1024,
            null,
            null,
        );
        defer exec.deinit();
        _ = try exec.ensureTestSlotState(1);
        try std.testing.expect(exec.weights.mtp != null);
        // The depth is the one of the plan, also if the variable changes after the open.
        try std.testing.expectEqual(@as(c_int, 0), c_env.setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "1", 1));
        try std.testing.expectEqual(@as(u32, 2), exec.maxDraftTokens());
        try std.testing.expectEqual(@as(c_int, 0), c_env.setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1));

        // Reference plain decode on slot 1: prefill + 12 plain 1-token steps.
        var tel_ref: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(1, &prompt, .prefill, true, null, &tel_ref);
        var ref_toks: [13]u32 = undefined;
        {
            const p_ptr: [*]const f32 = @ptrCast(@alignCast(exec.logitsRowPtr(1, 0).?));
            ref_toks[0] = argmaxF32Slice(p_ptr[0..512]);
        }
        for (0..12) |step_i| {
            const t_in = [_]u32{ref_toks[step_i]};
            _ = try exec.runForwardStep(1, &t_in, .decode_batch, true, null, &tel_ref);
            const p_ptr: [*]const f32 = @ptrCast(@alignCast(exec.logitsRowPtr(1, 0).?));
            ref_toks[step_i + 1] = argmaxF32Slice(p_ptr[0..512]);
        }

        // Speculative slot 0: prefill same prompt.
        var tel_sp: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, null, &tel_sp);
        {
            const p_ptr: [*]const f32 = @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?));
            try std.testing.expectEqual(ref_toks[0], argmaxF32Slice(p_ptr[0..512]));
        }

        // Snapshot ALL live GPU state tensors byte-for-byte BEFORE read-only draftStep + verifyLinearChain.
        const sl0 = &exec.slot_states[0];
        const snapBytes = struct {
            fn dupe(a: std.mem.Allocator, t: qs.Tensor) ![]u8 {
                const p = t.hostPtr().?;
                return try a.dupe(u8, p[0..t.nbytes()]);
            }
        }.dupe;
        const live_gdn_st = if (sl0.gdnBufIdx(0) == 1) sl0.gdn_states_alt.?[0].raw else sl0.gdn_states[0].raw;
        const live_gdn_cv = if (sl0.gdnBufIdx(0) == 1) sl0.gdn_conv_states_alt.?[0] else sl0.gdn_conv_states[0];
        const gdn_st_before = try snapBytes(alloc, live_gdn_st);
        defer alloc.free(gdn_st_before);
        const gdn_cv_before = try snapBytes(alloc, live_gdn_cv);
        defer alloc.free(gdn_cv_before);
        const kvk_before = try snapBytes(alloc, sl0.kv_k_caches[0]);
        defer alloc.free(kvk_before);
        const kvv_before = try snapBytes(alloc, sl0.kv_v_caches[0]);
        defer alloc.free(kvv_before);
        const qpool_before = try snapBytes(alloc, sl0.qsa_k_pools[0]);
        defer alloc.free(qpool_before);
        const qtail_before = try snapBytes(alloc, sl0.qsa_k_raw_tails[0]);
        defer alloc.free(qtail_before);
        const mtp_k_before = try snapBytes(alloc, sl0.mtp.?.k_cache);
        defer alloc.free(mtp_k_before);
        const mtp_v_before = try snapBytes(alloc, sl0.mtp.?.v_cache);
        defer alloc.free(mtp_v_before);
        const mtp_qpool_before = try snapBytes(alloc, sl0.mtp.?.qsa_k_pool);
        defer alloc.free(mtp_qpool_before);
        const mtp_qtail_before = try snapBytes(alloc, sl0.mtp.?.qsa_k_raw_tail);
        defer alloc.free(mtp_qtail_before);
        const mtp_ls_before = try snapBytes(alloc, sl0.mtp.?.last_stream);
        defer alloc.free(mtp_ls_before);
        const kv_pos_before = sl0.kv_pos;
        const gdn_idx_before = sl0.gdn_buf_idx;
        const mtp_off_before = sl0.mtp.?.head_seq_offset;
        const mtp_base_before = sl0.mtp.?.head_pos_base;
        const mtp_nb_before = sl0.mtp.?.qsa_nb_cached;
        const mtp_tail_before = sl0.mtp.?.qsa_tail_len;
        const mtp_lpos_before = sl0.mtp.?.last_pos;

        const MtpKvHelper = struct {
            const bf16_qnan: u16 = 0x7FC0;

            fn expectHeadRowsEqual(t: qs.Tensor, snap_bytes: []const u8, row_start: usize, row_end: usize) !void {
                try std.testing.expectEqual(@as(@TypeOf(t.ndim), 4), t.ndim);
                try std.testing.expectEqual(@as(i32, 1), t.shape[0]);
                try std.testing.expectEqual(qs.DType.bfloat16, t.dtype);
                const hkv: usize = @intCast(t.shape[1]);
                const kv_cap: usize = @intCast(t.shape[2]);
                const row_bytes: usize = @as(usize, @intCast(t.shape[3])) * 2;
                try std.testing.expect(row_start <= row_end and row_end <= kv_cap);
                const cur = t.hostPtr().?[0..t.nbytes()];
                try std.testing.expectEqual(hkv * kv_cap * row_bytes, cur.len);
                try std.testing.expectEqual(cur.len, snap_bytes.len);
                for (0..hkv) |h| {
                    const base = (h * kv_cap + row_start) * row_bytes;
                    const len = (row_end - row_start) * row_bytes;
                    try std.testing.expectEqualSlices(u8, snap_bytes[base .. base + len], cur[base .. base + len]);
                }
            }

            fn poisonHeadRows(t: qs.Tensor, row_start: usize, row_end: usize) !void {
                try std.testing.expectEqual(@as(@TypeOf(t.ndim), 4), t.ndim);
                try std.testing.expectEqual(@as(i32, 1), t.shape[0]);
                try std.testing.expectEqual(qs.DType.bfloat16, t.dtype);
                const hkv: usize = @intCast(t.shape[1]);
                const kv_cap: usize = @intCast(t.shape[2]);
                const hd: usize = @intCast(t.shape[3]);
                try std.testing.expect(row_start <= row_end and row_end <= kv_cap);
                const dst = t.hostSlice(u16).?;
                for (0..hkv) |h| {
                    const base = (h * kv_cap + row_start) * hd;
                    @memset(dst[base .. base + (row_end - row_start) * hd], bf16_qnan);
                }
            }
        };

        // Call READ-ONLY draftStep(depth=3) + verifyLinearChain(4 rows) and assert 0 live bytes mutated!
        // Note: zero-copy dense MTP drafting (`encodeMtpDraftChain`, `!use_sparse`) legitimately writes
        // uncommitted scratch rows into the dead suffix `[live_len, live_len + depth)` of
        // `mtp.{k,v}_cache` (`[1, hkv, kv_cap, head_dim] bf16`) without advancing `head_seq_offset`.
        // Live rows `[0, live_len)` and untouched tail rows `[live_len + depth, kv_cap)` across EVERY
        // KV head MUST have 0 bytes changed.
        var d_probe: [3]u32 = @splat(0);
        const nd_probe = try exec.draftStep(0, ref_toks[0], 3, &d_probe);
        try std.testing.expectEqual(@as(u32, 3), nd_probe);
        _ = try exec.verifyLinearChain(0, ref_toks[0], &d_probe, null, &tel_sp);

        try std.testing.expectEqual(kv_pos_before, sl0.kv_pos);
        try std.testing.expectEqual(gdn_idx_before, sl0.gdn_buf_idx);
        try std.testing.expectEqual(mtp_off_before, sl0.mtp.?.head_seq_offset);
        try std.testing.expectEqual(mtp_base_before, sl0.mtp.?.head_pos_base);
        try std.testing.expectEqual(mtp_nb_before, sl0.mtp.?.qsa_nb_cached);
        try std.testing.expectEqual(mtp_tail_before, sl0.mtp.?.qsa_tail_len);
        try std.testing.expectEqual(mtp_lpos_before, sl0.mtp.?.last_pos);
        const live_gdn_st_after = if (sl0.gdnBufIdx(0) == 1) sl0.gdn_states_alt.?[0].raw else sl0.gdn_states[0].raw;
        const live_gdn_cv_after = if (sl0.gdnBufIdx(0) == 1) sl0.gdn_conv_states_alt.?[0] else sl0.gdn_conv_states[0];
        try std.testing.expectEqualSlices(u8, gdn_st_before, live_gdn_st_after.hostPtr().?[0..live_gdn_st_after.nbytes()]);
        try std.testing.expectEqualSlices(u8, gdn_cv_before, live_gdn_cv_after.hostPtr().?[0..live_gdn_cv_after.nbytes()]);
        try std.testing.expectEqualSlices(u8, kvk_before, sl0.kv_k_caches[0].hostPtr().?[0..sl0.kv_k_caches[0].nbytes()]);
        try std.testing.expectEqualSlices(u8, kvv_before, sl0.kv_v_caches[0].hostPtr().?[0..sl0.kv_v_caches[0].nbytes()]);
        try std.testing.expectEqualSlices(u8, qpool_before, sl0.qsa_k_pools[0].hostPtr().?[0..sl0.qsa_k_pools[0].nbytes()]);
        try std.testing.expectEqualSlices(u8, qtail_before, sl0.qsa_k_raw_tails[0].hostPtr().?[0..sl0.qsa_k_raw_tails[0].nbytes()]);

        const mtp_live_len: usize = mtp_off_before;
        const mtp_kv_cap: usize = @intCast(sl0.mtp.?.k_cache.shape[2]);
        try std.testing.expect(mtp_live_len > 0 and mtp_live_len + nd_probe <= mtp_kv_cap);
        try MtpKvHelper.expectHeadRowsEqual(sl0.mtp.?.k_cache, mtp_k_before, 0, mtp_live_len);
        try MtpKvHelper.expectHeadRowsEqual(sl0.mtp.?.v_cache, mtp_v_before, 0, mtp_live_len);
        try MtpKvHelper.expectHeadRowsEqual(sl0.mtp.?.k_cache, mtp_k_before, mtp_live_len + nd_probe, mtp_kv_cap);
        try MtpKvHelper.expectHeadRowsEqual(sl0.mtp.?.v_cache, mtp_v_before, mtp_live_len + nd_probe, mtp_kv_cap);
        try std.testing.expectEqualSlices(u8, mtp_qpool_before, sl0.mtp.?.qsa_k_pool.hostPtr().?[0..sl0.mtp.?.qsa_k_pool.nbytes()]);
        try std.testing.expectEqualSlices(u8, mtp_qtail_before, sl0.mtp.?.qsa_k_raw_tail.hostPtr().?[0..sl0.mtp.?.qsa_k_raw_tail.nbytes()]);
        try std.testing.expectEqualSlices(u8, mtp_ls_before, sl0.mtp.?.last_stream.hostPtr().?[0..sl0.mtp.?.last_stream.nbytes()]);
        {
            const hkv: usize = @intCast(sl0.mtp.?.k_cache.shape[1]);
            const hd: usize = @intCast(sl0.mtp.?.k_cache.shape[3]);
            const dk_cap: usize = @intCast(sl0.mtp.?.draft_k.shape[2]);
            for (0..hkv) |h| {
                const suf_off = (h * mtp_kv_cap + mtp_live_len) * hd;
                const dk_off = h * dk_cap * hd;
                try std.testing.expectEqualSlices(
                    u16,
                    sl0.mtp.?.k_cache.hostSlice(u16).?[suf_off .. suf_off + hd],
                    sl0.mtp.?.draft_k.hostSlice(u16).?[dk_off .. dk_off + hd],
                );
                try std.testing.expectEqualSlices(
                    u16,
                    sl0.mtp.?.v_cache.hostSlice(u16).?[suf_off .. suf_off + hd],
                    sl0.mtp.?.draft_v.hostSlice(u16).?[dk_off .. dk_off + hd],
                );
            }
        }

        // Dead-suffix invisibility check (1): poison `[live_len, kv_cap)` of `mtp.{k,v}_cache` with
        // BF16 quiet NaN `0x7FC0` after the rejected draft, re-run `draftStep(depth=3)`, and assert
        // bit-exact `d_probe2 == d_probe`, finite output, unchanged `head_seq_offset`, and 0B live mutation.
        try MtpKvHelper.poisonHeadRows(sl0.mtp.?.k_cache, mtp_live_len, mtp_kv_cap);
        try MtpKvHelper.poisonHeadRows(sl0.mtp.?.v_cache, mtp_live_len, mtp_kv_cap);
        var d_probe2: [3]u32 = @splat(0);
        const nd_probe2 = try exec.draftStep(0, ref_toks[0], 3, &d_probe2);
        try std.testing.expectEqual(@as(u32, 3), nd_probe2);
        try std.testing.expectEqualSlices(u32, &d_probe, &d_probe2);
        try std.testing.expectEqual(mtp_off_before, sl0.mtp.?.head_seq_offset);
        try MtpKvHelper.expectHeadRowsEqual(sl0.mtp.?.k_cache, mtp_k_before, 0, mtp_live_len);
        try MtpKvHelper.expectHeadRowsEqual(sl0.mtp.?.v_cache, mtp_v_before, 0, mtp_live_len);

        // Forced 0, 1, 2, AND 3 accepted rounds coordinated through `quickdraft.QuickDraftSession`!
        // Dead-suffix invisibility check (2): poison `[head_seq_offset, kv_cap)` with BF16 qNaN
        // before every forced 0/1/2/3-accept round so any read of uncommitted suffix rows would fail.
        const qd_sess = try qwen4.spec_decode.QuickDraftSession.createMtp(alloc, sl0.kv_pos, 32, ref_toks[0], 3);
        defer qd_sess.destroy();

        var cur_idx: usize = 0; // ref_toks[cur_idx] is current root
        const forced_rounds = [_]struct { n_draft: usize, want_acc: u32 }{
            .{ .n_draft = 2, .want_acc = 0 },
            .{ .n_draft = 2, .want_acc = 1 },
            .{ .n_draft = 2, .want_acc = 2 },
            .{ .n_draft = 3, .want_acc = 3 },
        };
        for (forced_rounds) |fr| {
            try MtpKvHelper.poisonHeadRows(sl0.mtp.?.k_cache, sl0.mtp.?.head_seq_offset, mtp_kv_cap);
            try MtpKvHelper.poisonHeadRows(sl0.mtp.?.v_cache, sl0.mtp.?.head_seq_offset, mtp_kv_cap);

            var drafts: [3]u32 = @splat(0);
            for (0..fr.n_draft) |di| {
                const true_tok = ref_toks[cur_idx + 1 + di];
                drafts[di] = if (di < fr.want_acc) true_tok else ((true_tok + 1) % 512);
            }
            const pr = try qd_sess.packLinearRound(ref_toks[cur_idx], drafts[0..fr.n_draft]);
            _ = try exec.verifyLinearChain(0, ref_toks[cur_idx], drafts[0..fr.n_draft], null, &tel_sp);

            var tgt_am: [4]u32 = @splat(0);
            for (0..pr.len) |vi| {
                const p_ptr: [*]const f32 = @ptrCast(@alignCast(exec.logitsRowPtr(0, vi).?));
                tgt_am[vi] = argmaxF32Slice(p_ptr[0..512]);
            }
            const vr = try qd_sess.verifyGreedy(&pr, tgt_am[0..pr.len], &.{}, 32);
            try std.testing.expectEqual(fr.want_acc, vr.accepted);
            try std.testing.expectEqual(fr.want_acc + 1, vr.k_commit);
            for (0..vr.emitted_len) |ei| {
                try std.testing.expectEqual(ref_toks[cur_idx + 1 + ei], vr.emitted[ei]);
            }

            try exec.commitSpeculativeRound(0, vr.accepted, pr.tokens_u32[0..vr.k_commit], null, &tel_sp);
            const kv_op = try qd_sess.commitRound(pr.round, &vr, fr.n_draft);
            try std.testing.expectEqual(sl0.kv_pos, kv_op.kv_new_pos);
            cur_idx += vr.k_commit;
        }
        {
            const post_commit_live: usize = sl0.mtp.?.head_seq_offset;
            try MtpKvHelper.poisonHeadRows(sl0.mtp.?.k_cache, post_commit_live, mtp_kv_cap);
            try MtpKvHelper.poisonHeadRows(sl0.mtp.?.v_cache, post_commit_live, mtp_kv_cap);
            var d_post1: [3]u32 = @splat(0);
            try std.testing.expectEqual(@as(u32, 3), try exec.draftStep(0, ref_toks[cur_idx], 3, &d_post1));
            try MtpKvHelper.poisonHeadRows(sl0.mtp.?.k_cache, post_commit_live, mtp_kv_cap);
            try MtpKvHelper.poisonHeadRows(sl0.mtp.?.v_cache, post_commit_live, mtp_kv_cap);
            var d_post2: [3]u32 = @splat(0);
            try std.testing.expectEqual(@as(u32, 3), try exec.draftStep(0, ref_toks[cur_idx], 3, &d_post2));
            try std.testing.expectEqualSlices(u32, &d_post1, &d_post2);
            try std.testing.expectEqual(@as(u32, @intCast(post_commit_live)), sl0.mtp.?.head_seq_offset);
        }

        // Dead-suffix invisibility check (3): poison the ENTIRE `[0, kv_cap)` of `mtp.{k,v}_cache`
        // with BF16 qNaN, rewind slot 0 to 0 (`rewindSlotState(0, 0)`), and start a fresh request
        // on the same slot -> prefill + `draftStep(depth=3)` must reproduce `ref_toks[0]`, `d_probe`,
        // and the live prefix `[0, live_len)` bit-for-bit!
        try MtpKvHelper.poisonHeadRows(sl0.mtp.?.k_cache, 0, mtp_kv_cap);
        try MtpKvHelper.poisonHeadRows(sl0.mtp.?.v_cache, 0, mtp_kv_cap);
        try exec.rewindSlotState(0, 0);
        try std.testing.expectEqual(@as(u32, 0), sl0.kv_pos);
        try std.testing.expectEqual(@as(u32, 0), sl0.mtp.?.head_seq_offset);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, null, &tel_sp);
        {
            const p_ptr: [*]const f32 = @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?));
            try std.testing.expectEqual(ref_toks[0], argmaxF32Slice(p_ptr[0..512]));
        }
        try std.testing.expectEqual(mtp_off_before, sl0.mtp.?.head_seq_offset);
        var d_reuse: [3]u32 = @splat(0);
        try std.testing.expectEqual(@as(u32, 3), try exec.draftStep(0, ref_toks[0], 3, &d_reuse));
        try std.testing.expectEqualSlices(u32, &d_probe, &d_reuse);
        try MtpKvHelper.expectHeadRowsEqual(sl0.mtp.?.k_cache, mtp_k_before, 0, mtp_live_len);
        try MtpKvHelper.expectHeadRowsEqual(sl0.mtp.?.v_cache, mtp_v_before, 0, mtp_live_len);

        std.debug.print("[qwen4 GPU MTP + quickdraft] PART A+B PASS: read-only 0B live mutated, qNaN dead-suffix invisible across reject/0-3-accept/rewind, exact vs plain decode ({d} tokens)\n", .{cur_idx});
    }

    // ── PART C: Full `qs_engine_plugin_init_v2` E2E (`no_drafts=false` via quickdraft vs `no_drafts=true`) ──
    {
        var dummy_ctx: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
        const open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 256,
            .max_concurrent = 2,
            .memory_budget = 512 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\",\"prompt_reuse\":false}"),
            .host = &host,
        };
        const eng = qwen4.engine_entry.loadEngineV2();
        var e_info: qwen4.engine_entry.Info = .{};
        var e_v: qwen4.engine_entry.Verdict = .{};
        const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
        defer eng.close.?(eh);
        try std.testing.expect(e_v.isOk());
        try std.testing.expect(e_info.caps.drafts);

        const Collector = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            done: bool = false,
            reason: qwen4.engine_entry.Reason = .failed,
            toks: [32]u32 = @splat(0),
            len: usize = 0,
            stats: qwen4.engine_entry.Stats = .{},
            fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
                const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
                const t_io = std.Io.Threaded.global_single_threaded.io();
                st.mu.lockUncancelable(t_io);
                defer st.mu.unlock(t_io);
                switch (ev.kind) {
                    .tokens => {
                        for (ev.tokensSlice()) |tk| {
                            if (st.len < st.toks.len) {
                                st.toks[st.len] = tk;
                                st.len += 1;
                            }
                        }
                    },
                    .finished => {
                        st.done = true;
                        st.reason = ev.reason;
                        if (ev.hasStats()) st.stats = ev.stats;
                        st.cond.broadcast(t_io);
                    },
                    else => {},
                }
                return .go;
            }
        };

        var c_base: Collector = .{};
        const req_base: qwen4.engine_entry.Request = .{
            .prompt = qwen4.vtable.Span(u32).of(&prompt),
            .max_tokens = 14,
            .no_drafts = true,
            .sampling = .{ .temperature = 0.0, .seed = 42, .seeded = true },
        };
        try std.testing.expect(eng.submit.?(eh, 101, &req_base, .{ .ctx = @ptrCast(&c_base), .event = Collector.onEvent }).isOk());
        c_base.mu.lockUncancelable(io);
        while (!c_base.done) c_base.cond.waitUncancelable(io, &c_base.mu);
        c_base.mu.unlock(io);

        // Repeat 3 identical speculative requests in ONE `qs_engine_plugin_init_v2` server to prove 100% repeatability!
        var c_specs: [3]Collector = .{ .{}, .{}, .{} };
        for (&c_specs, 0..) |*cs, rep_i| {
            const req_spec: qwen4.engine_entry.Request = .{
                .prompt = qwen4.vtable.Span(u32).of(&prompt),
                .max_tokens = 14,
                .no_drafts = false,
                .sampling = .{ .temperature = 0.0, .seed = 42, .seeded = true },
            };
            try std.testing.expect(eng.submit.?(eh, @intCast(102 + rep_i), &req_spec, .{ .ctx = @ptrCast(cs), .event = Collector.onEvent }).isOk());
            cs.mu.lockUncancelable(io);
            while (!cs.done) cs.cond.waitUncancelable(io, &cs.mu);
            cs.mu.unlock(io);

            try std.testing.expectEqual(qwen4.engine_entry.Reason.length, cs.reason);
            try std.testing.expectEqual(@as(usize, 14), cs.len);
            try std.testing.expectEqualSlices(u32, c_base.toks[0..14], cs.toks[0..14]);
            try std.testing.expect(cs.stats.drafted > 0);
            try std.testing.expect(cs.stats.rounds > 0);
            try std.testing.expectEqualStrings("mtp", cs.stats.specModeSlice());
        }
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_base.reason);
        try std.testing.expectEqual(@as(usize, 14), c_base.len);
        std.debug.print(
            "[qwen4 qs_engine_plugin_init_v2 MTP + quickdraft E2E] PASS: 3x repeated 14/14 greedy tokens bit-exact! rounds={d} drafted={d} accepted={d}\n",
            .{ c_specs[0].stats.rounds, c_specs[0].stats.drafted, c_specs[0].stats.accepted },
        );
    }
}

test "qwen4 35B-geometry MTP repeatability + dense/sparse verify parity (Bug #3/#2/#1/#4 reproducer)" {
    const alloc = std.testing.allocator;
    const cfg = qwen4.served_model.withServedSizes(.{
        .vocab_size = 512,
        .num_hidden_layers = 4, // L0=GDN, L1=GDN, L2=GDN+PLE, L3=Full-Attn+QSA
        .max_position_embeddings = 4096,
        .full_attention_interval = 4,
        .has_ple = true,
        .ple_layer_idx = 2,
        .ple_conv_kernel = 4,
        .ple = .{
            .ngram_size = 3,
            .heads_per_ngram = 8,
            .ngram_vocab_size_base = 1024,
            .divisible_by = 512,
            .split_parts = 1,
            .seed = 10007,
        },
        .hint8 = .{
            .is_hint4l_experts = true,
            .block_size = 256,
            .hadamard = 256,
        },
    });
    const ctx_win: u32 = 4096;
    const chunk: u32 = 4096;

    var ctx = try qs.Context.init(alloc);
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) {
        ctx.deinit();
        return error.SkipZigTest;
    }
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    const rt_before_all = if (@hasDecl(qs.Device, "runtimeCompileCount")) ctx.dev.runtimeCompileCount() else 0;

    const Helpers = struct {
        fn fillI8(t: qs.Tensor, seed: u64) void {
            var rng = std.Random.DefaultPrng.init(seed);
            const r = rng.random();
            for (t.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -32, 32));
        }
        fn fillU8(t: qs.Tensor, seed: u64) void {
            var rng = std.Random.DefaultPrng.init(seed);
            const r = rng.random();
            r.bytes(t.hostSlice(u8).?);
        }
        fn fillU64(t: qs.Tensor, seed: u64) void {
            var rng = std.Random.DefaultPrng.init(seed);
            const r = rng.random();
            for (t.hostSlice(u64).?) |*v| v.* = r.int(u64);
        }
        fn fillF32(t: qs.Tensor, val: f32) void {
            @memset(t.hostSlice(f32).?, val);
        }
        fn fillBf16Const(t: qs.Tensor, val: f32) void {
            @memset(t.hostSlice(u16).?, qs.f32ToBf16(val));
        }
        fn allocH8(a: *qs.Arena, n: i32, k: i32, seed: u64, sc: f32) !qwen4.model_weights.LinearTensor {
            const wq = try a.allocTensor(&.{ n, k }, .int8);
            const ws = try a.allocTensor(&.{ @divExact(k, 256), n }, .float32);
            fillI8(wq, seed);
            fillF32(ws, sc);
            return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
        }
        fn allocBf(a: *qs.Arena, n: i32, k: i32, seed: u64, sc: f32) !qwen4.model_weights.LinearTensor {
            const w = try a.allocTensor(&.{ n, k }, .bfloat16);
            fillBf16(w.hostSlice(u16).?, seed, sc);
            return .{ .bf16 = w };
        }
        fn makeHc(a: *qs.Arena, with_inj: bool, seed: u64) !qwen4.model_weights.HcTensorBlock {
            const norm = try a.allocTensor(&.{ 4, 2048 }, .bfloat16);
            fillBf16Const(norm, 1.0);
            const down = try allocH8(a, 256, 8192, seed + 1, 0.005);
            const up = try allocH8(a, 8192, 256, seed + 2, 0.005);
            const jhs_q = try a.allocTensor(&.{ 2048, 4, 256 }, .int8);
            const jhs_s = try a.allocTensor(&.{ 2048, 4 }, .float32);
            // Match exact `loadHcBlock` JHS transpose so fused L1/L2 == generic HC!
            const src_q = up.hint8.w_q.hostSlice(i8).?;
            const dst_q = jhs_q.hostSlice(i8).?;
            const src_s = up.hint8.w_s.hostSlice(f32).?;
            const dst_s = jhs_s.hostSlice(f32).?;
            for (0..4) |s_i| {
                for (0..2048) |j_i| {
                    const sr = s_i * 2048 + j_i;
                    const dr = j_i * 4 + s_i;
                    @memcpy(dst_q[dr * 256 .. (dr + 1) * 256], src_q[sr * 256 .. (sr + 1) * 256]);
                    dst_s[dr] = src_s[sr];
                }
            }
            var inj: ?qwen4.model_weights.LinearTensor = null;
            var inj_t: ?qwen4.quickweights.WeightKN = null;
            if (with_inj) {
                const ij = try allocBf(a, 4, 8192, seed + 3, 0.05);
                const it = try a.allocTensor(&.{ 8192, 4 }, .bfloat16);
                const is = ij.bf16.hostSlice(u16).?;
                const id = it.hostSlice(u16).?;
                for (0..4) |r| {
                    for (0..8192) |c| id[c * 4 + r] = is[r * 8192 + c];
                }
                inj = ij;
                inj_t = .{ .raw = it };
            }
            return .{
                .hc_norm = norm,
                .down = down,
                .up = up,
                .inject = inj,
                .up_jhs_q = jhs_q,
                .up_jhs_s = jhs_s,
                .inject_t = inj_t,
            };
        }
        fn sliceLinear(base: qwen4.model_weights.LinearTensor, row0: usize, n_rows: i32) !qwen4.model_weights.LinearTensor {
            const h8 = base.hint8;
            const k: usize = @intCast(h8.w_q.shape[1]);
            const nb: i32 = h8.w_s.shape[0];
            const n_tot: usize = @intCast(h8.w_q.shape[0]);
            var wq = try qs.Tensor.initContiguous(h8.w_q.mtlBuf(), h8.w_q.byteOffset() + row0 * k, if (h8.w_q.hostPtr()) |p| p + row0 * k else null, &.{ n_rows, @intCast(k) }, .int8);
            wq.owner = h8.w_q.owner;
            // For scales [nb, n_tot], only works when row0 == 0 or we copy; handled by caller for small parts.
            _ = nb;
            _ = n_tot;
            return .{ .hint8 = .{ .w_q = wq, .w_s = h8.w_s } };
        }
    };

    var w_arena = try ctx.createArena(1200 * 1024 * 1024);

    const embed_t = try w_arena.allocTensor(&.{ 512, 2048 }, .bfloat16);
    fillBf16(embed_t.hostSlice(u16).?, 0xA001, 0.25);
    const lm_head = try Helpers.allocH8(&w_arena, 512, 2048, 0xA002, 0.01);
    const hc_attn = try Helpers.makeHc(&w_arena, true, 0xA100);
    const hc_mlp = try Helpers.makeHc(&w_arena, true, 0xA200);
    const final_mixer = try Helpers.makeHc(&w_arena, false, 0xA300);

    // GDN block with EXACT joined QKVZ and AB_T matching separate QKV/Z/A/B!
    const gdn_qkvz = try Helpers.allocH8(&w_arena, 12288, 2048, 0xB001, 0.004);
    const gdn_qkv = try Helpers.allocH8(&w_arena, 8192, 2048, 0xB001, 0.004);
    const gdn_z = try Helpers.allocH8(&w_arena, 4096, 2048, 0xB002, 0.004);
    // Copy exact rows of qkv & z into qkvz so prefill/decode/verify all share identical weights!
    @memcpy(gdn_qkvz.hint8.w_q.hostSlice(i8).?[0 .. 8192 * 2048], gdn_qkv.hint8.w_q.hostSlice(i8).?);
    @memcpy(gdn_qkvz.hint8.w_q.hostSlice(i8).?[8192 * 2048 ..], gdn_z.hint8.w_q.hostSlice(i8).?);
    const gdn_ab = try Helpers.allocBf(&w_arena, 64, 2048, 0xB003, 0.05);
    const gdn_a = try Helpers.allocBf(&w_arena, 32, 2048, 0xB003, 0.05);
    const gdn_b = try Helpers.allocBf(&w_arena, 32, 2048, 0xB004, 0.05);
    @memcpy(gdn_ab.bf16.hostSlice(u16).?[0 .. 32 * 2048], gdn_a.bf16.hostSlice(u16).?);
    @memcpy(gdn_ab.bf16.hostSlice(u16).?[32 * 2048 ..], gdn_b.bf16.hostSlice(u16).?);
    const gdn_ab_t = try w_arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
    {
        const s = gdn_ab.bf16.hostSlice(u16).?;
        const d = gdn_ab_t.hostSlice(u16).?;
        for (0..64) |r| {
            for (0..2048) |c| d[c * 64 + r] = s[r * 2048 + c];
        }
    }
    const gdn_conv = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    fillBf16(gdn_conv.hostSlice(u16).?, 0xB005, 0.15);
    const gdn_alog_f32 = try w_arena.allocTensor(&.{32}, .float32);
    const gdn_alog_bf16 = try w_arena.allocTensor(&.{32}, .bfloat16);
    Helpers.fillF32(gdn_alog_f32, -0.25);
    Helpers.fillBf16Const(gdn_alog_bf16, -0.25);
    const gdn_dt = try w_arena.allocTensor(&.{32}, .bfloat16);
    Helpers.fillBf16Const(gdn_dt, 0.1);
    const gdn_nw = try w_arena.allocTensor(&.{128}, .bfloat16);
    Helpers.fillBf16Const(gdn_nw, 1.0);
    const gdn_block: qwen4.model_weights.GdnTensorBlock = .{
        .in_proj_qkv = gdn_qkv,
        .in_proj_z = gdn_z,
        .in_proj_a = gdn_a,
        .in_proj_b = gdn_b,
        .in_proj_qkvz = gdn_qkvz,
        .in_proj_ab = gdn_ab,
        .in_proj_ab_t = .{ .raw = gdn_ab_t },
        .out_proj = try Helpers.allocH8(&w_arena, 2048, 4096, 0xB006, 0.004),
        .conv1d_w = gdn_conv,
        .a_log = gdn_alog_f32,
        .a_log_bf16 = gdn_alog_bf16,
        .dt_bias = gdn_dt,
        .norm_w = gdn_nw,
    };

    // Full-Attn block with EXACT joined_qkvi matching separate q/k/v/idx_qk!
    const jqkvi = try Helpers.allocH8(&w_arena, 9856, 2048, 0xC001, 0.004);
    const q_p = try Helpers.allocH8(&w_arena, 8192, 2048, 0xC010, 0.004);
    const k_p = try Helpers.allocH8(&w_arena, 512, 2048, 0xC011, 0.004);
    const v_p = try Helpers.allocH8(&w_arena, 512, 2048, 0xC012, 0.004);
    const idx_p = try Helpers.allocH8(&w_arena, 640, 2048, 0xC013, 0.004);
    {
        const dst = jqkvi.hint8.w_q.hostSlice(i8).?;
        @memcpy(dst[0 .. 8192 * 2048], q_p.hint8.w_q.hostSlice(i8).?);
        @memcpy(dst[8192 * 2048 .. 8704 * 2048], k_p.hint8.w_q.hostSlice(i8).?);
        @memcpy(dst[8704 * 2048 .. 9216 * 2048], v_p.hint8.w_q.hostSlice(i8).?);
        @memcpy(dst[9216 * 2048 .. 9856 * 2048], idx_p.hint8.w_q.hostSlice(i8).?);
    }
    const qn = try w_arena.allocTensor(&.{256}, .bfloat16);
    const kn = try w_arena.allocTensor(&.{256}, .bfloat16);
    const iqn = try w_arena.allocTensor(&.{128}, .bfloat16);
    const ikn = try w_arena.allocTensor(&.{128}, .bfloat16);
    Helpers.fillBf16Const(qn, 1.0);
    Helpers.fillBf16Const(kn, 1.0);
    Helpers.fillBf16Const(iqn, 1.0);
    Helpers.fillBf16Const(ikn, 1.0);
    const full_block: qwen4.model_weights.FullAttnTensorBlock = .{
        .q_proj = q_p,
        .k_proj = k_p,
        .v_proj = v_p,
        .o_proj = try Helpers.allocH8(&w_arena, 2048, 4096, 0xC014, 0.004),
        .q_norm = qn,
        .k_norm = kn,
        .idx_qk = idx_p,
        .idx_q_norm = iqn,
        .idx_k_norm = ikn,
        .joined_qkvi = jqkvi,
    };

    // Shared HINT4L MoE block (`E=256, I=512, H=2048`) exercising `#54` decode & coop prefill!
    const gu_w = try w_arena.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
    const gu_m = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .uint64);
    const gu_s = try w_arena.allocTensor(&.{ 256, 8, 1024 }, .float32);
    const gu_s_enb = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
    const dn_w = try w_arena.allocTensor(&.{ 256, 2048, 256 }, .uint8);
    const dn_m = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .uint64);
    const dn_s = try w_arena.allocTensor(&.{ 256, 2, 2048 }, .float32);
    const dn_s_enb = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
    Helpers.fillU8(gu_w, 0xD001);
    Helpers.fillU64(gu_m, 0xD002);
    Helpers.fillF32(gu_s, 0.002);
    Helpers.fillF32(gu_s_enb, 0.002);
    Helpers.fillU8(dn_w, 0xD003);
    Helpers.fillU64(dn_m, 0xD004);
    Helpers.fillF32(dn_s, 0.002);
    Helpers.fillF32(dn_s_enb, 0.002);

    const router = try Helpers.allocBf(&w_arena, 256, 2048, 0xD010, 0.05);
    const r_q = try w_arena.allocTensor(&.{ 256, 2048 }, .int8);
    const r_s = try w_arena.allocTensor(&.{ 8, 256 }, .float32);
    const seg_bf = try Helpers.allocBf(&w_arena, 1, 2048, 0xD011, 0.05);
    const sg_rot = try w_arena.allocTensor(&.{2048}, .float32);
    // Pre-quantize router & rotate shared_expert_gate exactly as `MetalExecutor.init` does!
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try @import("turbonax_quant").encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = router.bf16, .q = r_q, .s = r_s, .variant = .r1 });
        _ = try @import("turbonax_quant").encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
            .x = seg_bf.bf16,
            .x_rot = try qs.Tensor.initContiguous(sg_rot.mtlBuf(), sg_rot.byteOffset(), sg_rot.hostPtr(), &.{ 1, 2048 }, .float32),
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const sh_g = try Helpers.allocH8(&w_arena, 512, 2048, 0xD020, 0.004);
    const sh_u = try Helpers.allocH8(&w_arena, 512, 2048, 0xD021, 0.004);
    const sh_gu = try Helpers.allocH8(&w_arena, 1024, 2048, 0xD020, 0.004);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[0 .. 512 * 2048], sh_g.hint8.w_q.hostSlice(i8).?);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[512 * 2048 ..], sh_u.hint8.w_q.hostSlice(i8).?);
    const moe_block: qwen4.model_weights.MoeTensorBlock = .{
        .router = router,
        .router_q = r_q,
        .router_s = r_s,
        .sg_rot_f32 = sg_rot,
        .experts = .{ .hint4l = .{
            .gu_w = gu_w,
            .gu_m = gu_m,
            .gu_s = gu_s,
            .gu_s_enb = gu_s_enb,
            .gu_w_i8 = null,
            .dn_w = dn_w,
            .dn_m = dn_m,
            .dn_s = dn_s,
            .dn_s_enb = dn_s_enb,
            .dn_w_i8 = null,
        } },
        .shared_gate = sh_g,
        .shared_up = sh_u,
        .shared_gate_up = sh_gu,
        .shared_down = try Helpers.allocH8(&w_arena, 2048, 512, 0xD022, 0.004),
        .shared_expert_gate = seg_bf,
    };

    const ple_kp = try Helpers.allocH8(&w_arena, 8192, 2048, 0xE001, 0.004);
    const ple_vp = try Helpers.allocH8(&w_arena, 2048, 2048, 0xE002, 0.004);
    const ple_jkv = try Helpers.allocH8(&w_arena, 10240, 2048, 0xE001, 0.004);
    @memcpy(ple_jkv.hint8.w_q.hostSlice(i8).?[0 .. 8192 * 2048], ple_kp.hint8.w_q.hostSlice(i8).?);
    @memcpy(ple_jkv.hint8.w_q.hostSlice(i8).?[8192 * 2048 ..], ple_vp.hint8.w_q.hostSlice(i8).?);
    const ple_nk = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nq = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nc = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_cw = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    Helpers.fillBf16Const(ple_nk, 1.0);
    Helpers.fillBf16Const(ple_nq, 1.0);
    Helpers.fillBf16Const(ple_nc, 1.0);
    fillBf16(ple_cw.hostSlice(u16).?, 0xE003, 0.1);
    const ple_block: qwen4.model_weights.PleLayerTensors = .{
        .key_proj = ple_kp,
        .value_proj = ple_vp,
        .joined_kv = ple_jkv,
        .norm_key = ple_nk,
        .norm_query = ple_nq,
        .norm_conv = ple_nc,
        .conv_w = ple_cw,
    };

    const pre_ne = try w_arena.allocTensor(&.{2048}, .bfloat16);
    const pre_nh = try w_arena.allocTensor(&.{8192}, .bfloat16);
    Helpers.fillBf16Const(pre_ne, 1.0);
    Helpers.fillBf16Const(pre_nh, 1.0);
    const mtp_block: qwen4.model_weights.MtpTensorBlock = .{
        .prefix = "mtp",
        .pre_norm_emb = pre_ne,
        .pre_norm_hid = pre_nh,
        .fc_emb = try Helpers.allocH8(&w_arena, 2048, 2048, 0xF001, 0.004),
        .fc_hid = try Helpers.allocH8(&w_arena, 2048, 2048, 0xF002, 0.004),
        .fc_hid_flat = false,
        .hc_attn = hc_attn,
        .self_attn = full_block,
        .hc_mlp = hc_mlp,
        .moe = moe_block,
        .mixer = final_mixer,
    };

    const layers = try alloc.alloc(qwen4.model_weights.LayerTensors, 4);
    layers[0] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = null };
    layers[1] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = null };
    layers[2] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = ple_block };
    layers[3] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .full = full_block }, .moe = moe_block, .ple = null };

    const gdn_qs = try w_arena.allocTensor(&.{1}, .bfloat16);
    const gdn_ks = try w_arena.allocTensor(&.{1}, .bfloat16);
    Helpers.fillBf16Const(gdn_qs, 1.0 / 128.0);
    Helpers.fillBf16Const(gdn_ks, 1.0 / @sqrt(128.0));
    var ple_nh = try qwen4.ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );
    const ple_pages: i32 = @intCast(@max((@as(usize, @intCast(ple_nh.total_rows)) * 256 + 4095) / 4096, 256));
    const ple_tbl = try w_arena.allocTensor(&.{ ple_pages, 512 }, .uint64);
    fillBf16(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(ple_tbl.hostSlice(u64).?)), 0xE010, 0.05);

    var weights: qwen4.model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = embed_t },
        .lm_head = lm_head,
        .final_mixer = final_mixer,
        .layers = layers,
        .mtp = mtp_block,
        .gdn_q_scale_bf16 = gdn_qs,
        .gdn_k_scale_bf16 = gdn_ks,
        .ple_table = ple_tbl,
        .ple_format = .bf16,
        .ple_row_bytes = 256,
    };

    const fast_caps = qwen4.routes.forward_dataflow.FastWeightCaps.fromWeights(&weights, true);
    const scratch_bytes = qwen4.routes.forward_dataflow.computeExecutorScratchBytesWithCaps(
        cfg,
        .hint8,
        ctx_win,
        chunk,
        qwen4.metal_executor.MAX_STEP_TOKENS,
        32,
        16,
        128,
        512,
        2048,
        4,
        true,
        ple_nh.n_heads,
        fast_caps,
    );
    var state_arena = try ctx.createArena(128 * 1024 * 1024);
    const scratch_arena = try ctx.createArena(@intCast(scratch_bytes));

    const slot_states = try alloc.alloc(qwen4.routes.forward_dataflow.SlotDataflowState, 1);
    const gdn_st = try alloc.alloc(qwen4.quickweights.GdnStateDvDk, 3);
    const gdn_cv = try alloc.alloc(qs.Tensor, 3);
    const gdn_st_alt = try alloc.alloc(qwen4.quickweights.GdnStateDvDk, 3);
    const gdn_cv_alt = try alloc.alloc(qs.Tensor, 3);
    const gdn_pk = try alloc.alloc(qs.Tensor, 3);
    const gdn_pv = try alloc.alloc(qs.Tensor, 3);
    const gdn_pg = try alloc.alloc(qs.Tensor, 3);
    const gdn_ci = try alloc.alloc(qs.Tensor, 3);
    for (0..3) |gi| {
        gdn_st[gi] = .{ .raw = try state_arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
        gdn_st_alt[gi] = .{ .raw = try state_arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
        gdn_cv[gi] = try state_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        gdn_cv_alt[gi] = try state_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        @memset(gdn_st[gi].raw.hostSlice(u16).?, 0);
        @memset(gdn_st_alt[gi].raw.hostSlice(u16).?, 0);
        @memset(gdn_cv[gi].hostSlice(u16).?, 0);
        @memset(gdn_cv_alt[gi].hostSlice(u16).?, 0);
        gdn_pk[gi] = try state_arena.allocTensor(&.{ 8, 16, 128 }, .float32);
        gdn_pv[gi] = try state_arena.allocTensor(&.{ 8, 32, 128 }, .float32);
        gdn_pg[gi] = try state_arena.allocTensor(&.{ 8, 32, 2 }, .float32);
        gdn_ci[gi] = try state_arena.allocTensor(&.{ 11, 8192 }, .bfloat16);
    }
    const kvk = try alloc.alloc(qs.Tensor, 1);
    const kvv = try alloc.alloc(qs.Tensor, 1);
    const qkp = try alloc.alloc(qs.Tensor, 1);
    const qkt = try alloc.alloc(qs.Tensor, 1);
    const qtl = try alloc.alloc(u32, 1);
    const qnb = try alloc.alloc(u32, 1);
    const ck = try alloc.alloc(qs.Tensor, 1);
    const cv = try alloc.alloc(qs.Tensor, 1);
    const ckr = try alloc.alloc(qs.Tensor, 1);
    kvk[0] = try state_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16);
    kvv[0] = try state_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16);
    qkp[0] = try state_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16);
    qkt[0] = try state_arena.allocTensor(&.{ 4, 128 }, .bfloat16);
    qtl[0] = 0;
    qnb[0] = 0;
    ck[0] = try state_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16);
    cv[0] = try state_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16);
    ckr[0] = try state_arena.allocTensor(&.{ 8, 128 }, .bfloat16);
    const ple_cs = try state_arena.allocTensor(&.{ 1, 9, 8192 }, .bfloat16);
    @memset(ple_cs.hostSlice(u16).?, 0);
    const ple_cat = try state_arena.allocTensor(&.{ 1, 33, 8192 }, .bfloat16);
    const logits_t = try state_arena.allocTensor(&.{ qwen4.metal_executor.MAX_STEP_TOKENS, 512 }, .float32);
    const vh_stream = try state_arena.allocTensor(&.{ 8, 8192 }, .bfloat16);

    slot_states[0] = .{
        .gdn_states = gdn_st,
        .gdn_conv_states = gdn_cv,
        .gdn_states_alt = gdn_st_alt,
        .gdn_conv_states_alt = gdn_cv_alt,
        .gdn_buf_idx = @splat(0),
        .kv_k_caches = kvk,
        .kv_v_caches = kvv,
        .qsa_k_pools = qkp,
        .qsa_k_raw_tails = qkt,
        .qsa_k_tail_lens = qtl,
        .qsa_nb_cached = qnb,
        .ple_conv_state = ple_cs,
        .ple_conv_valid = false,
        .kv_pos = 0,
        .dirty = false,
        .logits_f32 = logits_t,
        .verify_capture = .{
            .gdn_pk = gdn_pk,
            .gdn_pv = gdn_pv,
            .gdn_pg = gdn_pg,
            .gdn_conv_in = gdn_ci,
            .attn_cand_k = ck,
            .attn_cand_v = cv,
            .attn_cand_kraw = ckr,
            .ple_conv_cat = ple_cat,
            .verify_h_stream = vh_stream,
            .has_verify_h_stream = true,
        },
        .mtp = .{
            .k_cache = try state_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16),
            .v_cache = try state_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16),
            .qsa_k_pool = try state_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16),
            .qsa_k_raw_tail = try state_arena.allocTensor(&.{ 4, 128 }, .bfloat16),
            .last_stream = try state_arena.allocTensor(&.{ 1, 8192 }, .bfloat16),
            .draft_k = try state_arena.allocTensor(&.{ 1, 2, 7, 256 }, .bfloat16),
            .draft_v = try state_arena.allocTensor(&.{ 1, 2, 7, 256 }, .bfloat16),
            .draft_kraw = try state_arena.allocTensor(&.{ 7, 128 }, .bfloat16),
            .draft_stream = try state_arena.allocTensor(&.{ 1, 8192 }, .bfloat16),
        },
    };

    const verify_check = qwen4.routes.forward_dataflow.verifyReady(
        .hint8,
        cfg,
        &weights,
        @divExact(ctx_win, @max(cfg.qsa.compress_ratio, 1)),
    );
    try std.testing.expect(verify_check == .ready);

    var exec: qwen4.metal_executor.MetalExecutor = .{
        .allocator = alloc,
        .cfg = cfg,
        .active_route = .hint8,
        .context_window = ctx_win,
        .prefill_chunk = chunk,
        .max_concurrent = 1,
        .ctx = ctx,
        .memory = try .init(16384, true),
        .weights_arena = w_arena,
        .ple_arena = null,
        .state_arena = state_arena,
        .scratch_arena = scratch_arena,
        .weights = weights,
        .slot_states = slot_states,
        .verify_ready = true,
        .last_runtime_compile_count = rt_before_all,
    };
    defer exec.deinit();

    // Prompts: exact S66 length (67) and sparse QSA length (2100 > 2052)!
    var s66: [67]u32 = undefined;
    for (&s66, 0..) |*t, i| t.* = @intCast((i * 19 + 7) % 512);
    var p_long: [2100]u32 = undefined;
    for (&p_long, 0..) |*t, i| t.* = @intCast((i * 31 + 11) % 512);

    const runPlain = struct {
        fn go(ex: *qwen4.metal_executor.MetalExecutor, nh: *const qwen4.ple_hash.NgramHash, prompt: []const u32, out: []u32) !void {
            ex.resetSlotState(0);
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            _ = try ex.runForwardStep(0, prompt, .prefill, true, nh, &tel);
            var cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..512]);
            out[0] = cur;
            for (1..out.len) |i| {
                const one = [_]u32{cur};
                _ = try ex.runForwardStep(0, &one, .decode_batch, true, nh, &tel);
                const plp = @as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..512];
                if (i == 1) {
                    std.debug.print("  [diag prompt_len={d}] plain_step1_logits[0..4]={d:.4},{d:.4},{d:.4},{d:.4}\n", .{ prompt.len, plp[0], plp[1], plp[2], plp[3] });
                }
                cur = argmaxF32Slice(plp);
                out[i] = cur;
            }
        }
    }.go;

    const runSpec = struct {
        fn go(ex: *qwen4.metal_executor.MetalExecutor, nh: *const qwen4.ple_hash.NgramHash, prompt: []const u32, out: []u32, drafts_log: []u32) !void {
            ex.resetSlotState(0);
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            _ = try ex.runForwardStep(0, prompt, .prefill, true, nh, &tel);
            var cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..512]);
            out[0] = cur;
            var emitted: usize = 1;
            var d_pos: usize = 0;

            // Exercise the EXACT heap-pinned `QuickDraftSession` lifecycle used by `engine_entry.zig`.
            const qd_sess = try qwen4.spec_decode.QuickDraftSession.createMtp(
                ex.allocator,
                @intCast(prompt.len),
                @intCast(out.len - emitted),
                cur,
                2,
            );
            defer qd_sess.destroy();

            while (emitted < out.len) {
                const rem = out.len - emitted;
                if (rem == 1) {
                    const one = [_]u32{cur};
                    _ = try ex.runForwardStep(0, &one, .decode_batch, true, nh, &tel);
                    cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..512]);
                    out[emitted] = cur;
                    emitted += 1;
                    break;
                }
                const d_lim: u32 = @min(@as(u32, 2), @as(u32, @intCast(rem - 1)));
                var dbuf: [2]u32 = @splat(0);
                const nd = try ex.draftStep(0, cur, d_lim, &dbuf);
                for (0..nd) |di| {
                    if (d_pos < drafts_log.len) {
                        drafts_log[d_pos] = dbuf[di];
                        d_pos += 1;
                    }
                }
                const packed_round = try qd_sess.packLinearRound(cur, dbuf[0..nd]);
                _ = try ex.verifyLinearChain(0, cur, dbuf[0..nd], nh, &tel);
                try std.testing.expect(ex.slot_states[0].verify_capture.?.gdn_full_accept_valid);

                var target_am: [3]u32 = @splat(0);
                for (0..packed_round.len) |vi| {
                    target_am[vi] = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, vi).?)))[0..512]);
                }
                const verdict = try qd_sess.verifyGreedy(&packed_round, target_am[0..packed_round.len], &.{}, rem);
                try ex.commitSpeculativeRound(0, verdict.accepted, packed_round.tokens_u32[0..verdict.k_commit], nh, &tel);
                _ = try qd_sess.commitRound(packed_round.round, &verdict, nd);
                for (0..verdict.emitted_len) |ei| {
                    if (emitted < out.len) {
                        out[emitted] = verdict.emitted[ei];
                        emitted += 1;
                    }
                }
                cur = verdict.bonus_token;
            }
        }
    }.go;

    const runSpecChained = struct {
        fn go(ex: *qwen4.metal_executor.MetalExecutor, nh: *const qwen4.ple_hash.NgramHash, prompt: []const u32, out: []u32, drafts_log: []u32) !void {
            ex.resetSlotState(0);
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            _ = try ex.runForwardStep(0, prompt, .prefill, true, nh, &tel);
            var cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..512]);
            out[0] = cur;
            var emitted: usize = 1;
            var d_pos: usize = 0;

            const qd_sess = try qwen4.spec_decode.QuickDraftSession.createMtp(
                ex.allocator,
                @intCast(prompt.len),
                @intCast(out.len - emitted),
                cur,
                2,
            );
            defer qd_sess.destroy();

            while (emitted < out.len) {
                const rem = out.len - emitted;
                if (rem == 1) {
                    const one = [_]u32{cur};
                    _ = try ex.runForwardStep(0, &one, .decode_batch, true, nh, &tel);
                    cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..512]);
                    out[emitted] = cur;
                    emitted += 1;
                    break;
                }
                const d_lim: u32 = @min(@as(u32, 2), @as(u32, @intCast(rem - 1)));
                var dbuf: [2]u32 = @splat(0);
                var target_am: [3]u32 = @splat(0);
                // First run separate draftStep + verifyLinearChain from identical read-only slot state
                // to prove 0-mismatch bit-identity against 1-CB chained runGreedySpeculativeRound!
                var sep_draft: [2]u32 = @splat(0);
                var sep_am: [3]u32 = @splat(0);
                const nd_sep = try ex.draftStep(0, cur, d_lim, &sep_draft);
                _ = try ex.verifyLinearChain(0, cur, sep_draft[0..nd_sep], nh, &tel);
                for (0..1 + nd_sep) |vi| {
                    sep_am[vi] = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, vi).?)))[0..512]);
                }

                // Now run 1-CB chained draft -> verify -> GPU argmax+finite from the exact same live state!
                const ch_res = try ex.runGreedySpeculativeRound(0, cur, d_lim, &dbuf, &target_am, nh, &tel);
                try std.testing.expectEqual(@as(u32, 1), ch_res.receipt.?.command_buffers);
                try std.testing.expectEqual(nd_sep, ch_res.n_draft);
                try std.testing.expectEqualSlices(u32, sep_draft[0..nd_sep], dbuf[0..ch_res.n_draft]);
                try std.testing.expectEqualSlices(u32, sep_am[0 .. 1 + nd_sep], target_am[0 .. 1 + ch_res.n_draft]);
                try std.testing.expect(ex.slot_states[0].verify_capture.?.gdn_full_accept_valid);

                for (0..ch_res.n_draft) |di| {
                    if (d_pos < drafts_log.len) {
                        drafts_log[d_pos] = dbuf[di];
                        d_pos += 1;
                    }
                }
                const packed_round = try qd_sess.packLinearRound(cur, dbuf[0..ch_res.n_draft]);
                const verdict = try qd_sess.verifyGreedy(&packed_round, target_am[0..packed_round.len], &.{}, rem);
                try ex.commitSpeculativeRound(0, verdict.accepted, packed_round.tokens_u32[0..verdict.k_commit], nh, &tel);
                _ = try qd_sess.commitRound(packed_round.round, &verdict, ch_res.n_draft);
                for (0..verdict.emitted_len) |ei| {
                    if (emitted < out.len) {
                        out[emitted] = verdict.emitted[ei];
                        emitted += 1;
                    }
                }
                cur = verdict.bonus_token;
            }
        }
    }.go;

    var s66_plain: [12]u32 = undefined;
    try runPlain(&exec, &ple_nh, &s66, &s66_plain);
    var p_plain: [8]u32 = undefined;
    try runPlain(&exec, &ple_nh, &p_long, &p_plain);

    // Run alternating & repeated sequence in ONE executor: P_long x2 -> S66 x3 -> P_long -> S66 -> Chained P_long & S66!
    var p_spec1: [8]u32 = undefined;
    var p_spec2: [8]u32 = undefined;
    var p_spec3: [8]u32 = undefined;
    var p_chained: [8]u32 = undefined;
    var p_d1: [16]u32 = @splat(9999);
    var p_d2: [16]u32 = @splat(9999);
    var p_d3: [16]u32 = @splat(9999);
    var p_d_ch: [16]u32 = @splat(9999);
    try runSpec(&exec, &ple_nh, &p_long, &p_spec1, &p_d1);
    try runSpec(&exec, &ple_nh, &p_long, &p_spec2, &p_d2);

    var s66_spec1: [12]u32 = undefined;
    var s66_spec2: [12]u32 = undefined;
    var s66_spec3: [12]u32 = undefined;
    var s66_spec4: [12]u32 = undefined;
    var s66_chained: [12]u32 = undefined;
    var s66_d1: [24]u32 = @splat(9999);
    var s66_d2: [24]u32 = @splat(9999);
    var s66_d3: [24]u32 = @splat(9999);
    var s66_d4: [24]u32 = @splat(9999);
    var s66_d_ch: [24]u32 = @splat(9999);
    try runSpec(&exec, &ple_nh, &s66, &s66_spec1, &s66_d1);
    try runSpec(&exec, &ple_nh, &s66, &s66_spec2, &s66_d2);
    try runSpec(&exec, &ple_nh, &s66, &s66_spec3, &s66_d3);
    try runSpec(&exec, &ple_nh, &p_long, &p_spec3, &p_d3);
    try runSpec(&exec, &ple_nh, &s66, &s66_spec4, &s66_d4);
    try runSpecChained(&exec, &ple_nh, &p_long, &p_chained, &p_d_ch);
    try runSpecChained(&exec, &ple_nh, &s66, &s66_chained, &s66_d_ch);

    try std.testing.expectEqualSlices(u32, &p_plain, &p_spec1);
    try std.testing.expectEqualSlices(u32, &p_spec1, &p_spec2);
    try std.testing.expectEqualSlices(u32, &p_spec1, &p_spec3);
    try std.testing.expectEqualSlices(u32, &p_spec1, &p_chained);
    try std.testing.expectEqualSlices(u32, &p_d1, &p_d2);
    try std.testing.expectEqualSlices(u32, &p_d1, &p_d3);
    try std.testing.expectEqualSlices(u32, &p_d1, &p_d_ch);
    try std.testing.expectEqualSlices(u32, &s66_plain, &s66_spec1);
    try std.testing.expectEqualSlices(u32, &s66_spec1, &s66_spec2);
    try std.testing.expectEqualSlices(u32, &s66_spec2, &s66_spec3);
    try std.testing.expectEqualSlices(u32, &s66_spec3, &s66_spec4);
    try std.testing.expectEqualSlices(u32, &s66_spec1, &s66_chained);
    try std.testing.expectEqualSlices(u32, &s66_d1, &s66_d2);
    try std.testing.expectEqualSlices(u32, &s66_d2, &s66_d3);
    try std.testing.expectEqualSlices(u32, &s66_d3, &s66_d4);
    try std.testing.expectEqualSlices(u32, &s66_d1, &s66_d_ch);

    const rt_after_all = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    try std.testing.expectEqual(rt_before_all, rt_after_all);
    std.debug.print("[35B-geom MTP gate + D3 1-CB chained] P_long(x4) + S66(x5) alternating: 0-ULP bit-exact vs plain & separate, cmd_bufs=1, gdn_fa=true, rt_jit=0!\n", .{});
}

fn rintF32(x: f32) f32 {
    const ax = @abs(x);
    if (ax >= 8388608.0) return x;
    const two23: f32 = 8388608.0;
    return if (x >= 0.0) (x + two23) - two23 else (x - two23) + two23;
}

fn bf16OrderedKey(bits: u16) i32 {
    if ((bits & 0x8000) != 0) return -@as(i32, bits & 0x7FFF);
    return @as(i32, bits);
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    const d = bf16OrderedKey(a) - bf16OrderedKey(b);
    return @intCast(if (d < 0) -d else d);
}

fn cpuQuantBf16ToQ4G64(
    x_bf16: []const u16,
    w_q_out: []u32,
    scales_out: []u16,
    biases_out: []u16,
    total_groups: usize,
) void {
    for (0..total_groups) |g| {
        const base = g * 64;
        var vmin: f32 = std.math.inf(f32);
        var vmax: f32 = -std.math.inf(f32);
        for (0..64) |i| {
            const v = bf16ToF32(x_bf16[base + i]);
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        const b_u16 = f32ToBf16Rne(vmin);
        const s_u16 = f32ToBf16Rne((vmax - vmin) / 15.0);
        biases_out[g] = b_u16;
        scales_out[g] = s_u16;
        const bias = bf16ToF32(b_u16);
        const scale = bf16ToF32(s_u16);
        const inv_s: f32 = if (scale > 0.0) (1.0 / scale) else 0.0;
        for (0..8) |wi| {
            var word: u32 = 0;
            for (0..8) |j| {
                const v = bf16ToF32(x_bf16[base + wi * 8 + j]);
                const qf = std.math.clamp(rintF32((v - bias) * inv_s), 0.0, 15.0);
                const q: u32 = @intFromFloat(qf);
                word |= (q << @intCast(j * 4));
            }
            w_q_out[g * 8 + wi] = word;
        }
    }
}

test "qwen4_model GPU 0-ULP parity: encodeQuantBf16ToQ4G64 + turbonax q4_row_inv matmul" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // Part A: 2D [13, 256] BF16 -> Q4-G64 with constant group + exact .5 midpoints
    {
        const rows: usize = 13;
        const k: usize = 256;
        const ng = rows * (k / 64);
        const x_t = try arena.allocTensor(&.{ @intCast(rows), @intCast(k) }, .bfloat16);
        const wq_t = try arena.allocTensor(&.{ @intCast(rows), @intCast(k / 8) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ @intCast(rows), @intCast(k / 64) }, .bfloat16);
        const bi_t = try arena.allocTensor(&.{ @intCast(rows), @intCast(k / 64) }, .bfloat16);

        const xs = x_t.hostSlice(u16).?;
        fillBf16(xs, 0x9401_0001, 1.25);
        // Group 0: constant value (scale == 0 edge case)
        for (0..64) |i| xs[i] = f32ToBf16Rne(0.375);
        // Group 1: exact range [0, 15] with .5 midpoints (tests IEEE-754 rint ties-to-even)
        xs[64] = f32ToBf16Rne(0.0);
        xs[65] = f32ToBf16Rne(15.0);
        for (2..64) |i| {
            xs[64 + i] = f32ToBf16Rne(@as(f32, @floatFromInt(i % 15)) + 0.5);
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeQuantBf16ToQ4G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_t,
            .w_q = wq_t,
            .scales = sc_t,
            .biases = bi_t,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const ref_wq = try alloc.alloc(u32, ng * 8);
        defer alloc.free(ref_wq);
        const ref_sc = try alloc.alloc(u16, ng);
        defer alloc.free(ref_sc);
        const ref_bi = try alloc.alloc(u16, ng);
        defer alloc.free(ref_bi);
        cpuQuantBf16ToQ4G64(xs, ref_wq, ref_sc, ref_bi, ng);

        var wq_bad: usize = 0;
        for (wq_t.hostSlice(u32).?, ref_wq) |a, b| {
            if (a != b) wq_bad += 1;
        }
        const sc_bad = countDiffU16(sc_t.hostSlice(u16).?, ref_sc);
        const bi_bad = countDiffU16(bi_t.hostSlice(u16).?, ref_bi);
        std.debug.print("[qwen4_model 0-ULP] quant_bf16_to_q4_g64 2D[13,256]: wq_bad={d} sc_bad={d} bi_bad={d}\n", .{ wq_bad, sc_bad, bi_bad });
        try std.testing.expectEqual(@as(usize, 0), wq_bad);
        try std.testing.expectEqual(@as(usize, 0), sc_bad);
        try std.testing.expectEqual(@as(usize, 0), bi_bad);
    }

    // Part B: 3D [4, 9, 128] BF16 -> Q4-G64
    {
        try arena.reset();
        const e: usize = 4;
        const n: usize = 9;
        const k: usize = 128;
        const ng = e * n * (k / 64);
        const x_t = try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(k) }, .bfloat16);
        const wq_t = try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(k / 8) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(k / 64) }, .bfloat16);
        const bi_t = try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(k / 64) }, .bfloat16);
        fillBf16(x_t.hostSlice(u16).?, 0x9401_0002, 0.85);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeQuantBf16ToQ4G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_t,
            .w_q = wq_t,
            .scales = sc_t,
            .biases = bi_t,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const ref_wq = try alloc.alloc(u32, ng * 8);
        defer alloc.free(ref_wq);
        const ref_sc = try alloc.alloc(u16, ng);
        defer alloc.free(ref_sc);
        const ref_bi = try alloc.alloc(u16, ng);
        defer alloc.free(ref_bi);
        cpuQuantBf16ToQ4G64(x_t.hostSlice(u16).?, ref_wq, ref_sc, ref_bi, ng);

        var wq_bad: usize = 0;
        for (wq_t.hostSlice(u32).?, ref_wq) |a, b| {
            if (a != b) wq_bad += 1;
        }
        const sc_bad = countDiffU16(sc_t.hostSlice(u16).?, ref_sc);
        const bi_bad = countDiffU16(bi_t.hostSlice(u16).?, ref_bi);
        std.debug.print("[qwen4_model 0-ULP] quant_bf16_to_q4_g64 3D[4,9,128]: wq_bad={d} sc_bad={d} bi_bad={d}\n", .{ wq_bad, sc_bad, bi_bad });
        try std.testing.expectEqual(@as(usize, 0), wq_bad);
        try std.testing.expectEqual(@as(usize, 0), sc_bad);
        try std.testing.expectEqual(@as(usize, 0), bi_bad);
    }

    // Part C: `turbonax_nax_bf16.q4_row_inv.encode` on GPU-quantized weights matches BF16 matmul
    {
        try arena.reset();
        const m: usize = 4;
        const n: usize = 32;
        const k: usize = 256;
        const x_t = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        const w_bf16_t = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .bfloat16);
        const wq_t = try arena.allocTensor(&.{ @intCast(n), @intCast(k / 8) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ @intCast(n), @intCast(k / 64) }, .bfloat16);
        const bi_t = try arena.allocTensor(&.{ @intCast(n), @intCast(k / 64) }, .bfloat16);
        const y_t = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);

        fillBf16(x_t.hostSlice(u16).?, 0x9401_0003, 0.5);
        fillBf16(w_bf16_t.hostSlice(u16).?, 0x9401_0004, 0.5);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeQuantBf16ToQ4G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = w_bf16_t,
            .w_q = wq_t,
            .scales = sc_t,
            .biases = bi_t,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_bf16.q4_row_inv.encode(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_t,
            .w_q = wq_t,
            .scales = sc_t,
            .biases = bi_t,
            .y_out = y_t,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const xs = x_t.hostSlice(u16).?;
        const ws = w_bf16_t.hostSlice(u16).?;
        const wqs = wq_t.hostSlice(u32).?;
        const scs = sc_t.hostSlice(u16).?;
        const bis = bi_t.hostSlice(u16).?;
        const ys = y_t.hostSlice(u16).?;

        var max_deq_ulp: u32 = 0;
        var sq_err: f64 = 0.0;
        var sq_ref: f64 = 0.0;
        for (0..m) |mi| {
            for (0..n) |ni| {
                var acc_deq: f32 = 0.0;
                var acc_bf16: f32 = 0.0;
                for (0..k / 64) |gi| {
                    const s_val = bf16ToF32(scs[ni * (k / 64) + gi]);
                    const b_val = bf16ToF32(bis[ni * (k / 64) + gi]);
                    for (0..8) |wi| {
                        const word = wqs[ni * (k / 8) + gi * 8 + wi];
                        for (0..8) |j| {
                            const ki = gi * 64 + wi * 8 + j;
                            const xv = bf16ToF32(xs[mi * k + ki]);
                            const q: f32 = @floatFromInt((word >> @intCast(j * 4)) & 0xF);
                            acc_deq += xv * (s_val * q + b_val);
                            acc_bf16 += xv * bf16ToF32(ws[ni * k + ki]);
                        }
                    }
                }
                const got_u16 = ys[mi * n + ni];
                const deq_u16 = f32ToBf16Rne(acc_deq);
                max_deq_ulp = @max(max_deq_ulp, bf16UlpDiff(got_u16, deq_u16));
                const diff: f64 = @as(f64, bf16ToF32(got_u16)) - @as(f64, acc_bf16);
                sq_err += diff * diff;
                sq_ref += @as(f64, acc_bf16) * @as(f64, acc_bf16);
            }
        }
        const rel_rmse = @sqrt(sq_err / @max(sq_ref, 1e-12));
        std.debug.print("[qwen4_model parity] quant_bf16_to_q4_g64 -> q4_row_inv: max_deq_ulp={d} rel_rmse_vs_bf16={d:.5}\n", .{ max_deq_ulp, rel_rmse });
        try std.testing.expect(max_deq_ulp <= 1);
        try std.testing.expect(rel_rmse < 0.08);
    }
}

test "qwen4_model GPU parity: encodeQ4G64MoeDecodeS1Swiglu + encodeQ4G64MoeDecodeS2SumShared" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const cases = [_]struct { e: usize, h: usize, i: usize, topk: usize, seed: u64 }{
        .{ .e = 16, .h = 256, .i = 128, .topk = 8, .seed = 0x5100_0001 },
        .{ .e = 8, .h = 2048, .i = 512, .topk = 8, .seed = 0x5100_0002 },
    };

    for (cases) |tc| {
        try arena.reset();
        const x_in = try arena.allocTensor(&.{ 1, @intCast(tc.h) }, .bfloat16);
        const w_gu_bf16 = try arena.allocTensor(&.{ @intCast(tc.e), @intCast(2 * tc.i), @intCast(tc.h) }, .bfloat16);
        const w_gu_q = try arena.allocTensor(&.{ @intCast(tc.e), @intCast(2 * tc.i), @intCast(tc.h / 8) }, .uint32);
        const w_gu_s = try arena.allocTensor(&.{ @intCast(tc.e), @intCast(2 * tc.i), @intCast(tc.h / 64) }, .bfloat16);
        const w_gu_b = try arena.allocTensor(&.{ @intCast(tc.e), @intCast(2 * tc.i), @intCast(tc.h / 64) }, .bfloat16);

        const w_dn_bf16 = try arena.allocTensor(&.{ @intCast(tc.e), @intCast(tc.h), @intCast(tc.i) }, .bfloat16);
        const w_dn_q = try arena.allocTensor(&.{ @intCast(tc.e), @intCast(tc.h), @intCast(tc.i / 8) }, .uint32);
        const w_dn_s = try arena.allocTensor(&.{ @intCast(tc.e), @intCast(tc.h), @intCast(tc.i / 64) }, .bfloat16);
        const w_dn_b = try arena.allocTensor(&.{ @intCast(tc.e), @intCast(tc.h), @intCast(tc.i / 64) }, .bfloat16);

        const inds = try arena.allocTensor(&.{@intCast(tc.topk)}, .uint32);
        const scores = try arena.allocTensor(&.{@intCast(tc.topk)}, .bfloat16);
        const sh_down = try arena.allocTensor(&.{ 1, @intCast(tc.h) }, .bfloat16);
        const sg_logit = try arena.allocTensor(&.{1}, .bfloat16);
        const act_out1 = try arena.allocTensor(&.{ @intCast(tc.topk), @intCast(tc.i) }, .bfloat16);
        const act_out2 = try arena.allocTensor(&.{ @intCast(tc.topk), @intCast(tc.i) }, .bfloat16);
        const y_out1 = try arena.allocTensor(&.{ 1, @intCast(tc.h) }, .bfloat16);
        const y_out2 = try arena.allocTensor(&.{ 1, @intCast(tc.h) }, .bfloat16);

        fillBf16(x_in.hostSlice(u16).?, tc.seed + 1, 0.35);
        fillBf16(w_gu_bf16.hostSlice(u16).?, tc.seed + 2, 0.12);
        fillBf16(w_dn_bf16.hostSlice(u16).?, tc.seed + 3, 0.12);
        fillBf16(sh_down.hostSlice(u16).?, tc.seed + 4, 0.4);
        sg_logit.hostSlice(u16).?[0] = f32ToBf16Rne(0.65);

        const ind_s = inds.hostSlice(u32).?;
        const sc_s = scores.hostSlice(u16).?;
        for (0..tc.topk) |slot| {
            ind_s[slot] = @intCast((slot * 3 + 1) % tc.e);
            sc_s[slot] = f32ToBf16Rne(0.05 + 0.025 * @as(f32, @floatFromInt(slot)));
        }

        // Quantize weights on GPU, then run S1+S2 twice to verify determinism + CPU parity.
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeQuantBf16ToQ4G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = w_gu_bf16,
            .w_q = w_gu_q,
            .scales = w_gu_s,
            .biases = w_gu_b,
        });
        _ = try qwen4_model.dispatch.encodeQuantBf16ToQ4G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = w_dn_bf16,
            .w_q = w_dn_q,
            .scales = w_dn_s,
            .biases = w_dn_b,
        });
        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeQ4G64MoeDecodeS1Swiglu(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .w_q = w_gu_q,
            .scales = w_gu_s,
            .biases = w_gu_b,
            .inds = inds,
            .act_out = act_out1,
        });
        _ = try qwen4_model.dispatch.encodeQ4G64MoeDecodeS1Swiglu(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .w_q = w_gu_q,
            .scales = w_gu_s,
            .biases = w_gu_b,
            .inds = inds,
            .act_out = act_out2,
        });
        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeQ4G64MoeDecodeS2SumShared(ctx.dev, &ctx.pipelines, &enc, .{
            .act_in = act_out1,
            .w_q = w_dn_q,
            .scales = w_dn_s,
            .biases = w_dn_b,
            .inds = inds,
            .scores = scores,
            .sh_down = sh_down,
            .sg_logit = sg_logit,
            .y_out = y_out1,
        });
        _ = try qwen4_model.dispatch.encodeQ4G64MoeDecodeS2SumShared(ctx.dev, &ctx.pipelines, &enc, .{
            .act_in = act_out2,
            .w_q = w_dn_q,
            .scales = w_dn_s,
            .biases = w_dn_b,
            .inds = inds,
            .scores = scores,
            .sh_down = sh_down,
            .sg_logit = sg_logit,
            .y_out = y_out2,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // 0-ULP determinism across repeated runs
        try std.testing.expectEqual(@as(usize, 0), countDiffU16(act_out1.hostSlice(u16).?, act_out2.hostSlice(u16).?));
        try std.testing.expectEqual(@as(usize, 0), countDiffU16(y_out1.hostSlice(u16).?, y_out2.hostSlice(u16).?));

        // Exact CPU reference for Stage 1 (SwiGLU)
        const xs = x_in.hostSlice(u16).?;
        const gu_q = w_gu_q.hostSlice(u32).?;
        const gu_s = w_gu_s.hostSlice(u16).?;
        const gu_b = w_gu_b.hostSlice(u16).?;
        const act_got = act_out1.hostSlice(u16).?;
        var max_ulp_s1: u32 = 0;
        const h_ng = tc.h / 64;
        const h_nw = tc.h / 8;
        for (0..tc.topk) |slot| {
            const ex: usize = ind_s[slot];
            for (0..tc.i) |col| {
                const row_g = ex * (2 * tc.i) + col;
                const row_u = row_g + tc.i;
                var gate: f32 = 0.0;
                var up: f32 = 0.0;
                for (0..h_ng) |gi| {
                    const wsg = bf16ToF32(gu_s[row_g * h_ng + gi]);
                    const wbg = bf16ToF32(gu_b[row_g * h_ng + gi]);
                    const wsu = bf16ToF32(gu_s[row_u * h_ng + gi]);
                    const wbu = bf16ToF32(gu_b[row_u * h_ng + gi]);
                    var dpg: f32 = 0.0;
                    var dpu: f32 = 0.0;
                    var xsum: f32 = 0.0;
                    for (0..8) |wi| {
                        const wg_word = gu_q[row_g * h_nw + gi * 8 + wi];
                        const wu_word = gu_q[row_u * h_nw + gi * 8 + wi];
                        for (0..8) |j| {
                            const xv = bf16ToF32(xs[gi * 64 + wi * 8 + j]);
                            const qg: f32 = @floatFromInt((wg_word >> @intCast(j * 4)) & 0xF);
                            const qu: f32 = @floatFromInt((wu_word >> @intCast(j * 4)) & 0xF);
                            dpg += xv * qg;
                            dpu += xv * qu;
                            xsum += xv;
                        }
                    }
                    gate += wsg * dpg + wbg * xsum;
                    up += wsu * dpu + wbu * xsum;
                }
                const sw = (gate / (1.0 + @exp(-gate))) * up;
                const ref_u16 = f32ToBf16Rne(sw);
                max_ulp_s1 = @max(max_ulp_s1, bf16UlpDiff(act_got[slot * tc.i + col], ref_u16));
            }
        }

        // Exact CPU reference for Stage 2 (weighted sum + shared expert gate)
        const dn_q = w_dn_q.hostSlice(u32).?;
        const dn_s = w_dn_s.hostSlice(u16).?;
        const dn_b = w_dn_b.hostSlice(u16).?;
        const sh_s = sh_down.hostSlice(u16).?;
        const sg_val = bf16ToF32(sg_logit.hostSlice(u16).?[0]);
        const sg_w: f32 = 1.0 / (1.0 + @exp(-sg_val));
        const y_got = y_out1.hostSlice(u16).?;
        var max_ulp_s2: u32 = 0;
        const i_ng = tc.i / 64;
        const i_nw = tc.i / 8;
        for (0..tc.h) |col| {
            var total: f32 = 0.0;
            for (0..tc.topk) |slot| {
                const ex: usize = ind_s[slot];
                const rw = bf16ToF32(sc_s[slot]);
                const w_row = ex * tc.h + col;
                var dot: f32 = 0.0;
                for (0..i_ng) |gi| {
                    const ws = bf16ToF32(dn_s[w_row * i_ng + gi]);
                    const wb = bf16ToF32(dn_b[w_row * i_ng + gi]);
                    var dp: f32 = 0.0;
                    var xsum: f32 = 0.0;
                    for (0..8) |wi| {
                        const w_word = dn_q[w_row * i_nw + gi * 8 + wi];
                        for (0..8) |j| {
                            const av = bf16ToF32(act_got[slot * tc.i + gi * 64 + wi * 8 + j]);
                            const q: f32 = @floatFromInt((w_word >> @intCast(j * 4)) & 0xF);
                            dp += av * q;
                            xsum += av;
                        }
                    }
                    dot += ws * dp + wb * xsum;
                }
                total += rw * dot;
            }
            const ref_u16 = f32ToBf16Rne(total + sg_w * bf16ToF32(sh_s[col]));
            max_ulp_s2 = @max(max_ulp_s2, bf16UlpDiff(y_got[col], ref_u16));
        }

        std.debug.print(
            "[qwen4_model parity] q4_g64_moe_decode E={d} H={d} I={d} topk={d}: max_ulp_s1={d} max_ulp_s2={d} (0-ULP repeatable)\n",
            .{ tc.e, tc.h, tc.i, tc.topk, max_ulp_s1, max_ulp_s2 },
        );
        try std.testing.expect(max_ulp_s1 <= 1);
        try std.testing.expect(max_ulp_s2 <= 1);
    }
}

test "qwen4_model GPU 0-ULP parity: encodeArgmaxFiniteF32 (M=1/3, V=248320, ties, dst_offset, +/-Inf & qNaN)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const vocab: usize = 248320;
    const logits3 = try arena.allocTensor(&.{ 3, @intCast(vocab) }, .float32);
    const part_val = try arena.allocTensor(&.{ 3, 64 }, .float32);
    const part_idx = try arena.allocTensor(&.{ 3, 64 }, .int32);
    const out_ids = try arena.allocTensor(&.{6}, .int32);
    const nf_flag = try arena.allocTensor(&.{1}, .uint32);

    var rng = std.Random.DefaultPrng.init(0xA46A_0001);
    const r = rng.random();
    const lp = logits3.hostSlice(f32).?;
    for (lp) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * 8.0;

    // Exact ties across distant blocks/lanes: lowest index MUST win!
    lp[0 * vocab + 17] = 12.5;
    lp[0 * vocab + 200001] = 12.5;
    lp[1 * vocab + 16384] = 15.25;
    lp[1 * vocab + 16385] = 15.25;
    lp[2 * vocab + 0] = 9.75;
    lp[2 * vocab + vocab - 1] = 9.75;

    // 1. M=1, V=248320, dst_offset=1
    {
        var logits1 = try qs.Tensor.initContiguous(logits3.mtlBuf(), logits3.byteOffset(), logits3.hostPtr(), &.{ 1, @intCast(vocab) }, .float32);
        logits1.owner = logits3.owner;
        @memset(out_ids.hostSlice(i32).?, -777);
        nf_flag.hostSlice(u32).?[0] = 0;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits1,
            .part_val = part_val,
            .part_idx = part_idx,
            .out_ids = out_ids,
            .nonfinite_flag = nf_flag,
            .dst_offset = 1,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const outs = out_ids.hostSlice(i32).?;
        try std.testing.expectEqual(@as(i32, -777), outs[0]);
        try std.testing.expectEqual(@as(i32, 17), outs[1]);
        try std.testing.expectEqual(@as(i32, -777), outs[2]);
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
    }

    // 2. M=3, V=248320, dst_offset=1
    {
        @memset(out_ids.hostSlice(i32).?, -777);
        nf_flag.hostSlice(u32).?[0] = 0;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits3,
            .part_val = part_val,
            .part_idx = part_idx,
            .out_ids = out_ids,
            .nonfinite_flag = nf_flag,
            .dst_offset = 1,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const outs = out_ids.hostSlice(i32).?;
        try std.testing.expectEqual(@as(i32, -777), outs[0]);
        try std.testing.expectEqual(@as(i32, 17), outs[1]);
        try std.testing.expectEqual(@as(i32, 16384), outs[2]);
        try std.testing.expectEqual(@as(i32, 0), outs[3]);
        try std.testing.expectEqual(@as(i32, -777), outs[4]);
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
    }

    // 3. Small V=512 (< 16384) with all negative logits (idle threads must never win)
    {
        const small_l = try arena.allocTensor(&.{ 1, 512 }, .float32);
        const sl = small_l.hostSlice(f32).?;
        for (sl, 0..) |*v, i| v.* = -500.0 + @as(f32, @floatFromInt(i % 100));
        sl[333] = -100.5;
        sl[444] = -100.5; // tie -> 333 must win
        @memset(out_ids.hostSlice(i32).?, -1);
        nf_flag.hostSlice(u32).?[0] = 0;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = small_l,
            .part_val = part_val,
            .part_idx = part_idx,
            .out_ids = out_ids,
            .nonfinite_flag = nf_flag,
            .dst_offset = 0,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(i32, 333), out_ids.hostSlice(i32).?[0]);
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
    }

    // 4. Negative tests: +Inf, -Inf, and qNaN at arbitrary positions MUST set nonfinite_flag[0] == 1
    const bad_cases = [_]struct { name: []const u8, row: usize, idx: usize, val: f32 }{
        .{ .name = "+Inf", .row = 0, .idx = 123456, .val = std.math.inf(f32) },
        .{ .name = "-Inf", .row = 2, .idx = vocab - 1, .val = -std.math.inf(f32) },
        .{ .name = "qNaN", .row = 1, .idx = 0, .val = @bitCast(@as(u32, 0x7FC00000)) },
    };
    for (bad_cases) |bc| {
        const saved = lp[bc.row * vocab + bc.idx];
        lp[bc.row * vocab + bc.idx] = bc.val;
        nf_flag.hostSlice(u32).?[0] = 0;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits3,
            .part_val = part_val,
            .part_idx = part_idx,
            .out_ids = out_ids,
            .nonfinite_flag = nf_flag,
            .dst_offset = 1,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 1), nf_flag.hostSlice(u32).?[0]);
        lp[bc.row * vocab + bc.idx] = saved;
    }

    // 5. Monotone accumulation: finite call MUST NOT clear nonfinite_flag[0] from 1 -> 0
    {
        nf_flag.hostSlice(u32).?[0] = 1;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits3,
            .part_val = part_val,
            .part_idx = part_idx,
            .out_ids = out_ids,
            .nonfinite_flag = nf_flag,
            .dst_offset = 1,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 1), nf_flag.hostSlice(u32).?[0]);
        try std.testing.expectEqual(@as(i32, 17), out_ids.hostSlice(i32).?[1]);
        try std.testing.expectEqual(@as(i32, 16384), out_ids.hostSlice(i32).?[2]);
        try std.testing.expectEqual(@as(i32, 0), out_ids.hostSlice(i32).?[3]);
    }
    std.debug.print("[qwen4_model 0-ULP] argmax_finite_f32: M=1/3 V=248320 ties dst_offset=1 +Inf/-Inf/qNaN monotone PASS\n", .{});
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// Fixes the step costs so that drafting always pays. A test that expects drafts needs this before it opens
/// the engine: the engine otherwise measures the costs, and on a busy machine it can decide not to draft (#165).
const CheapDrafts = struct {
    const name = "MLX_SERVE_QWEN4_ROUND_LADDER";
    buf: [256:0]u8 = @splat(0),
    present: bool = false,

    fn set() CheapDrafts {
        var before: CheapDrafts = .{};
        if (std.c.getenv(name)) |p| {
            const s = std.mem.sliceTo(p, 0);
            const n = @min(s.len, before.buf.len);
            @memcpy(before.buf[0..n], s[0..n]);
            before.present = true;
        }
        _ = setenv(name, "10;10,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000;10.5,10.5,11,11.5,12", 1);
        return before;
    }

    fn restore(before: *const CheapDrafts) void {
        _ = if (before.present) setenv(name, &before.buf, 1) else unsetenv(name);
    }
};

test "qwen4 D1+D3 GPU E2E: load-time BF16 -> Q4-G64 MTP SafeTensors + 1-CB chained speculative decode" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    // Save/restore env vars cleanly so default-OFF drafting invariant is untouched for other tests.
    var prev_depth_buf: [64:0]u8 = @splat(0);
    const has_prev_depth = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEPTH")) |p| blk_d: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_depth_buf.len);
        @memcpy(prev_depth_buf[0..n], s[0..n]);
        prev_depth_buf[n] = 0;
        break :blk_d true;
    } else false;
    defer {
        if (has_prev_depth) {
            _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", &prev_depth_buf, 1);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        }
    }
    var prev_q4_buf: [64:0]u8 = @splat(0);
    const has_prev_q4 = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_Q4")) |p| blk_q: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_q4_buf.len);
        @memcpy(prev_q4_buf[0..n], s[0..n]);
        prev_q4_buf[n] = 0;
        break :blk_q true;
    } else false;
    defer {
        if (has_prev_q4) {
            _ = setenv("MLX_SERVE_QWEN4_MTP_Q4", &prev_q4_buf, 1);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MTP_Q4");
        }
    }
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1);
    _ = setenv("MLX_SERVE_QWEN4_MTP_Q4", "1", 1);

    const dir = "/tmp/qwen4_test_mtp_q4_e2e";
    defer cwd.deleteTree(io, dir) catch {};
    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, 512, false, 0x6000);
    defer alloc.free(cfg_json);

    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
    var exec = try qwen4.metal_executor.MetalExecutor.init(
        alloc,
        dir,
        cfg,
        .hint8,
        256,
        64,
        1,
        2 * 1024 * 1024 * 1024,
        null,
        null,
    );
    defer exec.deinit();

    // 1. Verify D1 load-time BF16 -> Q4-G64 conversion & zero pending jobs
    try std.testing.expect(exec.weights.mtp != null);
    const mtp_w = exec.weights.mtp.?;
    try std.testing.expect(mtp_w.fc_emb == .q4_g64);
    try std.testing.expect(mtp_w.fc_hid == .q4_g64);
    try std.testing.expect(mtp_w.self_attn.joined_qkvi != null and mtp_w.self_attn.joined_qkvi.? == .q4_g64);
    try std.testing.expect(mtp_w.self_attn.q_proj == .q4_g64);
    try std.testing.expect(mtp_w.self_attn.o_proj == .q4_g64);
    try std.testing.expect(mtp_w.moe.shared_gate_up != null and mtp_w.moe.shared_gate_up.? == .q4_g64);
    try std.testing.expect(mtp_w.moe.shared_down == .q4_g64);
    try std.testing.expect(mtp_w.moe.experts == .q4_g64);
    try std.testing.expectEqual(@as(u32, 0), exec.weights.pending_mtp_q4_len);

    // 2. Run plain decode vs multi-round 1-CB chained greedy speculative decode (x2 repeatability!)
    const prompt = [_]u32{ 5, 19, 43, 87, 131, 211 };
    const late_before = qwen4.fc_dispatch.lateFcSpecializations();
    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;

    var plain_out: [10]u32 = undefined;
    {
        exec.resetSlotState(0);
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, null, &tel);
        var cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..512]);
        plain_out[0] = cur;
        for (1..plain_out.len) |i| {
            const one = [_]u32{cur};
            _ = try exec.runForwardStep(0, &one, .decode_batch, true, null, &tel);
            cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..512]);
            plain_out[i] = cur;
        }
    }

    var run_outs: [2][10]u32 = undefined;
    var run_drafts: [2][16]u32 = .{ @splat(9999), @splat(9999) };
    for (0..2) |ri| {
        exec.resetSlotState(0);
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, null, &tel);
        var cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..512]);
        run_outs[ri][0] = cur;
        var emitted: usize = 1;
        var d_pos: usize = 0;

        const qd_sess = try qwen4.spec_decode.QuickDraftSession.createMtp(
            alloc,
            @intCast(prompt.len),
            @intCast(run_outs[ri].len - emitted),
            cur,
            2,
        );
        defer qd_sess.destroy();

        while (emitted < run_outs[ri].len) {
            const rem = run_outs[ri].len - emitted;
            if (rem == 1) {
                const one = [_]u32{cur};
                _ = try exec.runForwardStep(0, &one, .decode_batch, true, null, &tel);
                cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..512]);
                run_outs[ri][emitted] = cur;
                emitted += 1;
                break;
            }
            const d_lim: u32 = @min(@as(u32, 2), @as(u32, @intCast(rem - 1)));
            var sep_d: [2]u32 = @splat(0);
            var sep_am: [3]u32 = @splat(0);
            const nd_sep = try exec.draftStep(0, cur, d_lim, &sep_d);
            _ = try exec.verifyLinearChain(0, cur, sep_d[0..nd_sep], null, &tel);
            for (0..1 + nd_sep) |vi| {
                sep_am[vi] = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, vi).?)))[0..512]);
            }

            var dbuf: [2]u32 = @splat(0);
            var target_am: [3]u32 = @splat(0);
            const ch_res = try exec.runGreedySpeculativeRound(0, cur, d_lim, &dbuf, &target_am, null, &tel);
            try std.testing.expectEqual(@as(u32, 1), ch_res.receipt.?.command_buffers);
            try std.testing.expectEqual(nd_sep, ch_res.n_draft);
            try std.testing.expectEqualSlices(u32, sep_d[0..nd_sep], dbuf[0..ch_res.n_draft]);
            try std.testing.expectEqualSlices(u32, sep_am[0 .. 1 + nd_sep], target_am[0 .. 1 + ch_res.n_draft]);

            for (0..ch_res.n_draft) |di| {
                if (d_pos < run_drafts[ri].len) {
                    run_drafts[ri][d_pos] = dbuf[di];
                    d_pos += 1;
                }
            }
            const packed_round = try qd_sess.packLinearRound(cur, dbuf[0..ch_res.n_draft]);
            const verdict = try qd_sess.verifyGreedy(&packed_round, target_am[0..packed_round.len], &.{}, rem);
            try exec.commitSpeculativeRound(0, verdict.accepted, packed_round.tokens_u32[0..verdict.k_commit], null, &tel);
            _ = try qd_sess.commitRound(packed_round.round, &verdict, ch_res.n_draft);
            for (0..verdict.emitted_len) |ei| {
                if (emitted < run_outs[ri].len) {
                    run_outs[ri][emitted] = verdict.emitted[ei];
                    emitted += 1;
                }
            }
            cur = verdict.bonus_token;
        }
    }

    try std.testing.expectEqualSlices(u32, &plain_out, &run_outs[0]);
    try std.testing.expectEqualSlices(u32, &run_outs[0], &run_outs[1]);
    try std.testing.expectEqualSlices(u32, &run_drafts[0], &run_drafts[1]);

    const rt_after = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    try std.testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
    try std.testing.expectEqual(rt_before, rt_after);
    std.debug.print("[qwen4 D1+D3 BF16->Q4-G64 MTP SafeTensors E2E] PASS: all Q4-G64, pending=0, 0-ULP vs plain & separate, 2x repeatable, cmd_bufs=1, late_fc=0, rt_jit=0!\n", .{});
}

test "qwen4 D2+V1 GPU parity: encodeHint8ToQ2WithPso + encodeQ2LmHeadGreedyArgmax (V=2048, K=2048, M=1,2,3,8,16,24,32 + NaN guard)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const vocab: u32 = 2048;
    const k_dim: u32 = 2048;
    const max_m: u32 = 32;
    const q2m = turbonax_nax_int8.q2_lm_head;
    const max_tgs: u32 = qwen4.step_kernels.Q2LmHeadPolicy.maxPass1Tgs(vocab);

    const wq = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(k_dim / 256), @intCast(vocab) }, .float32);
    const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
    const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 64) }, .float16);
    const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 64) }, .float16);
    const dummy_mask = try arena.allocTensor(&.{1}, .uint8);
    dummy_mask.hostSlice(u8).?[0] = 0;

    const x_all = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .bfloat16);
    const x_rot_f32_ref = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .float32);
    const x_rot_f16 = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .float16);
    const out_v = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_tgs), 4 }, .float32);
    const out_i = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_tgs), 4 }, .int32);
    const out_max = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_tgs) }, .float32);
    const out_sum = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_tgs) }, .float32);
    const top_lps = try arena.allocTensor(&.{@intCast(max_m)}, .float32);
    const part_val = try arena.allocTensor(&.{ @intCast(max_m), 64 }, .float32);
    const part_idx = try arena.allocTensor(&.{ @intCast(max_m), 64 }, .int32);
    const dst_ids = try arena.allocTensor(&.{@intCast(max_m)}, .int32);
    const nf_flag = try arena.allocTensor(&.{1}, .uint32);

    // Scratch for full-vocab HINT8 reference
    const ref_rot_bf16 = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .bfloat16);
    const ref_q_i8 = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .int8);
    const ref_s_f32 = try arena.allocTensor(&.{ @intCast(k_dim / 256), @intCast(max_m) }, .float32);
    const ref_logits_bf16 = try arena.allocTensor(&.{ @intCast(max_m), @intCast(vocab) }, .bfloat16);
    const ref_logits_f32 = try arena.allocTensor(&.{ @intCast(max_m), @intCast(vocab) }, .float32);

    fillBf16(x_all.hostSlice(u16).?, 0xD201_0001, 0.5);
    {
        var s: u64 = 0xD201_0002;
        for (wq.hostSlice(i8).?) |*v| {
            s = s *% 6364136223846793005 +% 1442695040888963407;
            v.* = @intCast(@as(i32, @intCast((s >> 58) & 63)) - 32);
        }
        for (ws.hostSlice(f32).?, 0..) |*v, i| {
            v.* = 0.004 + 0.0005 * @as(f32, @floatFromInt(i % 7));
        }
    }

    // Rotate x_all -> F32 first so we can plant distinct well-separated top-1 winners per row.
    const targets = [_]u32{
        17,  513,  1024, 1537, 2047, 88,   777,  1999,
        31,  259,  641,  912,  1180, 1411, 1690, 1888,
        45,  333,  589,  842,  1095, 1301, 1588, 1791,
        129, 419,  703,  977,  1234, 1492, 1744, 2011,
    };
    {
        var cb0 = try ctx.beginCommandBuffer(false);
        var enc0 = try cb0.beginCompute();
        _ = try @import("turbonax_quant").encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc0, .{
            .x = x_all,
            .x_rot = x_rot_f32_ref,
        });
        enc0.end();
        _ = try cb0.commitAndWait();

        const xr = x_rot_f32_ref.hostSlice(f32).?;
        const wqs = wq.hostSlice(i8).?;
        for (targets, 0..) |tok, r| {
            for (0..k_dim) |k| {
                wqs[@as(usize, tok) * k_dim + k] = if (xr[r * k_dim + k] >= 0.0) 96 else -96;
            }
        }
    }

    // Quantize HINT8 -> Q2-G64 once on GPU.
    {
        const pso_q = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2m.hint8_to_q2_bundle);
        var cbq = try ctx.beginCommandBuffer(false);
        var encq = try cbq.beginCompute();
        try q2m.encodeHint8ToQ2WithPso(&encq, pso_q, .{ .n_rows = vocab, .k_dim = k_dim }, wq, ws, wq_q2, ws_q2, wb_q2);
        encq.end();
        _ = try cbq.commitAndWait();
    }

    const q2_struct: qwen4.model_weights.LmHeadQ2 = .{
        .wq_q2 = wq_q2,
        .ws_q2 = ws_q2,
        .wb_q2 = wb_q2,
        .suppress_mask = dummy_mask,
        .vocab = vocab,
        .k_dim = k_dim,
    };
    const h8_lin: qwen4.model_weights.LinearTensor = .{ .hint8 = .{ .w_q = wq, .w_s = ws } };

    // Verify exact greedy argmax parity against full-vocab HINT8 lm_head for M = 1, 2, 3, 8, 16, 24, 32
    // across both `use_k32=false` (`lse0`) and `use_k32=true` (`lse1`), exercising GEMV, SmallM, and WideNax.
    for ([_]u32{ 1, 2, 3, 8, 16, 24, 32 }) |m| {
        const mi: i32 = @intCast(m);
        var xv = try qs.Tensor.initContiguous(x_all.mtlBuf(), x_all.byteOffset(), x_all.hostPtr(), &.{ mi, @intCast(k_dim) }, .bfloat16);
        xv.owner = x_all.owner;
        var dst_v = try qs.Tensor.initContiguous(dst_ids.mtlBuf(), dst_ids.byteOffset(), dst_ids.hostPtr(), &.{mi}, .int32);
        dst_v.owner = dst_ids.owner;
        var rl_bf16 = try qs.Tensor.initContiguous(ref_logits_bf16.mtlBuf(), ref_logits_bf16.byteOffset(), ref_logits_bf16.hostPtr(), &.{ mi, @intCast(vocab) }, .bfloat16);
        rl_bf16.owner = ref_logits_bf16.owner;
        var rl_f32 = try qs.Tensor.initContiguous(ref_logits_f32.mtlBuf(), ref_logits_f32.byteOffset(), ref_logits_f32.hostPtr(), &.{ mi, @intCast(vocab) }, .float32);
        rl_f32.owner = ref_logits_f32.owner;
        var r_rot = try qs.Tensor.initContiguous(ref_rot_bf16.mtlBuf(), ref_rot_bf16.byteOffset(), ref_rot_bf16.hostPtr(), &.{ mi, @intCast(k_dim) }, .bfloat16);
        r_rot.owner = ref_rot_bf16.owner;
        var r_q = try qs.Tensor.initContiguous(ref_q_i8.mtlBuf(), ref_q_i8.byteOffset(), ref_q_i8.hostPtr(), &.{ mi, @intCast(k_dim) }, .int8);
        r_q.owner = ref_q_i8.owner;
        var r_s = try qs.Tensor.initContiguous(ref_s_f32.mtlBuf(), ref_s_f32.byteOffset(), ref_s_f32.hostPtr(), &.{ @intCast(k_dim / 256), mi }, .float32);
        r_s.owner = ref_s_f32.owner;

        for ([_]bool{ false, true }) |use_k32| {
            @memset(dst_ids.hostSlice(i32).?, -1);
            nf_flag.hostSlice(u32).?[0] = 0;

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            // Full-vocab HINT8 reference
            var ac: qwen4.linear_dispatch.ActCache = .{};
            try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, xv, h8_lin, rl_bf16, &ac, .{
                .rot_bf16 = r_rot,
                .quant_i8 = r_q,
                .quant_s = r_s,
            });
            enc.memoryBarrierBuffers();
            try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, rl_bf16, rl_f32);
            enc.memoryBarrierBuffers();
            // Q2-G64 + HINT8 rerank + concurrent Stage-1 finite guard
            try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmaxWithK(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                &enc,
                xv,
                h8_lin.hint8,
                q2_struct,
                dst_v,
                nf_flag,
                .{
                    .x_rot_f16 = x_rot_f16,
                    .out_v = out_v,
                    .out_i = out_i,
                    .out_max = if (use_k32) out_max else null,
                    .out_sum = if (use_k32) out_sum else null,
                    .top_lps = if (use_k32) top_lps else null,
                    .part_val = part_val,
                    .part_idx = part_idx,
                },
                use_k32,
            );
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
            const rl_s = rl_f32.hostSlice(f32).?;
            const got_s = dst_ids.hostSlice(i32).?;
            for (0..m) |r| {
                const ref_id = argmaxF32Slice(rl_s[r * vocab .. (r + 1) * vocab]);
                try std.testing.expectEqual(targets[r], ref_id);
                try std.testing.expectEqual(@as(i32, @intCast(ref_id)), got_s[r]);
            }
        }
    }

    // NaN injection guard check for GEMV (`M=1`), NAX Small-M (`M=8`), and Wide-NAX (`M=24`).
    for ([_]u32{ 1, 8, 24 }) |m| {
        const mi: i32 = @intCast(m);
        const xs = x_all.hostSlice(u16).?;
        const saved = xs[(m - 1) * k_dim + 7];
        xs[(m - 1) * k_dim + 7] = 0x7FC0; // BF16 qNaN
        defer xs[(m - 1) * k_dim + 7] = saved;

        var xv = try qs.Tensor.initContiguous(x_all.mtlBuf(), x_all.byteOffset(), x_all.hostPtr(), &.{ mi, @intCast(k_dim) }, .bfloat16);
        xv.owner = x_all.owner;
        var dst_v = try qs.Tensor.initContiguous(dst_ids.mtlBuf(), dst_ids.byteOffset(), dst_ids.hostPtr(), &.{mi}, .int32);
        dst_v.owner = dst_ids.owner;
        nf_flag.hostSlice(u32).?[0] = 0;

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmax(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            xv,
            h8_lin.hint8,
            q2_struct,
            dst_v,
            nf_flag,
            .{
                .x_rot_f16 = x_rot_f16,
                .out_v = out_v,
                .out_i = out_i,
                .out_max = out_max,
                .out_sum = out_sum,
                .top_lps = top_lps,
                .part_val = part_val,
                .part_idx = part_idx,
            },
        );
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(@as(u32, 1), nf_flag.hostSlice(u32).?[0]);
    }
    std.debug.print("[qwen4 D2+V1 Q2-G64 LM-Head GPU parity] PASS: V=2048 K=2048 M=1/2/3/8/16/24/32 (lse0 & lse1) 100% exact argmax + NaN guard (GEMV, SmallM, WideNax)\n", .{});
}

test "qwen4 #515 GPU parity: BF16-input Q2 Pass-2 rerank matches full BF16 HINT8 LM head 0-ULP (ties, close-margin FP16-mutant kill, FC prewarm, concurrent Wave-2 rot)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const vocab: u32 = 2048;
    const k_dim: u32 = 2048;
    const max_m: u32 = 32;
    const q2m = turbonax_nax_int8.q2_lm_head;
    const max_tgs: u32 = qwen4.step_kernels.Q2LmHeadPolicy.maxPass1Tgs(vocab);

    const wq = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(k_dim / 256), @intCast(vocab) }, .float32);
    const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
    const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 64) }, .float16);
    const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 64) }, .float16);
    const dummy_mask = try arena.allocTensor(&.{1}, .uint8);
    dummy_mask.hostSlice(u8).?[0] = 0;

    const x_all = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .bfloat16);
    const x_rot_bf16_ref = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .bfloat16);
    const x_rot_f16_ref = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .float16);
    const x_rot_f16_tmp = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .float16);
    const x_rot_bf16_tmp = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .bfloat16);

    const out_v = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_tgs), 4 }, .float32);
    const out_i = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_tgs), 4 }, .int32);
    const out_max = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_tgs) }, .float32);
    const out_sum = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_tgs) }, .float32);
    const top_ids_bf16 = try arena.allocTensor(&.{ @intCast(max_m), 32 }, .int32);
    const top_lps_bf16 = try arena.allocTensor(&.{ @intCast(max_m), 32 }, .float32);
    const top_ids_f16 = try arena.allocTensor(&.{ @intCast(max_m), 32 }, .int32);
    const top_lps_f16 = try arena.allocTensor(&.{ @intCast(max_m), 32 }, .float32);
    const top_ids_k16 = try arena.allocTensor(&.{@intCast(max_m)}, .int32);
    const top_lps_k1 = try arena.allocTensor(&.{@intCast(max_m)}, .float32);
    const part_val = try arena.allocTensor(&.{ @intCast(max_m), 64 }, .float32);
    const part_idx = try arena.allocTensor(&.{ @intCast(max_m), 64 }, .int32);
    const nf_flag = try arena.allocTensor(&.{1}, .uint32);

    const ref_rot_bf16 = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .bfloat16);
    const ref_q_i8 = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .int8);
    const ref_s_f32 = try arena.allocTensor(&.{ @intCast(k_dim / 256), @intCast(max_m) }, .float32);
    const ref_logits_bf16 = try arena.allocTensor(&.{ @intCast(max_m), @intCast(vocab) }, .bfloat16);
    const ref_logits_f32 = try arena.allocTensor(&.{ @intCast(max_m), @intCast(vocab) }, .float32);

    fillBf16(x_all.hostSlice(u16).?, 0x5150_0001, 0.75);
    {
        var s: u64 = 0x5150_0002;
        for (wq.hostSlice(i8).?) |*v| {
            s = s *% 6364136223846793005 +% 1442695040888963407;
            v.* = @intCast(@as(i32, @intCast((s >> 58) & 63)) - 32);
        }
        for (ws.hostSlice(f32).?, 0..) |*v, i| {
            v.* = 0.004 + 0.0005 * @as(f32, @floatFromInt(i % 7));
        }
    }

    // 1. Compute reference rotated activations in both BF16 (full LM head) and FP16 (old Q2 rerank).
    {
        var cb0 = try ctx.beginCommandBuffer(false);
        var enc0 = try cb0.beginComputeConcurrent();
        _ = try @import("turbonax_quant").encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc0, .{
            .x = x_all,
            .x_rot = x_rot_bf16_ref,
        });
        _ = try @import("turbonax_quant").encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc0, .{
            .x = x_all,
            .x_rot = x_rot_f16_ref,
        });
        enc0.end();
        _ = try cb0.commitAndWait();
    }

    // 2. Plant per-row adversarial candidates in `wq`/`ws`:
    //    - Every row gets a distinct 32-candidate set `[r * 64 .. r * 64 + 32)`.
    //    - On rows `r % 2 == 0`: exact BF16 tie between `id_lo` and `id_hi` (`id_lo < id_hi`) at
    //      different positions in the 32-candidate list -> lowest ID must win.
    //    - On rows `r % 2 == 1`: close-margin FP16-vs-BF16 flip pair `(id_a, id_b)` where
    //      `score_bf16(id_a) > score_bf16(id_b)` (so full BF16 LM head & BF16 rerank pick `id_a`),
    //      while `score_f16(id_a) < score_f16(id_b)` (so old FP16 rerank picks `id_b`).
    const xr_bf = x_rot_bf16_ref.hostSlice(u16).?;
    const xr_f16 = x_rot_f16_ref.hostSlice(u16).?;
    const wqs = wq.hostSlice(i8).?;
    const wss = ws.hostSlice(f32).?;
    const nb: usize = k_dim / 256;
    var planted_flip_rows: u32 = 0;
    for (0..max_m) |r| {
        const base: usize = r * 64;
        if ((r & 1) == 0) {
            // Exact BF16 tie: clone `base + 5` (higher ID) into `base + 2` (lower ID) with strong score.
            const id_lo = base + 2;
            const id_hi = base + 21;
            for (0..k_dim) |k| {
                const xb = bf16ToF32(xr_bf[r * k_dim + k]);
                const wv: i8 = if (xb >= 0.0) 88 else -88;
                wqs[id_lo * k_dim + k] = wv;
                wqs[id_hi * k_dim + k] = wv;
            }
            for (0..nb) |blk| {
                wss[blk * vocab + id_lo] = 0.01;
                wss[blk * vocab + id_hi] = 0.01;
            }
        } else {
            // Close-margin FP16-vs-BF16 flip pair `(id_a, id_b)`:
            // `id_a` aligns with `(x_bf16 - x_f16)` so `S_bf > S_f16`, and `id_b` uses a single
            // non-zero weight with scale chosen right at `0.5 * (S_bf + S_f16)`.
            const id_a = base + 3;
            const id_b = base + 19;
            var s_bf: f64 = 0.0;
            var s_f16: f64 = 0.0;
            const scale_a: f32 = 1.0 / 4.0;
            for (0..nb) |blk| wss[blk * vocab + id_a] = scale_a;
            for (0..k_dim) |k| {
                const xb: f32 = bf16ToF32(xr_bf[r * k_dim + k]);
                const xh: f32 = @floatCast(@as(f16, @bitCast(xr_f16[r * k_dim + k])));
                // Block 0 supplies a large positive baseline so `(id_a, id_b)` cleanly beat
                // background noise; blocks 1..7 align with `(x_bf16 - x_f16)` so `s_bf > s_f16`.
                const wv: i8 = if (k < 256)
                    (if (xb >= 0.0) 96 else -96)
                else
                    (if (xb > xh) 96 else if (xb < xh) -96 else 0);
                wqs[id_a * k_dim + k] = wv;
                s_bf += @as(f64, xb) * @as(f64, @floatFromInt(wv)) * @as(f64, scale_a);
                s_f16 += @as(f64, xh) * @as(f64, @floatFromInt(wv)) * @as(f64, scale_a);
            }
            // Pick one block-0 element with large magnitude and smallest relative BF16/FP16 diff.
            var best_k: usize = 0;
            var best_mag: f32 = 0.0;
            for (0..256) |k| {
                const xb = bf16ToF32(xr_bf[r * k_dim + k]);
                if (@abs(xb) > best_mag) {
                    best_mag = @abs(xb);
                    best_k = k;
                }
            }
            @memset(wqs[id_b * k_dim .. (id_b + 1) * k_dim], 0);
            for (0..nb) |blk| wss[blk * vocab + id_b] = 0.0;
            const xb0 = bf16ToF32(xr_bf[r * k_dim + best_k]);
            const xh0: f32 = @floatCast(@as(f16, @bitCast(xr_f16[r * k_dim + best_k])));
            const mid: f64 = 0.5 * (s_bf + s_f16);
            wqs[id_b * k_dim + best_k] = 1;
            const sb: f32 = @floatCast(mid / @as(f64, xb0));
            wss[0 * vocab + id_b] = sb;
            // Verify our planted flip really separates BF16 vs FP16 scores cleanly.
            const b_bf: f64 = @as(f64, xb0) * @as(f64, sb);
            const b_f16: f64 = @as(f64, xh0) * @as(f64, sb);
            if (s_bf > b_bf + 1e-2 and s_f16 + 1e-2 < b_f16) planted_flip_rows += 1;
        }
    }
    try std.testing.expectEqual(@as(u32, max_m / 2), planted_flip_rows);

    // 3. Full-vocab BF16 HINT8 LM head reference (exact served `NaxInt8GemvCore` BF16 path).
    const h8_lin: qwen4.model_weights.LinearTensor = .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        var ac: qwen4.linear_dispatch.ActCache = .{};
        try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x_all, h8_lin, ref_logits_bf16, &ac, .{
            .rot_bf16 = ref_rot_bf16,
            .quant_i8 = ref_q_i8,
            .quant_s = ref_s_f32,
            .force_hint8_gemv_chunked = true,
        });
        enc.memoryBarrierBuffers();
        try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, ref_logits_bf16, ref_logits_f32);
        enc.end();
        _ = try cb.commitAndWait();
    }
    // Sanity: reference rotated input matches `x_rot_bf16_ref` 0-ULP.
    try std.testing.expectEqualSlices(u16, xr_bf, ref_rot_bf16.hostSlice(u16).?);

    // 4. Direct Pass-2 rerank proof (`Q2Top32RerankBlkCore` BF16 vs full BF16 HINT8 LM head):
    //    Inject the 32 candidates per row directly into `(out_v, out_i)` across `num_tgs = 16`
    //    (`MIN_NUM_TGS`), verify BOTH runtime (`!is_prewarmed`) and FC-prewarmed (`is_prewarmed`,
    //    `late_fc_delta == 0`) for `lse` (`topk=32` full sorted ranking!) and `nolse_k16` (`topk=1`).
    const num_tgs_direct: u32 = q2m.numTgsForGemv(vocab); // 2048 / 128 = 16
    const ov_s = out_v.hostSlice(f32).?;
    const oi_s = out_i.hostSlice(i32).?;
    const om_s = out_max.hostSlice(f32).?;
    const os_s = out_sum.hostSlice(f32).?;
    @memset(ov_s, -std.math.inf(f32));
    @memset(oi_s, @intCast(vocab));
    @memset(om_s, 0.0);
    @memset(os_s, 1.0);
    for (0..max_m) |r| {
        const base: i32 = @intCast(r * 64);
        const row_off = r * num_tgs_direct * 4;
        // Put 32 distinct candidates across 8 TGs (4 per TG) with descending synthetic Pass-1 scores
        // so Pass-2 selects all 32 (and top-16 for `nolse_k16`, placing tie/flip pairs inside top-16).
        for (0..32) |c| {
            // Reorder so indices 2, 3, 19, 21 sit in the first 16 slots as well as all 32.
            const tok: i32 = switch (c) {
                0 => base + 21, // higher tie ID placed FIRST in Pass-1 order (tests tie-break!)
                1 => base + 2,
                2 => base + 19, // FP16 winner placed FIRST
                3 => base + 3,  // BF16 winner placed SECOND
                else => blk: {
                    var cand: i32 = base + @as(i32, @intCast(c));
                    if (cand == base + 2 or cand == base + 3 or cand == base + 19 or cand == base + 21) {
                        cand = base + 32 + @as(i32, @intCast(c));
                    }
                    break :blk cand;
                },
            };
            ov_s[row_off + c] = 100.0 - @as(f32, @floatFromInt(c)) * 0.25;
            oi_s[row_off + c] = tok;
        }
    }

    const rerank_spec_32: q2m.Q2RerankBlkSpec = .{
        .m_rows = max_m,
        .k_dim = k_dim,
        .n_tot = vocab,
        .vocab = vocab,
        .num_tgs = num_tgs_direct,
        .topk = 32,
        .need_lse = true,
    };
    const rerank_key_32: q2m.Q2RerankBlkFcKey = .{
        .vocab = vocab,
        .num_tgs = num_tgs_direct,
        .n_tot = vocab,
        .k_dim = k_dim,
        .topk = 32,
    };
    _ = try q2m.prewarmQ2RerankBlkLseFc(ctx.dev, &ctx.pipelines, .bfloat16, rerank_key_32);
    _ = try q2m.prewarmQ2RerankBlkLseFc(ctx.dev, &ctx.pipelines, .float16, rerank_key_32);

    const ov_dir = try qs.Tensor.initContiguous(out_v.mtlBuf(), out_v.byteOffset(), out_v.hostPtr(), &.{ @intCast(max_m), @intCast(num_tgs_direct), 4 }, .float32);
    const oi_dir = try qs.Tensor.initContiguous(out_i.mtlBuf(), out_i.byteOffset(), out_i.hostPtr(), &.{ @intCast(max_m), @intCast(num_tgs_direct), 4 }, .int32);
    const om_dir = try qs.Tensor.initContiguous(out_max.mtlBuf(), out_max.byteOffset(), out_max.hostPtr(), &.{ @intCast(max_m), @intCast(num_tgs_direct) }, .float32);
    const os_dir = try qs.Tensor.initContiguous(out_sum.mtlBuf(), out_sum.byteOffset(), out_sum.hostPtr(), &.{ @intCast(max_m), @intCast(num_tgs_direct) }, .float32);

    for ([_]bool{ false, true }) |is_prewarmed| {
        @memset(top_ids_bf16.hostSlice(i32).?, -1);
        @memset(top_ids_f16.hostSlice(i32).?, -1);
        @memset(top_ids_k16.hostSlice(i32).?, -1);
        const late_before = qwen4.fc_dispatch.lateFcSpecializations();
        const fc_cache = qwen4.fc_dispatch.FcCache.fromOwner(&ctx.pipelines, is_prewarmed);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        try qwen4.fc_dispatch.encodeQ2RerankBlkLse(
            ctx.dev,
            fc_cache,
            &enc,
            rerank_spec_32,
            x_rot_bf16_ref,
            wq,
            ws,
            ov_dir,
            oi_dir,
            om_dir,
            os_dir,
            top_ids_bf16,
            top_lps_bf16,
        );
        try qwen4.fc_dispatch.encodeQ2RerankBlkLse(
            ctx.dev,
            fc_cache,
            &enc,
            rerank_spec_32,
            x_rot_f16_ref,
            wq,
            ws,
            ov_dir,
            oi_dir,
            om_dir,
            os_dir,
            top_ids_f16,
            top_lps_f16,
        );
        // Also verify `nolse_k16` BF16 rerank bundle.
        const k16_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, try q2m.q2RerankBlkBundleFor(false, .bfloat16));
        try q2m.encodeQ2RerankBlkWithPso(
            &enc,
            k16_pso,
            .{
                .m_rows = max_m,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs_direct,
                .topk = 1,
                .need_lse = false,
            },
            x_rot_bf16_ref,
            wq,
            ws,
            ov_dir,
            oi_dir,
            null,
            null,
            top_ids_k16,
            null,
        );
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());

        const rl_f32 = ref_logits_f32.hostSlice(f32).?;
        const got_bf = top_ids_bf16.hostSlice(i32).?;
        const got_f16 = top_ids_f16.hostSlice(i32).?;
        const got_k16 = top_ids_k16.hostSlice(i32).?;
        var f16_mismatches_on_flip_rows: u32 = 0;

        for (0..max_m) |r| {
            // Sort the 32 candidates by exact full-LM-head BF16 logit descending, tie-break lowest ID.
            var cands: [32]i32 = undefined;
            for (0..32) |c| cands[c] = oi_s[r * num_tgs_direct * 4 + c];
            const row_logits = rl_f32[r * vocab .. (r + 1) * vocab];
            for (0..32) |i| {
                var best = i;
                for (i + 1..32) |j| {
                    const vi = row_logits[@intCast(cands[best])];
                    const vj = row_logits[@intCast(cands[j])];
                    if (vj > vi or (vj == vi and cands[j] < cands[best])) best = j;
                }
                const tmp = cands[i];
                cands[i] = cands[best];
                cands[best] = tmp;
            }
            // BF16 Pass-2 rerank MUST match all 32 sorted positions 0-ULP!
            for (0..32) |rank| {
                try std.testing.expectEqual(cands[rank], got_bf[r * 32 + rank]);
            }
            // `nolse_k16` BF16 rerank (top-16 pool) MUST match top-1 of first 16 candidates.
            var best16_id: i32 = oi_s[r * num_tgs_direct * 4];
            var best16_v: f32 = row_logits[@intCast(best16_id)];
            for (1..16) |c| {
                const cid = oi_s[r * num_tgs_direct * 4 + c];
                const cv = row_logits[@intCast(cid)];
                if (cv > best16_v or (cv == best16_v and cid < best16_id)) {
                    best16_v = cv;
                    best16_id = cid;
                }
            }
            try std.testing.expectEqual(best16_id, got_k16[r]);

            // Tie rows: lowest ID `r * 64 + 2` MUST beat `r * 64 + 21`.
            if ((r & 1) == 0) {
                try std.testing.expectEqual(@as(i32, @intCast(r * 64 + 2)), got_bf[r * 32]);
            } else {
                // Close-margin flip rows: BF16 picks `id_a` (`r*64+3`), old FP16 mutant picks `id_b` (`r*64+19`).
                try std.testing.expectEqual(@as(i32, @intCast(r * 64 + 3)), got_bf[r * 32]);
                if (got_f16[r * 32] != cands[0]) f16_mismatches_on_flip_rows += 1;
            }
        }
        // Mutant kill: old FP16-input rerank MUST fail on planted close-margin rows (measured 13/16).
        try std.testing.expect(f16_mismatches_on_flip_rows >= max_m / 4);
        if (is_prewarmed) {
            std.debug.print("[qwen4 #515 BF16 Q2 rerank GPU parity] PASS (prewarmed): 32/32 rows exact top-32 order (ties + {d}/{d} FP16-mutant kills + nolse_k16 + FC late=0)\n", .{ f16_mismatches_on_flip_rows, max_m / 2 });
        }
    }

    // 5. End-to-end `encodeQ2LmHeadGreedyArgmaxWithK` with `.x_rot_bf16` (concurrent Wave-2 rot)
    //    at M = 1, 8, 16, 24, 32 (covering GEMV, SmallM, WideNax) + `late_fc == 0`.
    {
        const pso_q = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2m.hint8_to_q2_bundle);
        var cbq = try ctx.beginCommandBuffer(false);
        var encq = try cbq.beginCompute();
        try q2m.encodeHint8ToQ2WithPso(&encq, pso_q, .{ .n_rows = vocab, .k_dim = k_dim }, wq, ws, wq_q2, ws_q2, wb_q2);
        encq.end();
        _ = try cbq.commitAndWait();
    }
    const q2_struct: qwen4.model_weights.LmHeadQ2 = .{
        .wq_q2 = wq_q2,
        .ws_q2 = ws_q2,
        .wb_q2 = wb_q2,
        .suppress_mask = dummy_mask,
        .vocab = vocab,
        .k_dim = k_dim,
    };
    for ([_]q2m.Q2Pass1Kernel{ .gemv_bm1, .nax_smallm, .wide_nax }) |pk| {
        const nt = q2m.numTgsForPass1Kernel(pk, vocab);
        _ = try q2m.prewarmQ2RerankBlkLseFc(ctx.dev, &ctx.pipelines, .bfloat16, .{
            .vocab = vocab,
            .num_tgs = nt,
            .n_tot = vocab,
            .k_dim = k_dim,
            .topk = 1,
        });
    }
    for ([_]u32{ 1, 8, 16, 24, 32 }) |m| {
        const mi: i32 = @intCast(m);
        var xv = try qs.Tensor.initContiguous(x_all.mtlBuf(), x_all.byteOffset(), x_all.hostPtr(), &.{ mi, @intCast(k_dim) }, .bfloat16);
        xv.owner = x_all.owner;
        var dst_v = try qs.Tensor.initContiguous(top_ids_k16.mtlBuf(), top_ids_k16.byteOffset(), top_ids_k16.hostPtr(), &.{mi}, .int32);
        dst_v.owner = top_ids_k16.owner;
        @memset(x_rot_bf16_tmp.hostSlice(u16).?, 0xDEAD);
        @memset(top_ids_k16.hostSlice(i32).?, -1);
        nf_flag.hostSlice(u32).?[0] = 0;

        const late_before = qwen4.fc_dispatch.lateFcSpecializations();
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmaxWithK(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc,
            xv,
            h8_lin,
            q2_struct,
            dst_v,
            nf_flag,
            .{
                .x_rot_f16 = x_rot_f16_tmp,
                .x_rot_bf16 = x_rot_bf16_tmp,
                .out_v = out_v,
                .out_i = out_i,
                .out_max = out_max,
                .out_sum = out_sum,
                .top_lps = top_lps_k1,
                .part_val = part_val,
                .part_idx = part_idx,
            },
            true,
        );
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        // Concurrent Wave-2 `x_rot_bf16` MUST equal standalone `x_rot_bf16_ref` 0-ULP (no double rounding, no race).
        try std.testing.expectEqualSlices(
            u16,
            xr_bf[0 .. @as(usize, m) * k_dim],
            x_rot_bf16_tmp.hostSlice(u16).?[0 .. @as(usize, m) * k_dim],
        );
        // End-to-end BF16 Q2 rerank MUST match the full-vocab BF16 HINT8 LM head argmax on every row
        // (and on row `r` verify exact argmax against `ref_logits_f32[r * vocab .. (r + 1) * vocab]`).
        const rl_f32_all = ref_logits_f32.hostSlice(f32).?;
        const got_e2e = top_ids_k16.hostSlice(i32).?;
        for (0..m) |r| {
            const full_ref_id: i32 = @intCast(argmaxF32Slice(rl_f32_all[r * vocab .. (r + 1) * vocab]));
            try std.testing.expectEqual(full_ref_id, got_e2e[r]);
        }
    }

    // 5b. Red-first end-to-end mutant check (C2): running `encodeQ2LmHeadGreedyArgmaxWithK` with
    //     `.x_rot_bf16 = null` (the old FP16 Pass-2 path) across `M = 32` (which includes planted
    //     close-margin rows 16..31) MUST disagree with the full-vocab BF16 HINT8 LM head argmax!
    {
        const m_mut: u32 = max_m;
        const mi: i32 = @intCast(m_mut);
        const nt_wide = q2m.numTgsForPass1Kernel(.wide_nax, vocab);
        _ = try q2m.prewarmQ2RerankBlkLseFc(ctx.dev, &ctx.pipelines, .float16, .{
            .vocab = vocab,
            .num_tgs = nt_wide,
            .n_tot = vocab,
            .k_dim = k_dim,
            .topk = 1,
        });
        var xv = try qs.Tensor.initContiguous(x_all.mtlBuf(), x_all.byteOffset(), x_all.hostPtr(), &.{ mi, @intCast(k_dim) }, .bfloat16);
        xv.owner = x_all.owner;
        var dst_v = try qs.Tensor.initContiguous(top_ids_k16.mtlBuf(), top_ids_k16.byteOffset(), top_ids_k16.hostPtr(), &.{mi}, .int32);
        dst_v.owner = top_ids_k16.owner;
        @memset(top_ids_k16.hostSlice(i32).?, -1);
        nf_flag.hostSlice(u32).?[0] = 0;

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmaxWithK(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc,
            xv,
            h8_lin,
            q2_struct,
            dst_v,
            nf_flag,
            .{
                .x_rot_f16 = x_rot_f16_tmp,
                .x_rot_bf16 = null,
                .out_v = out_v,
                .out_i = out_i,
                .out_max = out_max,
                .out_sum = out_sum,
                .top_lps = top_lps_k1,
                .part_val = part_val,
                .part_idx = part_idx,
            },
            true,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const rl_f32_all = ref_logits_f32.hostSlice(f32).?;
        const got_fp16 = top_ids_k16.hostSlice(i32).?;
        var e2e_fp16_mismatches: usize = 0;
        for (0..m_mut) |r| {
            const full_ref_id: i32 = @intCast(argmaxF32Slice(rl_f32_all[r * vocab .. (r + 1) * vocab]));
            if (got_fp16[r] != full_ref_id) e2e_fp16_mismatches += 1;
        }
        try std.testing.expect(e2e_fp16_mismatches >= max_m / 4);
        std.debug.print("[qwen4 #515 BF16 Q2 rerank GPU parity] PASS: end-to-end M=1/8/16/24/32 exact full-vocab argmax + concurrent Wave-2 rot 0-ULP + FC late=0 + e2e FP16 mutant killed ({d}/{d} rows flipped)\n", .{ e2e_fp16_mismatches, m_mut });
    }

    // 5c. Wide-128 regime (`wide_nax_m128_bn64`, BN=64, M=65 and M=128 — active under the M5 Ultra
    //     `group_rows=128` recipe): verify BF16 Pass-2 rerank matches full BF16 LM head 100%,
    //     concurrent Wave-2 `x_rot_bf16` matches 0-ULP, `late_fc == 0`, and FP16 mutant still flips.
    {
        const max_m128: u32 = 128;
        const nt_m128 = q2m.numTgsForPass1Kernel(.wide_nax_m128_bn64, vocab);
        try std.testing.expectEqual(q2m.numTgsForPass1Kernel(.nax_smallm, vocab), nt_m128);
        const x_128 = try arena.allocTensor(&.{ @intCast(max_m128), @intCast(k_dim) }, .bfloat16);
        const x_rot_f16_128 = try arena.allocTensor(&.{ @intCast(max_m128), @intCast(k_dim) }, .float16);
        const x_rot_bf16_128 = try arena.allocTensor(&.{ @intCast(max_m128), @intCast(k_dim) }, .bfloat16);
        const out_v_128 = try arena.allocTensor(&.{ @intCast(max_m128), @intCast(max_tgs), 4 }, .float32);
        const out_i_128 = try arena.allocTensor(&.{ @intCast(max_m128), @intCast(max_tgs), 4 }, .int32);
        const out_max_128 = try arena.allocTensor(&.{ @intCast(max_m128), @intCast(max_tgs) }, .float32);
        const out_sum_128 = try arena.allocTensor(&.{ @intCast(max_m128), @intCast(max_tgs) }, .float32);
        const top_ids_128 = try arena.allocTensor(&.{@intCast(max_m128)}, .int32);
        const top_lps_128 = try arena.allocTensor(&.{@intCast(max_m128)}, .float32);
        const part_val_128 = try arena.allocTensor(&.{ @intCast(max_m128), 64 }, .float32);
        const part_idx_128 = try arena.allocTensor(&.{ @intCast(max_m128), 64 }, .int32);

        const x_src = x_all.hostSlice(u16).?;
        const x_dst = x_128.hostSlice(u16).?;
        for (0..max_m128) |r| {
            const src_r = r % max_m;
            @memcpy(x_dst[r * k_dim .. (r + 1) * k_dim], x_src[src_r * k_dim .. (src_r + 1) * k_dim]);
        }

        const rl_f32_all = ref_logits_f32.hostSlice(f32).?;
        for ([_]u32{ 65, 128 }) |m| {
            try std.testing.expectEqual(
                q2m.Q2Pass1Kernel.wide_nax_m128_bn64,
                qwen4.step_kernels.Q2LmHeadPolicy.selectPass1Kernel(.hint, m, k_dim, true).?,
            );
            const mi: i32 = @intCast(m);
            var xv = try qs.Tensor.initContiguous(x_128.mtlBuf(), x_128.byteOffset(), x_128.hostPtr(), &.{ mi, @intCast(k_dim) }, .bfloat16);
            xv.owner = x_128.owner;
            var dst_v = try qs.Tensor.initContiguous(top_ids_128.mtlBuf(), top_ids_128.byteOffset(), top_ids_128.hostPtr(), &.{mi}, .int32);
            dst_v.owner = top_ids_128.owner;
            @memset(x_rot_bf16_128.hostSlice(u16).?, 0xDEAD);
            @memset(top_ids_128.hostSlice(i32).?, -1);
            nf_flag.hostSlice(u32).?[0] = 0;

            const late_before = qwen4.fc_dispatch.lateFcSpecializations();
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmaxWithK(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
                &enc,
                xv,
                h8_lin,
                q2_struct,
                dst_v,
                nf_flag,
                .{
                    .x_rot_f16 = x_rot_f16_128,
                    .x_rot_bf16 = x_rot_bf16_128,
                    .out_v = out_v_128,
                    .out_i = out_i_128,
                    .out_max = out_max_128,
                    .out_sum = out_sum_128,
                    .top_lps = top_lps_128,
                    .part_val = part_val_128,
                    .part_idx = part_idx_128,
                },
                true,
            );
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
            try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
            const got_rot = x_rot_bf16_128.hostSlice(u16).?;
            const got_ids = top_ids_128.hostSlice(i32).?;
            for (0..m) |r| {
                const src_r = r % max_m;
                try std.testing.expectEqualSlices(
                    u16,
                    xr_bf[src_r * k_dim .. (src_r + 1) * k_dim],
                    got_rot[r * k_dim .. (r + 1) * k_dim],
                );
                const full_ref_id: i32 = @intCast(argmaxF32Slice(rl_f32_all[src_r * vocab .. (src_r + 1) * vocab]));
                try std.testing.expectEqual(full_ref_id, got_ids[r]);
            }
        }

        // Red-first FP16 mutant at M=128 (`wide_nax_m128_bn64` + `x_rot_bf16 = null`).
        _ = try q2m.prewarmQ2RerankBlkLseFc(ctx.dev, &ctx.pipelines, .float16, .{
            .vocab = vocab,
            .num_tgs = nt_m128,
            .n_tot = vocab,
            .k_dim = k_dim,
            .topk = 1,
        });
        @memset(top_ids_128.hostSlice(i32).?, -1);
        nf_flag.hostSlice(u32).?[0] = 0;
        var cb_mut = try ctx.beginCommandBuffer(false);
        var enc_mut = try cb_mut.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmaxWithK(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc_mut,
            x_128,
            h8_lin,
            q2_struct,
            top_ids_128,
            nf_flag,
            .{
                .x_rot_f16 = x_rot_f16_128,
                .x_rot_bf16 = null,
                .out_v = out_v_128,
                .out_i = out_i_128,
                .out_max = out_max_128,
                .out_sum = out_sum_128,
                .top_lps = top_lps_128,
                .part_val = part_val_128,
                .part_idx = part_idx_128,
            },
            true,
        );
        enc_mut.end();
        _ = try cb_mut.commitAndWait();
        const got_fp16_128 = top_ids_128.hostSlice(i32).?;
        var m128_fp16_flips: usize = 0;
        for (0..max_m128) |r| {
            const src_r = r % max_m;
            const full_ref_id: i32 = @intCast(argmaxF32Slice(rl_f32_all[src_r * vocab .. (src_r + 1) * vocab]));
            if (got_fp16_128[r] != full_ref_id) m128_fp16_flips += 1;
        }
        try std.testing.expect(m128_fp16_flips >= max_m128 / 4);
        std.debug.print("[qwen4 #515 BF16 Q2 rerank GPU parity] PASS (wide_nax_m128_bn64): M=65/128 exact full-vocab argmax + Wave-2 rot 0-ULP + FC late=0 + FP16 mutant killed ({d}/{d} rows flipped)\n", .{ m128_fp16_flips, max_m128 });
    }

    // 6. C3: Direct 0-ULP parity for ALL THREE packed-trunk HINTv2 LM-head formats
    //    (`.hint4v2_s16d16`, `.hint5v2_s16d16`, `.hint6v2_s16d16`): BF16-input
    //    `encodeQ2RerankBlkHintV2LseFc` MUST match full BF16 `encodeHintGemv` 0-ULP across
    //    all 32x32 candidate ranks (`late_fc == 0`).
    for ([_]struct { fmt: turbonax_nax_int8.HintPromptFormat, bits: u32 }{
        .{ .fmt = .hint4v2_s16d16, .bits = 4 },
        .{ .fmt = .hint5v2_s16d16, .bits = 5 },
        .{ .fmt = .hint6v2_s16d16, .bits = 6 },
    }) |hv2| {
        const m_v2: u32 = 8;
        const mi_v2: i32 = @intCast(m_v2);
        const topk_all: u32 = 32;
        const wq_v2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast((k_dim * hv2.bits) / 8) }, .uint8);
        const wm_v2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 16) }, .uint8);
        const ws_v2 = try arena.allocTensor(&.{ @intCast(nb), @intCast(vocab) }, .float32);
        const y_v2_ref = try arena.allocTensor(&.{ mi_v2, @intCast(vocab) }, .bfloat16);
        const ids_v2 = try arena.allocTensor(&.{ mi_v2, @intCast(topk_all) }, .int32);
        const lps_v2 = try arena.allocTensor(&.{ mi_v2, @intCast(topk_all) }, .float32);

        var prng_v2 = std.Random.DefaultPrng.init(0x5150_C300 +% hv2.bits);
        const rng_v2 = prng_v2.random();
        rng_v2.bytes(wq_v2.hostSlice(u8).?);
        rng_v2.bytes(wm_v2.hostSlice(u8).?);
        for (ws_v2.hostSlice(f32).?) |*s| s.* = 0.004 + rng_v2.float(f32) * 0.004;

        // Seed 32 distinct candidate IDs per row across `num_tgs_direct = 8` TGs.
        @memset(ov_s, -std.math.inf(f32));
        @memset(oi_s, @intCast(vocab));
        @memset(om_s, 0.0);
        @memset(os_s, 1.0);
        for (0..m_v2) |r| {
            const row_off = r * num_tgs_direct * 4;
            for (0..32) |c| {
                ov_s[row_off + c] = 100.0 - @as(f32, @floatFromInt(c)) * 0.25;
                oi_s[row_off + c] = @intCast((r * 64 + c * 3) % vocab);
            }
        }

        var x_v2 = try qs.Tensor.initContiguous(x_rot_bf16_ref.mtlBuf(), x_rot_bf16_ref.byteOffset(), x_rot_bf16_ref.hostPtr(), &.{ mi_v2, @intCast(k_dim) }, .bfloat16);
        x_v2.owner = x_rot_bf16_ref.owner;

        _ = try q2m.prewarmQ2RerankBlkHintV2LseFc(ctx.dev, &ctx.pipelines, hv2.fmt, .bfloat16, .{
            .vocab = vocab,
            .num_tgs = num_tgs_direct,
            .n_tot = vocab,
            .k_dim = k_dim,
            .topk = topk_all,
        });
        const late_v2_0 = qwen4.fc_dispatch.lateFcSpecializations();
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_nax_int8.encodeHintGemv(ctx.dev, &ctx.pipelines, &enc, .{
                .format = hv2.fmt,
                .x_in = x_v2,
                .w_q = wq_v2,
                .w_ms = wm_v2,
                .w_s = ws_v2,
                .y_out = y_v2_ref,
            });
            try qwen4.fc_dispatch.encodeQ2RerankBlkHintV2Lse(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
                &enc,
                .{
                    .format = hv2.fmt,
                    .m_rows = m_v2,
                    .k_dim = k_dim,
                    .n_tot = vocab,
                    .vocab = vocab,
                    .num_tgs = num_tgs_direct,
                    .topk = topk_all,
                    .need_lse = true,
                },
                x_v2,
                wq_v2,
                wm_v2,
                ws_v2,
                out_v,
                out_i,
                out_max,
                out_sum,
                ids_v2,
                lps_v2,
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(late_v2_0, qwen4.fc_dispatch.lateFcSpecializations());

        // Every row's 32 sorted candidates MUST match full BF16 `encodeHintGemv` order 0-ULP!
        const ref_bf = y_v2_ref.hostSlice(u16).?;
        const got_ids_v2 = ids_v2.hostSlice(i32).?;
        const cand_ids_all = out_i.hostSlice(i32).?;
        for (0..m_v2) |r| {
            const Cand = struct { val: f32, id: i32 };
            var expected: [32]Cand = undefined;
            for (0..32) |j| {
                const cid = cand_ids_all[r * num_tgs_direct * 4 + j];
                expected[j] = .{
                    .val = qs.bf16ToF32(ref_bf[r * vocab + @as(usize, @intCast(cid))]),
                    .id = cid,
                };
            }
            std.mem.sort(Cand, &expected, {}, struct {
                fn lessThan(_: void, a: Cand, b: Cand) bool {
                    if (a.val != b.val) return a.val > b.val;
                    return a.id < b.id;
                }
            }.lessThan);
            for (0..32) |j| {
                try std.testing.expectEqual(expected[j].id, got_ids_v2[r * 32 + j]);
            }
        }
        std.debug.print("[qwen4 #515 BF16 Q2 rerank GPU parity] PASS (C3 {s}): 8/8 rows x 32/32 ranks 0-ULP exact vs full BF16 encodeHintGemv (late_fc=0)\n", .{@tagName(hv2.fmt)});
    }
}

test "qwen4 oQ4e wide-M Q2-G64 + Q6-G64 Pass-2 GPU parity (V=2048, K=2048, M=17,24,64,65,128,129 + NaN guard)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const VOCAB: u32 = 2048;
    const K: u32 = 2048;
    const NG: u32 = K / 64;
    const Q6_WORDS: u32 = (K * 6) / 32;
    const MAX_M: u32 = 129;
    const CHUNK_M: u32 = qwen4.routes.forward_dataflow.OQ4E_Q2_LM_HEAD_MAX_M; // 64 (Q6-G64 Pass-2 contract cap)
    const max_tgs: u32 = qwen4.step_kernels.Q2LmHeadPolicy.maxPass1Tgs(VOCAB);

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const w_q = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(Q6_WORDS) }, .uint32);
    const scales = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(NG) }, .bfloat16);
    const biases = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(NG) }, .bfloat16);
    const wq_q2 = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(K / 4) }, .uint8);
    const ws_q2 = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(NG) }, .float16);
    const wb_q2 = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(NG) }, .float16);
    const suppress_mask = try arena.allocTensor(&.{@intCast(VOCAB)}, .uint8);
    const ov_mask_gemv = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.q2_lm_head.numTgsForGemv(VOCAB) * 4)}, .uint8);
    const ov_mask_nax = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.q2_lm_head.numTgsForNaxSmallM(VOCAB) * 4)}, .uint8);

    const x_bf16 = try arena.allocTensor(&.{ @intCast(MAX_M), @intCast(K) }, .bfloat16);
    const x_f16 = try arena.allocTensor(&.{ @intCast(CHUNK_M), @intCast(K) }, .float16);
    const out_v = try arena.allocTensor(&.{ @intCast(CHUNK_M), @intCast(max_tgs), 4 }, .float32);
    const out_i = try arena.allocTensor(&.{ @intCast(CHUNK_M), @intCast(max_tgs), 4 }, .int32);
    const part_val = try arena.allocTensor(&.{ @intCast(CHUNK_M), 64 }, .float32);
    const part_idx = try arena.allocTensor(&.{ @intCast(CHUNK_M), 64 }, .int32);
    const top_ids_q2 = try arena.allocTensor(&.{@intCast(MAX_M)}, .int32);
    const top_ids_ref = try arena.allocTensor(&.{@intCast(MAX_M)}, .int32);
    const logits_ref = try arena.allocTensor(&.{ 8, @intCast(VOCAB) }, .float32);
    const nf_flag = try arena.allocTensor(&.{1}, .uint32);

    const packQ6Group = struct {
        fn pack(dst_bytes: []u8, vals: [64]u8) void {
            for (0..16) |p| {
                const q0: u8 = vals[p * 4 + 0] & 0x3f;
                const q1: u8 = vals[p * 4 + 1] & 0x3f;
                const q2v: u8 = vals[p * 4 + 2] & 0x3f;
                const q3: u8 = vals[p * 4 + 3] & 0x3f;
                dst_bytes[p * 3 + 0] = q0 | ((q1 & 0x03) << 6);
                dst_bytes[p * 3 + 1] = (q1 >> 2) | ((q2v & 0x0f) << 4);
                dst_bytes[p * 3 + 2] = (q2v >> 4) | (q3 << 2);
            }
        }
    }.pack;

    var rng = std.Random.DefaultPrng.init(0x04E6_4065);
    const rand = rng.random();
    const wq_bytes = std.mem.sliceAsBytes(w_q.hostSlice(u32).?);
    const sc_s = scales.hostSlice(u16).?;
    const bs_s = biases.hostSlice(u16).?;
    for (0..VOCAB) |v| {
        for (0..NG) |g| {
            var qvals: [64]u8 = undefined;
            for (&qvals) |*q| q.* = rand.intRangeAtMost(u8, 0, 63);
            packQ6Group(wq_bytes[(v * NG + g) * 48 ..][0..48], qvals);
            const step: f32 = 0.002 + rand.float(f32) * 0.004;
            sc_s[v * NG + g] = qs.f32ToBf16(step);
            bs_s[v * NG + g] = qs.f32ToBf16(-step * 31.5);
        }
    }

    // Plant 129 distinct clear winners across V=2048 so Q2 Pass-1 + Q6-G64 Pass-2 and full Q6-G64 agree on every row.
    const x_s = x_bf16.hostSlice(u16).?;
    for (0..MAX_M) |m| {
        for (0..K) |k| {
            x_s[m * K + k] = qs.f32ToBf16((rand.float(f32) - 0.5) * 2.0);
        }
        const win_v: usize = (m * 29 + 17) % VOCAB;
        for (0..NG) |g| {
            var qvals: [64]u8 = undefined;
            for (0..64) |j| {
                const xv = qs.bf16ToF32(x_s[m * K + g * 64 + j]);
                qvals[j] = if (xv >= 0.0) 58 else 5;
            }
            packQ6Group(wq_bytes[(win_v * NG + g) * 48 ..][0..48], qvals);
            sc_s[win_v * NG + g] = qs.f32ToBf16(0.01);
            bs_s[win_v * NG + g] = qs.f32ToBf16(-0.315);
        }
    }
    @memset(suppress_mask.hostSlice(u8).?, 0);

    // Quantize Q6-G64 -> Q2-G64 once on GPU.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeQ6G64ToQ2G64(ctx.dev, &ctx.pipelines, &enc, .{
            .w_q = w_q,
            .scales = scales,
            .biases = biases,
            .wq_q2 = wq_q2,
            .ws_q2 = ws_q2,
            .wb_q2 = wb_q2,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const lm_af: @FieldType(qwen4.model_weights.LinearTensor, "affine") = .{
        .w_q = w_q,
        .scales = scales,
        .biases = biases,
        .bits = 6,
        .group_size = 64,
    };
    const lm_lin: qwen4.model_weights.LinearTensor = .{ .affine = lm_af };
    const q2: qwen4.model_weights.LmHeadQ2 = .{
        .wq_q2 = wq_q2,
        .ws_q2 = ws_q2,
        .wb_q2 = wb_q2,
        .suppress_mask = suppress_mask,
        .has_suppress_mask = false,
        .out_v_mask_gemv = ov_mask_gemv,
        .out_v_mask_nax = ov_mask_nax,
        .vocab = VOCAB,
        .k_dim = K,
    };

    // Compute exact full-Q6-G64 argmax reference across all 129 rows (in <= 8-row slices).
    nf_flag.hostSlice(u32).?[0] = 0;
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        var row0: u32 = 0;
        while (row0 < MAX_M) : (row0 += 8) {
            const cm: u32 = @min(8, MAX_M - row0);
            const cmi: i32 = @intCast(cm);
            if (row0 > 0) enc.memoryBarrierBuffers();
            const x_off = try x_bf16.advanceBytes(@as(usize, row0) * K * 2);
            var xv = try qs.Tensor.initContiguous(x_off.mtlBuf(), x_off.byteOffset(), x_off.hostPtr(), &.{ cmi, @intCast(K) }, .bfloat16);
            xv.owner = x_off.owner;
            var lv = try qs.Tensor.initContiguous(logits_ref.mtlBuf(), logits_ref.byteOffset(), logits_ref.hostPtr(), &.{ cmi, @intCast(VOCAB) }, .float32);
            lv.owner = logits_ref.owner;
            var pv = try qs.Tensor.initContiguous(part_val.mtlBuf(), part_val.byteOffset(), part_val.hostPtr(), &.{ cmi, 64 }, .float32);
            pv.owner = part_val.owner;
            var pi = try qs.Tensor.initContiguous(part_idx.mtlBuf(), part_idx.byteOffset(), part_idx.hostPtr(), &.{ cmi, 64 }, .int32);
            pi.owner = part_idx.owner;
            try qwen4.routes.forward_dataflow.encodeOq4eLmHeadDecode(ctx.dev, &ctx.pipelines, &enc, xv, lm_lin, lv);
            enc.memoryBarrierBuffers();
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = lv,
                .part_val = pv,
                .part_idx = pi,
                .out_ids = top_ids_ref,
                .nonfinite_flag = nf_flag,
                .dst_offset = row0,
            });
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
    const ref_all = top_ids_ref.hostSlice(i32).?;

    // Verify exact argmax parity across single chunk (17, 24, 64), 2-chunk (65, 128), and 3-chunk (129).
    for ([_]u32{ 17, 24, 64, 65, 128, 129 }) |m| {
        const mi: i32 = @intCast(m);
        var xv = try qs.Tensor.initContiguous(x_bf16.mtlBuf(), x_bf16.byteOffset(), x_bf16.hostPtr(), &.{ mi, @intCast(K) }, .bfloat16);
        xv.owner = x_bf16.owner;
        var idv = try qs.Tensor.initContiguous(top_ids_q2.mtlBuf(), top_ids_q2.byteOffset(), top_ids_q2.hostPtr(), &.{mi}, .int32);
        idv.owner = top_ids_q2.owner;

        @memset(top_ids_q2.hostSlice(i32).?, -1);
        nf_flag.hostSlice(u32).?[0] = 0;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeOq4eQ2LmHeadGreedyArgmax(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            xv,
            lm_af,
            q2,
            idv,
            nf_flag,
            .{
                .x_rot_f16 = x_f16,
                .out_v = out_v,
                .out_i = out_i,
                .part_val = part_val,
                .part_idx = part_idx,
            },
        );
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        try std.testing.expectEqualSlices(i32, ref_all[0..m], top_ids_q2.hostSlice(i32).?[0..m]);
    }

    // NaN injection guard check at M = 24 (single wide-M chunk) and M = 129 (second chunk row 128).
    for ([_]u32{ 24, 129 }) |m| {
        const mi: i32 = @intCast(m);
        const saved = x_s[(m - 1) * K + 7];
        x_s[(m - 1) * K + 7] = 0x7FC0; // BF16 qNaN
        defer x_s[(m - 1) * K + 7] = saved;

        var xv = try qs.Tensor.initContiguous(x_bf16.mtlBuf(), x_bf16.byteOffset(), x_bf16.hostPtr(), &.{ mi, @intCast(K) }, .bfloat16);
        xv.owner = x_bf16.owner;
        var idv = try qs.Tensor.initContiguous(top_ids_q2.mtlBuf(), top_ids_q2.byteOffset(), top_ids_q2.hostPtr(), &.{mi}, .int32);
        idv.owner = top_ids_q2.owner;

        nf_flag.hostSlice(u32).?[0] = 0;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeOq4eQ2LmHeadGreedyArgmax(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            xv,
            lm_af,
            q2,
            idv,
            nf_flag,
            .{
                .x_rot_f16 = x_f16,
                .out_v = out_v,
                .out_i = out_i,
                .part_val = part_val,
                .part_idx = part_idx,
            },
        );
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(@as(u32, 1), nf_flag.hostSlice(u32).?[0]);
    }
    std.debug.print("[qwen4 oQ4e wide-M Q2-G64 + Q6-G64 Pass-2 GPU parity] PASS: V=2048 K=2048 M=17/24/64/65/128/129 (2-chunk) exact argmax + NaN guard\n", .{});
}

test "qwen4 D2+V1 GPU E2E: 1-CB runGreedySpeculativeRound with lm_head_q2 (V=2048, cmd_bufs=1, rt_jit=0, 2x repeatable)" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    var prev_depth_buf: [64:0]u8 = @splat(0);
    const has_prev_depth = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEPTH")) |p| blk_d: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_depth_buf.len);
        @memcpy(prev_depth_buf[0..n], s[0..n]);
        prev_depth_buf[n] = 0;
        break :blk_d true;
    } else false;
    defer {
        if (has_prev_depth) {
            _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", &prev_depth_buf, 1);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        }
    }
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1);

    const dir = "/tmp/qwen4_test_mtp_q2_head_e2e";
    defer cwd.deleteTree(io, dir) catch {};

    const VOCAB: usize = 2048;
    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, VOCAB, true, 0x8000);
    defer alloc.free(cfg_json);

    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
    var exec = try qwen4.metal_executor.MetalExecutor.init(
        alloc,
        dir,
        cfg,
        .hint8,
        256,
        64,
        1,
        2 * 1024 * 1024 * 1024,
        null,
        null,
    );
    defer exec.deinit();

    // Verify load-time Q2-G64 LM-head was allocated & quantized.
    try std.testing.expect(exec.weights.lm_head_q2 != null);
    try std.testing.expectEqual(@as(u32, VOCAB), exec.weights.lm_head_q2.?.vocab);
    try std.testing.expectEqual(@as(u32, 2048), exec.weights.lm_head_q2.?.k_dim);

    const prompt = [_]u32{ 13, 110, 207, 401, 789, 1371 };
    const late_before = qwen4.fc_dispatch.lateFcSpecializations();
    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;

    var plain_out: [10]u32 = undefined;
    {
        exec.resetSlotState(0);
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, null, &tel);
        var cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
        plain_out[0] = cur;
        for (1..plain_out.len) |i| {
            const one = [_]u32{cur};
            _ = try exec.runForwardStep(0, &one, .decode_batch, true, null, &tel);
            cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
            plain_out[i] = cur;
        }
    }

    var run_outs: [2][10]u32 = undefined;
    var run_drafts: [2][16]u32 = .{ @splat(9999), @splat(9999) };
    for (0..2) |ri| {
        exec.resetSlotState(0);
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, null, &tel);
        var cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
        run_outs[ri][0] = cur;
        var emitted: usize = 1;
        var d_pos: usize = 0;

        const qd_sess = try qwen4.spec_decode.QuickDraftSession.createMtp(
            alloc,
            @intCast(prompt.len),
            @intCast(run_outs[ri].len - emitted),
            cur,
            2,
        );
        defer qd_sess.destroy();

        while (emitted < run_outs[ri].len) {
            const rem = run_outs[ri].len - emitted;
            if (rem == 1) {
                const one = [_]u32{cur};
                _ = try exec.runForwardStep(0, &one, .decode_batch, true, null, &tel);
                cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
                run_outs[ri][emitted] = cur;
                emitted += 1;
                break;
            }
            const d_lim: u32 = @min(@as(u32, 2), @as(u32, @intCast(rem - 1)));
            var sep_d: [2]u32 = @splat(0);
            var sep_am: [3]u32 = @splat(0);
            const nd_sep = try exec.draftStep(0, cur, d_lim, &sep_d);
            _ = try exec.verifyLinearChain(0, cur, sep_d[0..nd_sep], null, &tel);
            for (0..1 + nd_sep) |vi| {
                sep_am[vi] = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, vi).?)))[0..VOCAB]);
            }

            var dbuf: [2]u32 = @splat(0);
            var target_am: [3]u32 = @splat(0);
            const ch_res = try exec.runGreedySpeculativeRound(0, cur, d_lim, &dbuf, &target_am, null, &tel);
            try std.testing.expectEqual(@as(u32, 1), ch_res.receipt.?.command_buffers);
            try std.testing.expectEqual(nd_sep, ch_res.n_draft);
            try std.testing.expectEqualSlices(u32, sep_d[0..nd_sep], dbuf[0..ch_res.n_draft]);
            try std.testing.expectEqualSlices(u32, sep_am[0 .. 1 + nd_sep], target_am[0 .. 1 + ch_res.n_draft]);

            for (0..ch_res.n_draft) |di| {
                if (d_pos < run_drafts[ri].len) {
                    run_drafts[ri][d_pos] = dbuf[di];
                    d_pos += 1;
                }
            }
            const packed_round = try qd_sess.packLinearRound(cur, dbuf[0..ch_res.n_draft]);
            const verdict = try qd_sess.verifyGreedy(&packed_round, target_am[0..packed_round.len], &.{}, rem);
            try exec.commitSpeculativeRound(0, verdict.accepted, packed_round.tokens_u32[0..verdict.k_commit], null, &tel);
            _ = try qd_sess.commitRound(packed_round.round, &verdict, ch_res.n_draft);
            for (0..verdict.emitted_len) |ei| {
                if (emitted < run_outs[ri].len) {
                    run_outs[ri][emitted] = verdict.emitted[ei];
                    emitted += 1;
                }
            }
            cur = verdict.bonus_token;
        }
    }

    try std.testing.expectEqualSlices(u32, &plain_out, &run_outs[0]);
    try std.testing.expectEqualSlices(u32, &run_outs[0], &run_outs[1]);
    try std.testing.expectEqualSlices(u32, &run_drafts[0], &run_drafts[1]);

    const rt_after = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    try std.testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
    try std.testing.expectEqual(rt_before, rt_after);
    std.debug.print("[qwen4 D2+V1 Q2-G64 LM-Head E2E] PASS: V=2048 lm_head_q2 active, 100% parity vs separate & plain, 2x repeatable, cmd_bufs=1, late_fc=0, rt_jit=0!\n", .{});
}

test "qwen4 #133 GPU: a drafted id at VOCAB and a NaN head row in a check step end with NonFiniteLogits" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1);
    defer _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
    const dir = "/tmp/qwen4_test_issue133_token_id_bound";
    defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};

    const VOCAB: u32 = 2048;
    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, VOCAB, true, 0x8000);
    defer alloc.free(cfg_json);
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
    var exec = try qwen4.metal_executor.MetalExecutor.init(alloc, dir, cfg, .hint8, 256, 64, 1, 2 * 1024 * 1024 * 1024, null, null);
    defer exec.deinit();
    try std.testing.expect(exec.weights.lm_head_q2 != null);

    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    _ = try exec.runForwardStep(0, &.{ 13, 110, 207, 401, 789, 1371 }, .prefill, true, null, &tel);

    var draft = [1]u32{0};
    try std.testing.expectEqual(@as(u32, 1), try exec.draftStep(0, 42, 1, &draft));
    const drafted = draft[0];
    try std.testing.expect(drafted > 0);

    // With the vocabulary lowered to the drafted id, the drafter returns exactly `VOCAB`.
    exec.cfg.vocab_size = drafted;
    draft[0] = 7;
    try std.testing.expectError(error.NonFiniteLogits, exec.draftStep(0, 42, 1, &draft));
    try std.testing.expectEqual(@as(u32, 7), draft[0]);
    exec.cfg.vocab_size = drafted + 1;
    try std.testing.expectEqual(@as(u32, 1), try exec.draftStep(0, 42, 1, &draft));
    try std.testing.expectEqual(drafted, draft[0]);
    exec.cfg.vocab_size = VOCAB;

    // The Q2 table of the first pass was built at load, so this NaN is only in the exact HINT8 head.
    exec.weights.lm_head.hint8.w_s.hostSlice(f32).?[drafted] = std.math.nan(f32);
    const tree = try qwen4.spec_tree.SpecTree.fromLinearChain(42, &.{drafted});
    var argmax: [2]u32 = @splat(0);
    try std.testing.expectError(error.NonFiniteLogits, exec.verifySpeculativeTree(0, &tree, &argmax, null, &tel));
    draft[0] = 7;
    try std.testing.expectError(error.NonFiniteLogits, exec.draftStep(0, 42, 1, &draft));
    try std.testing.expectEqual(@as(u32, 7), draft[0]);
}

test "gpu-parity: M=1 HINT8 MoE decode Stage 1 + Stage 2 sum+shared vs f64 CPU oracle (256 & 2048/512) + fail-closed" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    const ShapeCase = struct { e: i32, h: i32, i: i32, topk: i32 };
    const cases = [_]ShapeCase{
        .{ .e = 4, .h = 256, .i = 256, .topk = 2 },
        .{ .e = 16, .h = 2048, .i = 512, .topk = 8 },
    };

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    for (cases, 0..) |c, ci| {
        try arena.reset();
        const e_u: usize = @intCast(c.e);
        const h_u: usize = @intCast(c.h);
        const i_u: usize = @intCast(c.i);
        const n1_u: usize = 2 * i_u;
        const topk_u: usize = @intCast(c.topk);
        const nb_h: usize = h_u / 256;
        const nb_i: usize = i_u / 256;

        const x_rot = try arena.allocTensor(&.{ 1, c.h }, .bfloat16);
        const gu_w = try arena.allocTensor(&.{ c.e, c.i * 2, c.h }, .int8);
        const gu_s = try arena.allocTensor(&.{ c.e, @intCast(nb_h), c.i * 2 }, .float32);
        const dn_w = try arena.allocTensor(&.{ c.e, c.h, c.i }, .int8);
        const dn_s = try arena.allocTensor(&.{ c.e, @intCast(nb_i), c.h }, .float32);
        const inds = try arena.allocTensor(&.{c.topk}, .uint32);
        const scores = try arena.allocTensor(&.{c.topk}, .bfloat16);
        const y1_gpu = try arena.allocTensor(&.{ c.topk, c.i * 2 }, .bfloat16);
        const act_rot = try arena.allocTensor(&.{ c.topk, c.i }, .bfloat16);
        const sh_down = try arena.allocTensor(&.{ 1, c.h }, .bfloat16);
        const sg_logit = try arena.allocTensor(&.{1}, .bfloat16);
        const y2_gpu = try arena.allocTensor(&.{ 1, c.h }, .bfloat16);

        fillBf16(x_rot.hostSlice(u16).?, 0xA100 + ci * 17, 0.35);
        fillBf16(act_rot.hostSlice(u16).?, 0xA200 + ci * 17, 0.30);
        fillBf16(sh_down.hostSlice(u16).?, 0xA300 + ci * 17, 0.25);
        sg_logit.hostSlice(u16).?[0] = qs.f32ToBf16(0.42);

        var st: u64 = 0x5EED_CAFE + ci * 997;
        for (gu_w.hostSlice(i8).?) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = @intCast(@as(i32, @intCast((st >> 56) & 127)) - 64);
        }
        for (gu_s.hostSlice(f32).?) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = 0.001 + 0.004 * @as(f32, @floatFromInt((st >> 52) & 255)) / 255.0;
        }
        for (dn_w.hostSlice(i8).?) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = @intCast(@as(i32, @intCast((st >> 56) & 127)) - 64);
        }
        for (dn_s.hostSlice(f32).?) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = 0.001 + 0.004 * @as(f32, @floatFromInt((st >> 52) & 255)) / 255.0;
        }
        for (0..topk_u) |ti| {
            inds.hostSlice(u32).?[ti] = @intCast((ti * 3 + 1) % e_u);
            scores.hostSlice(u16).?[ti] = qs.f32ToBf16(0.05 + 0.03 * @as(f32, @floatFromInt(ti)));
        }

        // Negative fail-closed contracts (non-256 K & bad dtype).
        {
            var cb_bad = try ctx.beginCommandBuffer(false);
            defer cb_bad.release();
            var enc_bad = try cb_bad.beginCompute();
            try std.testing.expectError(error.InvalidDType, qwen4_model.dispatch.encodeHint8MoeDecodeS1(ctx.dev, &ctx.pipelines, &enc_bad, .{
                .x_rot = x_rot,
                .w_q = y1_gpu, // wrong dtype
                .w_s = gu_s,
                .inds = inds,
                .y_out = y1_gpu,
            }));
            try std.testing.expectError(error.InvalidDType, qwen4_model.dispatch.encodeHint8MoeDecodeS2WsumShared(ctx.dev, &ctx.pipelines, &enc_bad, .{
                .act_rot = act_rot,
                .w_q = y2_gpu, // wrong dtype
                .w_s = dn_s,
                .inds = inds,
                .scores = scores,
                .sh_down = sh_down,
                .sg_logit = sg_logit,
                .y_out = y2_gpu,
            }));
            enc_bad.end();
        }

        // Live GPU execution of S1 + S2
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeHint8MoeDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .x_rot = x_rot,
                .w_q = gu_w,
                .w_s = gu_s,
                .inds = inds,
                .y_out = y1_gpu,
            });
            _ = try qwen4_model.dispatch.encodeHint8MoeDecodeS2WsumShared(ctx.dev, &ctx.pipelines, &enc, .{
                .act_rot = act_rot,
                .w_q = dn_w,
                .w_s = dn_s,
                .inds = inds,
                .scores = scores,
                .sh_down = sh_down,
                .sg_logit = sg_logit,
                .y_out = y2_gpu,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Exact f64 CPU oracle check for S1
        const xr_s = x_rot.hostSlice(u16).?;
        const guw_s = gu_w.hostSlice(i8).?;
        const gus_s = gu_s.hostSlice(f32).?;
        const ind_s = inds.hostSlice(u32).?;
        const y1_s = y1_gpu.hostSlice(u16).?;
        var s1_max_ulp: u32 = 0;
        var s1_max_abs: f32 = 0.0;
        for (0..topk_u) |slot| {
            const eid: usize = ind_s[slot];
            for (0..n1_u) |row| {
                const grow = eid * n1_u + row;
                var acc: f64 = 0.0;
                for (0..nb_h) |blk| {
                    var dp: f64 = 0.0;
                    for (0..256) |j| {
                        const k = blk * 256 + j;
                        dp += @as(f64, qs.bf16ToF32(xr_s[k])) * @as(f64, @floatFromInt(guw_s[grow * h_u + k]));
                    }
                    acc += dp * @as(f64, gus_s[(eid * nb_h + blk) * n1_u + row]);
                }
                const ref_u16 = qs.f32ToBf16(@floatCast(acc));
                const got_u16 = y1_s[slot * n1_u + row];
                const ord_r: u32 = if ((ref_u16 & 0x8000) != 0) @as(u32, ~ref_u16) else @as(u32, ref_u16 ^ 0x8000);
                const ord_g: u32 = if ((got_u16 & 0x8000) != 0) @as(u32, ~got_u16) else @as(u32, got_u16 ^ 0x8000);
                const d_u: u32 = if (ord_g >= ord_r) ord_g - ord_r else ord_r - ord_g;
                if (d_u > s1_max_ulp) s1_max_ulp = d_u;
                const d_abs = @abs(qs.bf16ToF32(got_u16) - @as(f32, @floatCast(acc)));
                if (d_abs > s1_max_abs) s1_max_abs = d_abs;
            }
        }
        try std.testing.expect(s1_max_ulp <= 1 or s1_max_abs <= 1e-3);

        // Exact f64 CPU oracle check for S2 + shared gate
        const ar_s = act_rot.hostSlice(u16).?;
        const dnw_s = dn_w.hostSlice(i8).?;
        const dns_s = dn_s.hostSlice(f32).?;
        const sc_s = scores.hostSlice(u16).?;
        const sh_s = sh_down.hostSlice(u16).?;
        const y2_s = y2_gpu.hostSlice(u16).?;
        const sg_l: f64 = qs.bf16ToF32(sg_logit.hostSlice(u16).?[0]);
        const sg_w: f64 = 1.0 / (1.0 + @exp(-sg_l));
        var s2_max_ulp: u32 = 0;
        var s2_max_abs: f32 = 0.0;
        for (0..h_u) |col| {
            var total: f64 = 0.0;
            for (0..topk_u) |slot| {
                const eid: usize = ind_s[slot];
                const sc_f: f64 = qs.bf16ToF32(sc_s[slot]);
                const grow = eid * h_u + col;
                var acc: f64 = 0.0;
                for (0..nb_i) |blk| {
                    var dp: f64 = 0.0;
                    for (0..256) |j| {
                        const k = blk * 256 + j;
                        dp += @as(f64, qs.bf16ToF32(ar_s[slot * i_u + k])) * @as(f64, @floatFromInt(dnw_s[grow * i_u + k]));
                    }
                    acc += dp * @as(f64, dns_s[(eid * nb_i + blk) * h_u + col]);
                }
                total += sc_f * acc;
            }
            const ref_f: f32 = @floatCast(total + sg_w * @as(f64, qs.bf16ToF32(sh_s[col])));
            const ref_u16 = qs.f32ToBf16(ref_f);
            const got_u16 = y2_s[col];
            const ord_r: u32 = if ((ref_u16 & 0x8000) != 0) @as(u32, ~ref_u16) else @as(u32, ref_u16 ^ 0x8000);
            const ord_g: u32 = if ((got_u16 & 0x8000) != 0) @as(u32, ~got_u16) else @as(u32, got_u16 ^ 0x8000);
            const d_u: u32 = if (ord_g >= ord_r) ord_g - ord_r else ord_r - ord_g;
            if (d_u > s2_max_ulp) s2_max_ulp = d_u;
            const d_abs = @abs(qs.bf16ToF32(got_u16) - ref_f);
            if (d_abs > s2_max_abs) s2_max_abs = d_abs;
        }
        try std.testing.expect(s2_max_ulp <= 1 or s2_max_abs <= 1e-3);
        std.debug.print("[qwen4 HINT8 MoE M=1 decode] PASS (E={d} H={d} I={d} topk={d}): s1_max_ulp={d} s1_max_abs={d:.6} s2_max_ulp={d} s2_max_abs={d:.6}\n", .{ c.e, c.h, c.i, c.topk, s1_max_ulp, s1_max_abs, s2_max_ulp, s2_max_abs });
    }
}

test "qwen4 DFlash2 Step 1 zero-MLX GPU E2E: encodeAppendContext (incl. wrap) + encodeDraftBlock (splits=1 & splits>=2, Q4-G64 & BF16, 2x bit-exact, rt_jit==0)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // Register embedded AOT served metallib + pre-warm PSOs so we PROVE `rt_jit == 0`!
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(std.testing.allocator, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture());
    const rt_before = ctx.dev.runtimeCompileCount();

    const alloc = std.testing.allocator;
    var w_arena = try ctx.createArena(128 * 1024 * 1024);
    defer w_arena.deinit();
    var sc_arena = try ctx.createArena(128 * 1024 * 1024);
    defer sc_arena.deinit();

    const vocab: i32 = 1024;
    const h: i32 = 2048;
    const inter: i32 = 6144;
    const ring_cap: u32 = 384; // allows both `splits == 1` (`ctx_len=16`) and `splits >= 2` (`ctx_len=320`)!

    const trunk_cfg = qwen4.served_model.withServedSizes(.{
        .vocab_size = @intCast(vocab),
        .hidden_size = @intCast(h),
        .num_hidden_layers = 4,
    });

    const embed_tok = try w_arena.allocTensor(&.{ vocab, h }, .bfloat16);
    fillBf16(embed_tok.hostSlice(u16).?, 0xDF01, 0.25);
    const lm_wq = try w_arena.allocTensor(&.{ vocab, h }, .int8);
    const lm_ws = try w_arena.allocTensor(&.{ @divExact(h, 256), vocab }, .float32);
    {
        var st: u64 = 0xDF02_CAFE;
        for (lm_wq.hostSlice(i8).?) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = @intCast(@as(i32, @intCast((st >> 56) & 63)) - 32);
        }
        for (lm_ws.hostSlice(f32).?) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = 0.002 + 0.004 * @as(f32, @floatFromInt((st >> 52) & 255)) / 255.0;
        }
    }
    const lm_q2_wq = try w_arena.allocTensor(&.{ vocab, @divExact(h, 4) }, .uint8);
    const lm_q2_ws = try w_arena.allocTensor(&.{ vocab, @divExact(h, 64) }, .float16);
    const lm_q2_wb = try w_arena.allocTensor(&.{ vocab, @divExact(h, 64) }, .float16);
    const lm_q2_mask = try w_arena.allocTensor(&.{1}, .uint8);
    lm_q2_mask.hostSlice(u8).?[0] = 0;
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, @import("turbonax_nax_int8").q2_lm_head.hint8_to_q2_bundle);
        try @import("turbonax_nax_int8").q2_lm_head.encodeHint8ToQ2WithPso(
            &enc,
            pso,
            .{ .n_rows = @intCast(vocab), .k_dim = @intCast(h) },
            lm_wq,
            lm_ws,
            lm_q2_wq,
            lm_q2_ws,
            lm_q2_wb,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }

    var trunk_weights: qwen4.model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = embed_tok },
        .lm_head = .{ .hint8 = .{ .w_q = lm_wq, .w_s = lm_ws } },
        .lm_head_q2 = .{
            .wq_q2 = lm_q2_wq,
            .ws_q2 = lm_q2_ws,
            .wb_q2 = lm_q2_wb,
            .suppress_mask = lm_q2_mask,
            .vocab = @intCast(vocab),
            .k_dim = @intCast(h),
        },
        .final_mixer = undefined,
        .layers = &.{},
    };

    const makeQ4 = struct {
        fn build(
            c: *qs.Context,
            wa: *qs.Arena,
            sa: *qs.Arena,
            n_out: i32,
            k_in: i32,
            seed: u64,
        ) !qwen4.model_weights.LinearTensor {
            try sa.reset();
            const src = try sa.allocTensor(&.{ n_out, k_in }, .bfloat16);
            fillBf16(src.hostSlice(u16).?, seed, 0.08);
            const w_q = try wa.allocTensor(&.{ n_out, @divExact(k_in, 8) }, .uint32);
            const w_s = try wa.allocTensor(&.{ n_out, @divExact(k_in, 64) }, .bfloat16);
            const w_b = try wa.allocTensor(&.{ n_out, @divExact(k_in, 64) }, .bfloat16);
            var cb = try c.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeQuantBf16ToQ4G64(c.dev, &c.pipelines, &enc, .{
                .x_in = src,
                .w_q = w_q,
                .scales = w_s,
                .biases = w_b,
            });
            enc.end();
            _ = try cb.commitAndWait();
            return .{ .q4_g64 = .{ .w_q = w_q, .scales = w_s, .biases = w_b } };
        }
    }.build;

    const df2_cfg = qwen4.drafter_dflash2.withServedSizes(.{
        .hidden_size = @intCast(h),
        .vocab_size = @intCast(vocab),
        .num_hidden_layers = 1,
        .intermediate_size = @intCast(inter),
        .sliding_window = ring_cap,
        .block_size = 8,
        .mask_token_id = 777,
        .num_target_layers = 5,
    });

    const ln_w = try w_arena.allocTensor(&.{h}, .bfloat16);
    fillBf16(ln_w.hostSlice(u16).?, 0xDF10, 1.0);
    const qk_norm = try w_arena.allocTensor(&.{128}, .bfloat16);
    fillBf16(qk_norm.hostSlice(u16).?, 0xDF11, 1.0);
    const conv_base = try w_arena.allocTensor(&.{ 2, 2, h }, .bfloat16);
    fillBf16(conv_base.hostSlice(u16).?, 0xDF12, 0.15);
    const conv_proj = try w_arena.allocTensor(&.{ 512, h }, .bfloat16); // 2 * conv_kernel_size * (h / conv_group_size), as the loader demands
    fillBf16(conv_proj.hostSlice(u16).?, 0xDF13, 0.05);

    var q4_layers = [_]qwen4.drafter_dflash2.DFlash2LayerWeights{.{
        .input_layernorm = ln_w,
        .post_attention_layernorm = ln_w,
        .qkv_proj = try makeQ4(&ctx, &w_arena, &sc_arena, 2560, h, 0xDF20),
        .kv_proj = try makeQ4(&ctx, &w_arena, &sc_arena, 512, h, 0xDF21),
        .o_proj = try makeQ4(&ctx, &w_arena, &sc_arena, h, h, 0xDF22),
        .q_norm = qk_norm,
        .k_norm = qk_norm,
        .attention_conv = .{ .base_kernel = conv_base, .kernel_projection = .{ .bf16 = conv_proj } },
        .gate_up_proj = try makeQ4(&ctx, &w_arena, &sc_arena, 2 * inter, h, 0xDF23),
        .mlp_down = try makeQ4(&ctx, &w_arena, &sc_arena, h, inter, 0xDF24),
        .mlp_conv = .{ .base_kernel = conv_base, .kernel_projection = .{ .bf16 = conv_proj } },
    }};
    const df2_w_q4: qwen4.drafter_dflash2.DFlash2Weights = .{
        .allocator = alloc,
        .config = df2_cfg,
        .quantized_q4 = true,
        .fc = try makeQ4(&ctx, &w_arena, &sc_arena, h, 5 * h, 0xDF25),
        .hidden_norm = ln_w,
        .norm = ln_w,
        .layers = &q4_layers,
    };

    var k_rings = [_]qs.Tensor{try w_arena.allocTensor(&.{ 2, @intCast(ring_cap), 128 }, .bfloat16)};
    var v_rings = [_]qs.Tensor{try w_arena.allocTensor(&.{ 2, @intCast(ring_cap), 128 }, .bfloat16)};
    var taps: [5]qs.Tensor = undefined;
    for (0..5) |ti| {
        taps[ti] = try w_arena.allocTensor(&.{ 340, h }, .bfloat16);
        fillBf16(taps[ti].hostSlice(u16).?, 0xDF30 + ti * 13, 0.2);
    }

    var slot: qwen4.drafter_dflash2.DFlash2SlotState = .{
        .k_rings = &k_rings,
        .v_rings = &v_rings,
        .prefill_taps = &taps,
        .ring_cap = ring_cap,
        .sliding_window = ring_cap,
    };

    // Phase 1: Append 16 rows -> `splits == 1`, then append 340 rows + 60 rows -> forces circular
    // ring wrap-around (`356 + 60 = 416 > 384`, `first_len = 28, wrap_len = 32`) AND `splits >= 2`!
    for ([_]struct { n: u32, expect_wrap: bool }{
        .{ .n = 16, .expect_wrap = false },
        .{ .n = 340, .expect_wrap = false },
        .{ .n = 60, .expect_wrap = true },
    }) |step| {
        try sc_arena.reset();
        const pos_arr = try sc_arena.allocTensor(&.{2}, .int32);
        pos_arr.hostSlice(i32).?[0] = @intCast(slot.absLen());
        pos_arr.hostSlice(i32).?[1] = @intCast(step.n);
        var sc_cur = qwen4.drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        const plan = try qwen4.drafter_dflash2.encodeAppendContext(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            &sc_cur,
            pos_arr,
            &df2_w_q4,
            &slot,
            &taps,
            step.n,
        );
        enc.end();
        _ = try cb.commitAndWait();
        if (step.expect_wrap) {
            try std.testing.expect(plan.first_len > 0 and plan.wrap_len > 0);
        }
        slot.commitAppendPlan(plan);
    }
    try std.testing.expectEqual(@as(u32, ring_cap), slot.ctx_len);
    try std.testing.expectEqual(@as(u32, 416), slot.absLen());

    // Phase 2: Run `encodeDraftBlock` (`q_len=8`) twice back-to-back with `splits >= 2` and
    // verify 100% bit-exact 2x repeatability, valid vocab IDs, zero non-finite, and `rt_jit == 0`!
    const attn_plan = try qwen4.drafter_dflash2.planDraftAttn(&slot, slot.absLen(), 8, ring_cap);
    try std.testing.expect(attn_plan.splits >= 2);
    var first_ids: [8]i32 = undefined;
    for (0..2) |rep| {
        try sc_arena.reset();
        const q_pos = try sc_arena.allocTensor(&.{1}, .int32);
        q_pos.hostSlice(i32).?[0] = @intCast(slot.absLen());
        const meta_t = try sc_arena.allocTensor(&.{5}, .int32);
        for (0..5) |mi| meta_t.hostSlice(i32).?[mi] = attn_plan.meta[mi];
        const draft_ids = try sc_arena.allocTensor(&.{8}, .int32);
        draft_ids.hostSlice(i32).?[0] = 42;
        for (1..8) |di| draft_ids.hostSlice(i32).?[di] = 777;
        const nf = try sc_arena.allocTensor(&.{1}, .uint32);
        nf.hostSlice(u32).?[0] = 0;

        var sc_cur = qwen4.drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.drafter_dflash2.encodeDraftBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            &sc_cur,
            q_pos,
            meta_t,
            attn_plan,
            &trunk_weights,
            &df2_w_q4,
            trunk_cfg,
            &slot,
            draft_ids,
            8,
            nf,
        );
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 0), nf.hostSlice(u32).?[0]);
        const got = draft_ids.hostSlice(i32).?;
        try std.testing.expectEqual(@as(i32, 42), got[0]);
        for (1..8) |di| {
            try std.testing.expect(got[di] >= 0 and got[di] < vocab);
        }
        if (rep == 0) {
            @memcpy(&first_ids, got[0..8]);
        } else {
            try std.testing.expectEqualSlices(i32, &first_ids, got[0..8]);
        }
    }

    const rt_after = ctx.dev.runtimeCompileCount();
    try std.testing.expectEqual(rt_before, rt_after);
    std.debug.print(
        "[qwen4 DFlash2 Step 1 GPU E2E] PASS (ring wrap + splits={d} + Q4-G64 + DynConv + Q2 LM-head, 2x bit-exact, rt_jit=0): draft_ids={any}\n",
        .{ attn_plan.splits, first_ids },
    );

    // Red-first wiring check for DFlash2 non-Q2 full-vocab fallback (`drafter_dflash2.zig:encodeDraftBlock`):
    // mask all previously drafted tokens `first_ids[1..8]` + padding tail `[1900..vocab)` via `setSuppressMask`.
    {
        var df2_mask_bool: [2048]bool = @splat(false);
        for (1..8) |di| {
            const tid: usize = @intCast(first_ids[di]);
            if (tid < df2_mask_bool.len) df2_mask_bool[tid] = true;
        }
        for (1900..2048) |pi| df2_mask_bool[pi] = true;
        const sm_gpu = try w_arena.allocTensor(&.{vocab}, .uint8);
        var tw_no_q2 = trunk_weights;
        tw_no_q2.lm_head_q2 = null;
        tw_no_q2.suppress_mask_gpu = sm_gpu;
        tw_no_q2.setSuppressMask(&df2_mask_bool, null);
        try std.testing.expect(tw_no_q2.has_suppress_mask);
        try std.testing.expect(tw_no_q2.suppressMaskGpuOpt() != null);

        try sc_arena.reset();
        const q_pos = try sc_arena.allocTensor(&.{1}, .int32);
        q_pos.hostSlice(i32).?[0] = @intCast(slot.absLen());
        const meta_t = try sc_arena.allocTensor(&.{5}, .int32);
        for (0..5) |mi| meta_t.hostSlice(i32).?[mi] = attn_plan.meta[mi];
        const draft_ids = try sc_arena.allocTensor(&.{8}, .int32);
        draft_ids.hostSlice(i32).?[0] = 42;
        for (1..8) |di| draft_ids.hostSlice(i32).?[di] = 777;
        const nf = try sc_arena.allocTensor(&.{1}, .uint32);
        nf.hostSlice(u32).?[0] = 0;

        var sc_cur = qwen4.drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.drafter_dflash2.encodeDraftBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            &sc_cur,
            q_pos,
            meta_t,
            attn_plan,
            &tw_no_q2,
            &df2_w_q4,
            trunk_cfg,
            &slot,
            draft_ids,
            8,
            nf,
        );
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(@as(u32, 0), nf.hostSlice(u32).?[0]);
        for (1..8) |di| {
            const got_id = draft_ids.hostSlice(i32).?[di];
            try std.testing.expect(got_id >= 0 and got_id < vocab);
            try std.testing.expect(!df2_mask_bool[@intCast(got_id)]);
        }
    }
}

test "gpu parity: GDN s62_m62 ConvQkNorm + DecayBetaLinear + Stock matches served plugin 0-ULP (BF16 & F32 state + 65536/65536 BF16 sigmoid)" {
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();

    // 1. Exhaustive 65,536/65,536 BF16 sigmoid bit-identity check (`q4_gdn_mlx_sigmoid_bf16_f32` vs MLX BF16 sigmoid formula).
    {
        var sig_arena = try ctx.createArena(4 * 1024 * 1024);
        defer sig_arena.deinit();
        const a_in = try sig_arena.allocTensor(&.{ 2048, 32 }, .bfloat16);
        const b_in = try sig_arena.allocTensor(&.{ 2048, 32 }, .bfloat16);
        const a_log = try sig_arena.allocTensor(&.{32}, .float32);
        const dt_bias = try sig_arena.allocTensor(&.{32}, .bfloat16);
        const g_out = try sig_arena.allocTensor(&.{ 1, 2048, 32 }, .float32);
        const beta_out = try sig_arena.allocTensor(&.{ 1, 2048, 32 }, .float32);
        @memset(a_in.hostSlice(u16).?, 0);
        @memset(a_log.hostSlice(f32).?, -1.0);
        @memset(dt_bias.hostSlice(u16).?, 0);
        const b_s = b_in.hostSlice(u16).?;
        for (0..65536) |i| b_s[i] = @intCast(i);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeGdnDecayBetaLinear(ctx.dev, &ctx.pipelines, &enc, .{
            .a_in = a_in,
            .b_in = b_in,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .g_out = g_out,
            .beta_out = beta_out,
            .m_rows = 2048,
            .hv = 32,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const got = beta_out.hostSlice(f32).?;
        var sig_diffs: usize = 0;
        var ftz_subnormals: usize = 0;
        for (0..65536) |bits_usize| {
            const bits: u16 = @intCast(bits_usize);
            const x = qs.bf16ToF32(bits);
            if (std.math.isNan(x)) {
                try std.testing.expect(std.math.isNan(got[bits_usize]));
                continue;
            }
            const ex = qs.bf16ToF32(qs.f32ToBf16(@exp(@abs(x))));
            const den = qs.bf16ToF32(qs.f32ToBf16(1.0 + ex));
            const y_b = qs.f32ToBf16(1.0 / den);
            const ref_b = if (x < 0.0) y_b else qs.f32ToBf16(1.0 - qs.bf16ToF32(y_b));
            const got_b = qs.f32ToBf16(got[bits_usize]);
            if (got_b != ref_b) {
                // Apple GPU flushes F32 subnormals (`< 2^-126`) to zero on `1.0f / den` (`x in {-87.5, -88, -88.5}`).
                if (ref_b < 0x0080 and got_b == 0) {
                    ftz_subnormals += 1;
                } else {
                    sig_diffs += 1;
                }
            }
        }
        try std.testing.expectEqual(@as(usize, 0), sig_diffs);
        try std.testing.expect(ftz_subnormals <= 3);
    }

    // 2. End-to-end 0-ULP comparison at `M = 62` (`s62_m62`) vs verbatim served-plugin `gdn_prework.metal` + `gated_delta.fmt.metal`.
    const M: u32 = 62;
    const HK: u32 = 16;
    const HV: u32 = 32;
    const DK: u32 = 128;
    const QKV_DIM: u32 = (2 * HK + HV) * DK;
    const QKV_STRIDE: u32 = 12288;
    const ref_prework_msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\inline float msv_log1p(float x) {
        \\    float xp1 = 1.0f + x;
        \\    if (xp1 == metal::numeric_limits<float>::max()) { return metal::numeric_limits<float>::max(); }
        \\    if (xp1 == 1.0f) { return x; }
        \\    return x * (metal::log(xp1) / (xp1 - 1.0f));
        \\}
        \\kernel void ref_gdn_prework_s62(
        \\    const device bfloat* qkv [[buffer(0)]],
        \\    const device bfloat* conv_state [[buffer(1)]],
        \\    const device bfloat* conv_w [[buffer(2)]],
        \\    const device bfloat* ab [[buffer(3)]],
        \\    const device float* A_log [[buffer(4)]],
        \\    const device bfloat* dt_bias [[buffer(5)]],
        \\    device bfloat* q_out [[buffer(6)]],
        \\    device bfloat* k_out [[buffer(7)]],
        \\    device bfloat* v_out [[buffer(8)]],
        \\    device float* g_out [[buffer(9)]],
        \\    device bfloat* beta_out [[buffer(10)]],
        \\    device bfloat* conv_out [[buffer(11)]],
        \\    uint3 tid_in_tg [[thread_position_in_threadgroup]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]
        \\) {
        \\    constexpr uint HK = 16, HV = 32, DK = 128, DV = 128, NKEEP = 3, C = 8192, QSTRIDE = 12288, seq = 62;
        \\    const uint lane = tid_in_tg.x;
        \\    const uint row = tgid.y;
        \\    const uint logical_head = tgid.z;
        \\    const bool is_q = logical_head < HK;
        \\    const bool is_k = logical_head >= HK && logical_head < 2u * HK;
        \\    const uint head = is_q ? logical_head : (is_k ? logical_head - HK : logical_head - 2u * HK);
        \\    const uint channel_base = is_q ? head * DK : (is_k ? HK * DK + head * DK : 2u * HK * DK + head * DV);
        \\    bfloat activated[4];
        \\    float sumsq = 0.0f;
        \\    for (uint i = 0; i < 4; ++i) {
        \\        uint channel = channel_base + lane * 4u + i;
        \\        float acc = 0.0f;
        \\        for (uint tap = 0; tap < 4; ++tap) {
        \\            uint input_row = row + tap;
        \\            const bfloat xv = input_row < NKEEP
        \\                ? conv_state[input_row * C + channel]
        \\                : qkv[(row + tap - NKEEP) * QSTRIDE + channel];
        \\            acc += float(xv) * float(conv_w[channel * 4u + tap]);
        \\        }
        \\        const bfloat conv = bfloat(acc);
        \\        const bfloat ex = bfloat(metal::precise::exp(metal::fabs(float(conv))));
        \\        const bfloat den = bfloat(1.0f + float(ex));
        \\        const bfloat sy = bfloat(1.0f / float(den));
        \\        const bfloat sig = (float(conv) < 0.0f) ? sy : bfloat(1.0f - float(sy));
        \\        const bfloat act = conv * sig;
        \\        activated[i] = act;
        \\        float value = float(act);
        \\        sumsq += value * value;
        \\    }
        \\    if (is_q || is_k) {
        \\        sumsq = simd_sum(sumsq);
        \\        float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
        \\        const bfloat scale = is_q ? bfloat(1.0f / 128.0f) : bfloat(metal::precise::rsqrt(128.0f));
        \\        uint out_base = (row * HK + head) * DK + lane * 4u;
        \\        for (uint i = 0; i < 4; ++i) {
        \\            const bfloat rms = bfloat(1) * bfloat(float(activated[i]) * inv);
        \\            const bfloat value = scale * rms;
        \\            if (is_q) q_out[out_base + i] = value; else k_out[out_base + i] = value;
        \\        }
        \\    } else {
        \\        uint out_base = (row * HV + head) * DV + lane * 4u;
        \\        for (uint i = 0; i < 4; ++i) v_out[out_base + i] = activated[i];
        \\        if (lane == 0) {
        \\            const bfloat bv = ab[row * 64u + 32u + head];
        \\            const bfloat ex = bfloat(metal::precise::exp(metal::fabs(float(bv))));
        \\            const bfloat den = bfloat(1.0f + float(ex));
        \\            const bfloat by = bfloat(1.0f / float(den));
        \\            beta_out[row * HV + head] = (float(bv) < 0.0f) ? by : bfloat(1.0f - float(by));
        \\            const float apd = float(bfloat(float(ab[row * 64u + head]) + float(dt_bias[head])));
        \\            float sp = msv_log1p(metal::precise::exp(apd));
        \\            float ea = metal::precise::exp(A_log[head]);
        \\            g_out[row * HV + head] = metal::precise::exp(-(ea * sp));
        \\        }
        \\    }
        \\    if (row + NKEEP >= seq) {
        \\        uint state_row = row + NKEEP - seq;
        \\        for (uint i = 0; i < 4; ++i) {
        \\            conv_out[state_row * C + channel_base + lane * 4u + i] = qkv[row * QSTRIDE + channel_base + lane * 4u + i];
        \\        }
        \\    }
        \\}
    ;
    const ref_stock_bf16_msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void ref_gdn_stock_bf16_s62(
        \\    const device bfloat* q [[buffer(0)]],
        \\    const device bfloat* k [[buffer(1)]],
        \\    const device bfloat* v [[buffer(2)]],
        \\    const device float* g [[buffer(3)]],
        \\    const device bfloat* beta [[buffer(4)]],
        \\    const device bfloat* state_in [[buffer(5)]],
        \\    device bfloat* y [[buffer(6)]],
        \\    device bfloat* state_out [[buffer(7)]],
        \\    uint3 tid_in_tg [[thread_position_in_threadgroup]],
        \\    uint3 tid_in_grid [[thread_position_in_grid]],
        \\    uint simd_lane [[thread_index_in_simdgroup]]
        \\) {
        \\    constexpr int Hk = 16, Hv = 32, Dk = 128, Dv = 128, T = 62, n_per_t = 4;
        \\    auto n = tid_in_grid.z;
        \\    auto hv_idx = n % Hv;
        \\    auto hk_idx = hv_idx / (Hv / Hk);
        \\    auto q_ = q + hk_idx * Dk;
        \\    auto k_ = k + hk_idx * Dk;
        \\    auto v_ = v + hv_idx * Dv;
        \\    y += hv_idx * Dv;
        \\    auto dk_idx = tid_in_tg.x;
        \\    auto dv_idx = tid_in_grid.y;
        \\    auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        \\    auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        \\    float state[n_per_t];
        \\    for (int i = 0; i < n_per_t; ++i) state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
        \\    auto g_ = g;
        \\    auto beta_ = beta;
        \\    for (int t = 0; t < T; ++t) {
        \\        float kv_mem = 0.0f;
        \\        for (int i = 0; i < n_per_t; ++i) {
        \\            auto s_idx = n_per_t * dk_idx + i;
        \\            state[i] = state[i] * g_[hv_idx];
        \\            kv_mem += state[i] * k_[s_idx];
        \\        }
        \\        kv_mem = simd_sum(kv_mem);
        \\        auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
        \\        float out = 0.0f;
        \\        for (int i = 0; i < n_per_t; ++i) {
        \\            auto s_idx = n_per_t * dk_idx + i;
        \\            state[i] = state[i] + k_[s_idx] * delta;
        \\            out += state[i] * q_[s_idx];
        \\        }
        \\        out = simd_sum(out);
        \\        if (simd_lane == 0) y[dv_idx] = static_cast<bfloat>(out);
        \\        q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv; g_ += Hv; beta_ += Hv;
        \\    }
        \\    for (int i = 0; i < n_per_t; ++i) o_state[n_per_t * dk_idx + i] = static_cast<bfloat>(state[i]);
        \\}
    ;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const qkv = try arena.allocTensor(&.{ M, QKV_STRIDE }, .bfloat16);
    const ab = try arena.allocTensor(&.{ M, 64 }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ QKV_DIM, 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{HV}, .float32);
    const dt_bias = try arena.allocTensor(&.{HV}, .bfloat16);
    const conv_st_ours = try arena.allocTensor(&.{ 3, QKV_DIM }, .bfloat16);
    const conv_st_ref_in = try arena.allocTensor(&.{ 3, QKV_DIM }, .bfloat16);
    const conv_st_ref_out = try arena.allocTensor(&.{ 3, QKV_DIM }, .bfloat16);

    const q_ours = try arena.allocTensor(&.{ 1, M, HK, DK }, .bfloat16);
    const k_ours = try arena.allocTensor(&.{ 1, M, HK, DK }, .bfloat16);
    const v_ours = try arena.allocTensor(&.{ 1, M, HV, DK }, .bfloat16);
    const g_ours = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const beta_ours = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const y_ours = try arena.allocTensor(&.{ 1, M, HV, DK }, .bfloat16);
    const st_ours = try arena.allocTensor(&.{ 1, HV, DK, DK }, .bfloat16);

    const q_ref = try arena.allocTensor(&.{ 1, M, HK, DK }, .bfloat16);
    const k_ref = try arena.allocTensor(&.{ 1, M, HK, DK }, .bfloat16);
    const v_ref = try arena.allocTensor(&.{ 1, M, HV, DK }, .bfloat16);
    const g_ref = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const beta_ref = try arena.allocTensor(&.{ 1, M, HV }, .bfloat16);
    const y_ref = try arena.allocTensor(&.{ 1, M, HV, DK }, .bfloat16);
    const st_ref_in = try arena.allocTensor(&.{ 1, HV, DK, DK }, .bfloat16);
    const st_ref_out = try arena.allocTensor(&.{ 1, HV, DK, DK }, .bfloat16);

    // Realistic Qwen4 ranges (`conv` in [-4, 4], `a/b` in [-4, 4], `a_log` in [-2, 2], `dt_bias` in [-2, 5])
    var prng = std.Random.DefaultPrng.init(0x5620_0062);
    const rnd = prng.random();
    for (qkv.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 3.5);
    for (ab.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 4.0);
    for (conv_w.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 1.2);
    for (a_log.hostSlice(f32).?) |*x| x.* = -2.0 + rnd.float(f32) * 4.0;
    for (dt_bias.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(-2.0 + rnd.float(f32) * 7.0);
    @memset(conv_st_ours.hostSlice(u16).?, 0);
    @memset(conv_st_ref_in.hostSlice(u16).?, 0);
    @memset(st_ours.hostSlice(u16).?, 0);
    @memset(st_ref_in.hostSlice(u16).?, 0);

    const pso_pre = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "ref_gdn_prework_s62",
        .msl_source = ref_prework_msl,
        .math_mode = .mlx_safe,
    });
    const pso_stock = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "ref_gdn_stock_bf16_s62",
        .msl_source = ref_stock_bf16_msl,
        .math_mode = .mlx_safe,
    });

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv_in = qkv,
        .conv_w = conv_w,
        .conv_state_io = conv_st_ours,
        .q_out = q_ours,
        .k_out = k_ours,
        .v_out = v_ours,
        .m_rows = M,
        .hk = HK,
        .hv = HV,
        .dk = DK,
        .conv_k = 4,
        .eps = 1e-6,
        .qkv_stride = QKV_STRIDE,
    });
    _ = try qwen4_model.dispatch.encodeGdnDecayBetaLinear(ctx.dev, &ctx.pipelines, &enc, .{
        .a_in = ab,
        .b_in = ab,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .g_out = g_ours,
        .beta_out = beta_ours,
        .m_rows = M,
        .hv = HV,
        .a_stride = 64,
        .b_stride = 64,
        .b_off = 32,
    });
    const test_ticket = qs.op_contract.mintTestTicket();
    try enc.bindPipeline(test_ticket, pso_pre);
    try enc.setTensorReadOnly(qkv, 0);
    try enc.setTensorReadOnly(conv_st_ref_in, 1);
    try enc.setTensorReadOnly(conv_w, 2);
    try enc.setTensorReadOnly(ab, 3);
    try enc.setTensorReadOnly(a_log, 4);
    try enc.setTensorReadOnly(dt_bias, 5);
    try enc.setTensor(q_ref, 6);
    try enc.setTensor(k_ref, 7);
    try enc.setTensor(v_ref, 8);
    try enc.setTensor(g_ref, 9);
    try enc.setTensor(beta_ref, 10);
    try enc.setTensor(conv_st_ref_out, 11);
    try enc.launchThreadgroups(test_ticket, .{ 1, M, 2 * HK + HV }, .{ 32, 1, 1 });
    enc.memoryBarrierBuffers();

    _ = try qwen4_model.dispatch.encodeGdnStock(ctx.dev, &ctx.pipelines, &enc, .{
        .q_in = q_ours,
        .k_in = k_ours,
        .v_in = v_ours,
        .g_in = g_ours,
        .beta_in = beta_ours,
        .state_io = st_ours,
        .y_out = y_ours,
        .m_rows = M,
        .hk = HK,
        .hv = HV,
    });
    try enc.bindPipeline(test_ticket, pso_stock);
    try enc.setTensorReadOnly(q_ref, 0);
    try enc.setTensorReadOnly(k_ref, 1);
    try enc.setTensorReadOnly(v_ref, 2);
    try enc.setTensorReadOnly(g_ref, 3);
    try enc.setTensorReadOnly(beta_ref, 4);
    try enc.setTensorReadOnly(st_ref_in, 5);
    try enc.setTensor(y_ref, 6);
    try enc.setTensor(st_ref_out, 7);
    try enc.launchThreadgroups(test_ticket, .{ 1, DK / 4, HV }, .{ 32, 4, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualSlices(u16, conv_st_ref_out.hostSlice(u16).?, conv_st_ours.hostSlice(u16).?);
    try std.testing.expectEqualSlices(u16, q_ref.hostSlice(u16).?, q_ours.hostSlice(u16).?);
    try std.testing.expectEqualSlices(u16, k_ref.hostSlice(u16).?, k_ours.hostSlice(u16).?);
    try std.testing.expectEqualSlices(u16, v_ref.hostSlice(u16).?, v_ours.hostSlice(u16).?);
    for (g_ref.hostSlice(f32).?, g_ours.hostSlice(f32).?) |a, b| {
        try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }
    for (beta_ref.hostSlice(u16).?, beta_ours.hostSlice(f32).?) |a, b| {
        try std.testing.expectEqual(@as(u32, @bitCast(qs.bf16ToF32(a))), @as(u32, @bitCast(b)));
    }
    try std.testing.expectEqualSlices(u16, y_ref.hostSlice(u16).?, y_ours.hostSlice(u16).?);
    try std.testing.expectEqualSlices(u16, st_ref_out.hostSlice(u16).?, st_ours.hostSlice(u16).?);

    // 3. Also verify F32-state `encodeGdnStock` against `qwen4_gdn_stock_bf16` (1-BF16-ULP on state, 0-ULP on y).
    const st_f32 = try arena.allocTensor(&.{ 1, HV, DK, DK }, .float32);
    const y_f32st = try arena.allocTensor(&.{ 1, M, HV, DK }, .bfloat16);
    @memset(st_f32.hostSlice(f32).?, 0.0);
    var cb2 = try ctx.beginCommandBuffer(false);
    defer cb2.release();
    var enc2 = try cb2.beginComputeConcurrent();
    _ = try qwen4_model.dispatch.encodeGdnStock(ctx.dev, &ctx.pipelines, &enc2, .{
        .q_in = q_ours,
        .k_in = k_ours,
        .v_in = v_ours,
        .g_in = g_ours,
        .beta_in = beta_ours,
        .state_io = st_f32,
        .y_out = y_f32st,
        .m_rows = M,
        .hk = HK,
        .hv = HV,
    });
    enc2.end();
    _ = try cb2.commitAndWait();
    try std.testing.expectEqualSlices(u16, y_ref.hostSlice(u16).?, y_f32st.hostSlice(u16).?);
    for (st_ref_out.hostSlice(u16).?, st_f32.hostSlice(f32).?) |bf_ref, f32_got| {
        try std.testing.expectEqual(bf_ref, qs.f32ToBf16(f32_got));
    }
    std.debug.print("[qwen4 GDN s62_m62 0-ULP] PASS: sig=0/65536 q/k/v/g/beta/conv/y/st_bf16/st_f32=0-ULP\n", .{});
}

// The rope of the vector (1 x 32, 0 x 32) is the cosine and sine of each angle. tools/gen_rope_angles_reference.py
// records them from stock MLX 0.33.0.
test "gpu parity: the rope angles of .mlx have stock MLX's bits" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    const probe = try arena.allocTensor(&.{ 1, 1, 1, 64 }, .float32);
    @memset(probe.hostSlice(f32).?[0..32], 1.0);
    @memset(probe.hostSlice(f32).?[32..64], 0.0);
    const angles = try arena.allocTensor(&.{ 1, 1, 1, 64 }, .float32);

    var lines = std.mem.tokenizeScalar(u8, @embedFile("data/rope_angles_mlx_0_33_0.txt"), '\n');
    var positions: usize = 0;
    while (lines.next()) |line| {
        if (line[0] == '#') continue;
        positions += 1;
        var fields = std.mem.tokenizeScalar(u8, line, ' ');
        const pos = try std.fmt.parseInt(i32, fields.next().?, 10);
        @memset(angles.hostSlice(u32).?, 0xDEADBEEF);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, probe, angles, 64, false, 10_000_000.0, 1.0, pos, .mlx);
        enc.end();
        _ = try cb.commitAndWait();
        for (angles.hostSlice(u32).?) |got| {
            try std.testing.expectEqual(try std.fmt.parseInt(u32, fields.next().?, 16), got);
        }
        try std.testing.expect(fields.next() == null);
    }
    try std.testing.expectEqual(@as(usize, 5), positions);
}

test "qwen4 branching-tree verify + 4-subsystem path-gather commit matches sequential decode (GDN + KV/QSA + PLE + logits, rt_jit==0)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // Register embedded AOT served metallib + warm all `.hint8` PSOs to PROVE `rt_jit == 0`!
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture());

    const vocab: usize = 512;
    const cfg = qwen4.served_model.withServedSizes(.{
        .vocab_size = @intCast(vocab),
        .num_hidden_layers = 2, // L0 = GDN + PLE, L1 = Full-Attn
        .max_position_embeddings = 256,
        .full_attention_interval = 2,
        .has_ple = true,
        .ple_layer_idx = 0,
        .ple_conv_kernel = 4,
        .ple = .{
            .ngram_size = 3,
            .heads_per_ngram = 4,
            .ngram_vocab_size_base = 1024,
            .divisible_by = 512,
            .split_parts = 1,
            .seed = 10007,
        },
        .gdn_state_f32 = qwen4.config.gdnStateF32ForTrunk(.hint8),
        .hint8 = .{
            .is_hint4l_experts = true,
            .block_size = 256,
            .hadamard = 256,
        },
    });
    const ctx_win: u32 = 256;

    const Helpers = struct {
        fn fillI8(t: qs.Tensor, seed: u64) void {
            var rng = std.Random.DefaultPrng.init(seed);
            const r = rng.random();
            for (t.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -32, 32));
        }
        fn fillU8(t: qs.Tensor, seed: u64) void {
            var rng = std.Random.DefaultPrng.init(seed);
            const r = rng.random();
            r.bytes(t.hostSlice(u8).?);
        }
        fn fillU64(t: qs.Tensor, seed: u64) void {
            var rng = std.Random.DefaultPrng.init(seed);
            const r = rng.random();
            for (t.hostSlice(u64).?) |*v| v.* = r.int(u64);
        }
        fn fillF32(t: qs.Tensor, val: f32) void {
            @memset(t.hostSlice(f32).?, val);
        }
        fn fillBf16Const(t: qs.Tensor, val: f32) void {
            @memset(t.hostSlice(u16).?, qs.f32ToBf16(val));
        }
        fn allocH8(a: *qs.Arena, n: i32, k: i32, seed: u64, sc: f32) !qwen4.model_weights.LinearTensor {
            const wq = try a.allocTensor(&.{ n, k }, .int8);
            const ws = try a.allocTensor(&.{ @divExact(k, 256), n }, .float32);
            fillI8(wq, seed);
            fillF32(ws, sc);
            return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
        }
        fn allocBf(a: *qs.Arena, n: i32, k: i32, seed: u64, sc: f32) !qwen4.model_weights.LinearTensor {
            const w = try a.allocTensor(&.{ n, k }, .bfloat16);
            fillBf16(w.hostSlice(u16).?, seed, sc);
            return .{ .bf16 = w };
        }
        fn makeHc(a: *qs.Arena, with_inj: bool, seed: u64) !qwen4.model_weights.HcTensorBlock {
            const norm = try a.allocTensor(&.{ 4, 2048 }, .bfloat16);
            fillBf16Const(norm, 1.0);
            const down = try allocH8(a, 256, 8192, seed + 1, 0.002);
            const up = try allocH8(a, 8192, 256, seed + 2, 0.002);
            const jhs_q = try a.allocTensor(&.{ 2048, 4, 256 }, .int8);
            const jhs_s = try a.allocTensor(&.{ 2048, 4 }, .float32);
            const src_q = up.hint8.w_q.hostSlice(i8).?;
            const dst_q = jhs_q.hostSlice(i8).?;
            const src_s = up.hint8.w_s.hostSlice(f32).?;
            const dst_s = jhs_s.hostSlice(f32).?;
            for (0..4) |s_i| {
                for (0..2048) |j_i| {
                    const sr = s_i * 2048 + j_i;
                    const dr = j_i * 4 + s_i;
                    @memcpy(dst_q[dr * 256 .. (dr + 1) * 256], src_q[sr * 256 .. (sr + 1) * 256]);
                    dst_s[dr] = src_s[sr];
                }
            }
            var inj: ?qwen4.model_weights.LinearTensor = null;
            var inj_t: ?qwen4.quickweights.WeightKN = null;
            if (with_inj) {
                const ij = try allocBf(a, 4, 8192, seed + 3, 0.04);
                const it = try a.allocTensor(&.{ 8192, 4 }, .bfloat16);
                const is = ij.bf16.hostSlice(u16).?;
                const id = it.hostSlice(u16).?;
                for (0..4) |r| {
                    for (0..8192) |c| id[c * 4 + r] = is[r * 8192 + c];
                }
                inj = ij;
                inj_t = .{ .raw = it };
            }
            return .{
                .hc_norm = norm,
                .down = down,
                .up = up,
                .inject = inj,
                .up_jhs_q = jhs_q,
                .up_jhs_s = jhs_s,
                .inject_t = inj_t,
            };
        }
    };

    var w_arena = try ctx.createArena(768 * 1024 * 1024);
    defer w_arena.deinit();

    const embed_t = try w_arena.allocTensor(&.{ @intCast(vocab), 2048 }, .bfloat16);
    fillBf16(embed_t.hostSlice(u16).?, 0xB701, 0.25);
    const lm_head = try Helpers.allocH8(&w_arena, @intCast(vocab), 2048, 0xB702, 0.0012);
    const hc_attn = try Helpers.makeHc(&w_arena, true, 0xB710);
    const hc_mlp = try Helpers.makeHc(&w_arena, true, 0xB720);
    const final_mixer = try Helpers.makeHc(&w_arena, false, 0xB730);

    // GDN block (Layer 0) with exact joined QKVZ and AB_T
    const gdn_qkvz = try Helpers.allocH8(&w_arena, 12288, 2048, 0xB801, 0.0025);
    const gdn_qkv = try Helpers.allocH8(&w_arena, 8192, 2048, 0xB801, 0.0025);
    const gdn_z = try Helpers.allocH8(&w_arena, 4096, 2048, 0xB802, 0.0025);
    @memcpy(gdn_qkvz.hint8.w_q.hostSlice(i8).?[0 .. 8192 * 2048], gdn_qkv.hint8.w_q.hostSlice(i8).?);
    @memcpy(gdn_qkvz.hint8.w_q.hostSlice(i8).?[8192 * 2048 ..], gdn_z.hint8.w_q.hostSlice(i8).?);
    const gdn_ab = try Helpers.allocBf(&w_arena, 64, 2048, 0xB803, 0.04);
    const gdn_a = try Helpers.allocBf(&w_arena, 32, 2048, 0xB803, 0.04);
    const gdn_b = try Helpers.allocBf(&w_arena, 32, 2048, 0xB804, 0.04);
    @memcpy(gdn_ab.bf16.hostSlice(u16).?[0 .. 32 * 2048], gdn_a.bf16.hostSlice(u16).?);
    @memcpy(gdn_ab.bf16.hostSlice(u16).?[32 * 2048 ..], gdn_b.bf16.hostSlice(u16).?);
    const gdn_ab_t = try w_arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
    {
        const s = gdn_ab.bf16.hostSlice(u16).?;
        const d = gdn_ab_t.hostSlice(u16).?;
        for (0..64) |r| {
            for (0..2048) |c| d[c * 64 + r] = s[r * 2048 + c];
        }
    }
    const gdn_conv = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    fillBf16(gdn_conv.hostSlice(u16).?, 0xB805, 0.15);
    const gdn_alog_f32 = try w_arena.allocTensor(&.{32}, .float32);
    const gdn_alog_bf16 = try w_arena.allocTensor(&.{32}, .bfloat16);
    Helpers.fillF32(gdn_alog_f32, -0.25);
    Helpers.fillBf16Const(gdn_alog_bf16, -0.25);
    const gdn_dt = try w_arena.allocTensor(&.{32}, .bfloat16);
    Helpers.fillBf16Const(gdn_dt, 0.1);
    const gdn_nw = try w_arena.allocTensor(&.{128}, .bfloat16);
    Helpers.fillBf16Const(gdn_nw, 1.0);
    const gdn_block: qwen4.model_weights.GdnTensorBlock = .{
        .in_proj_qkv = gdn_qkv,
        .in_proj_z = gdn_z,
        .in_proj_a = gdn_a,
        .in_proj_b = gdn_b,
        .in_proj_qkvz = gdn_qkvz,
        .in_proj_ab = gdn_ab,
        .in_proj_ab_t = .{ .raw = gdn_ab_t },
        .out_proj = try Helpers.allocH8(&w_arena, 2048, 4096, 0xB806, 0.0025),
        .conv1d_w = gdn_conv,
        .a_log = gdn_alog_f32,
        .a_log_bf16 = gdn_alog_bf16,
        .dt_bias = gdn_dt,
        .norm_w = gdn_nw,
    };

    // Full-Attn block (Layer 1) with exact joined QKVI
    const jqkvi = try Helpers.allocH8(&w_arena, 9856, 2048, 0xB901, 0.0025);
    const q_p = try Helpers.allocH8(&w_arena, 8192, 2048, 0xB910, 0.0025);
    const k_p = try Helpers.allocH8(&w_arena, 512, 2048, 0xB911, 0.0025);
    const v_p = try Helpers.allocH8(&w_arena, 512, 2048, 0xB912, 0.0025);
    const idx_p = try Helpers.allocH8(&w_arena, 640, 2048, 0xB913, 0.0025);
    {
        const dst = jqkvi.hint8.w_q.hostSlice(i8).?;
        @memcpy(dst[0 .. 8192 * 2048], q_p.hint8.w_q.hostSlice(i8).?);
        @memcpy(dst[8192 * 2048 .. 8704 * 2048], k_p.hint8.w_q.hostSlice(i8).?);
        @memcpy(dst[8704 * 2048 .. 9216 * 2048], v_p.hint8.w_q.hostSlice(i8).?);
        @memcpy(dst[9216 * 2048 .. 9856 * 2048], idx_p.hint8.w_q.hostSlice(i8).?);
    }
    const qn = try w_arena.allocTensor(&.{256}, .bfloat16);
    const kn = try w_arena.allocTensor(&.{256}, .bfloat16);
    const iqn = try w_arena.allocTensor(&.{128}, .bfloat16);
    const ikn = try w_arena.allocTensor(&.{128}, .bfloat16);
    Helpers.fillBf16Const(qn, 1.0);
    Helpers.fillBf16Const(kn, 1.0);
    Helpers.fillBf16Const(iqn, 1.0);
    Helpers.fillBf16Const(ikn, 1.0);
    const full_block: qwen4.model_weights.FullAttnTensorBlock = .{
        .q_proj = q_p,
        .k_proj = k_p,
        .v_proj = v_p,
        .o_proj = try Helpers.allocH8(&w_arena, 2048, 4096, 0xB914, 0.0025),
        .q_norm = qn,
        .k_norm = kn,
        .idx_qk = idx_p,
        .idx_q_norm = iqn,
        .idx_k_norm = ikn,
        .joined_qkvi = jqkvi,
    };

    // Shared HINT4L MoE block (E=256, I=512, H=2048)
    const gu_w = try w_arena.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
    const gu_m = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .uint64);
    const gu_s = try w_arena.allocTensor(&.{ 256, 8, 1024 }, .float32);
    const gu_s_enb = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
    const dn_w = try w_arena.allocTensor(&.{ 256, 2048, 256 }, .uint8);
    const dn_m = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .uint64);
    const dn_s = try w_arena.allocTensor(&.{ 256, 2, 2048 }, .float32);
    const dn_s_enb = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
    Helpers.fillU8(gu_w, 0xBA01);
    Helpers.fillU64(gu_m, 0xBA02);
    Helpers.fillF32(gu_s, 0.0015);
    Helpers.fillF32(gu_s_enb, 0.0015);
    Helpers.fillU8(dn_w, 0xBA03);
    Helpers.fillU64(dn_m, 0xBA04);
    Helpers.fillF32(dn_s, 0.0015);
    Helpers.fillF32(dn_s_enb, 0.0015);

    // Zero router weights guarantee deterministic top-8 expert selection (experts 0..7) so synthetic
    // random-weight tests cannot suffer artificial 1-ULP top-8 tie-flips between `m=1` sequential
    // decode and `m=8` branching-tree verify while still exercising all 8 routed experts + shared expert.
    const router = try Helpers.allocBf(&w_arena, 256, 2048, 0xBA10, 0.04);
    @memset(router.bf16.hostSlice(u16).?, 0);
    const r_q = try w_arena.allocTensor(&.{ 256, 2048 }, .int8);
    const r_s = try w_arena.allocTensor(&.{ 8, 256 }, .float32);
    const seg_bf = try Helpers.allocBf(&w_arena, 1, 2048, 0xBA11, 0.04);
    const sg_rot = try w_arena.allocTensor(&.{2048}, .float32);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try @import("turbonax_quant").encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = router.bf16, .q = r_q, .s = r_s, .variant = .r1 });
        _ = try @import("turbonax_quant").encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
            .x = seg_bf.bf16,
            .x_rot = try qs.Tensor.initContiguous(sg_rot.mtlBuf(), sg_rot.byteOffset(), sg_rot.hostPtr(), &.{ 1, 2048 }, .float32),
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const sh_g = try Helpers.allocH8(&w_arena, 512, 2048, 0xBA20, 0.0025);
    const sh_u = try Helpers.allocH8(&w_arena, 512, 2048, 0xBA21, 0.0025);
    const sh_gu = try Helpers.allocH8(&w_arena, 1024, 2048, 0xBA20, 0.0025);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[0 .. 512 * 2048], sh_g.hint8.w_q.hostSlice(i8).?);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[512 * 2048 ..], sh_u.hint8.w_q.hostSlice(i8).?);
    const moe_block: qwen4.model_weights.MoeTensorBlock = .{
        .router = router,
        .router_q = r_q,
        .router_s = r_s,
        .sg_rot_f32 = sg_rot,
        .experts = .{ .hint4l = .{
            .gu_w = gu_w,
            .gu_m = gu_m,
            .gu_s = gu_s,
            .gu_s_enb = gu_s_enb,
            .gu_w_i8 = null,
            .dn_w = dn_w,
            .dn_m = dn_m,
            .dn_s = dn_s,
            .dn_s_enb = dn_s_enb,
            .dn_w_i8 = null,
        } },
        .shared_gate = sh_g,
        .shared_up = sh_u,
        .shared_gate_up = sh_gu,
        .shared_down = try Helpers.allocH8(&w_arena, 2048, 512, 0xBA22, 0.0025),
        .shared_expert_gate = seg_bf,
    };

    // PLE block (Layer 0, K=4, D=3, emb_dim=1024)
    const ple_nh = try qwen4.ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );
    const ple_emb_dim: i32 = @intCast(ple_nh.n_heads * 128); // 8 * 128 = 1024
    const ple_kp = try Helpers.allocH8(&w_arena, 8192, ple_emb_dim, 0xBB01, 0.0025);
    const ple_vp = try Helpers.allocH8(&w_arena, 2048, ple_emb_dim, 0xBB02, 0.0025);
    const ple_jkv = try Helpers.allocH8(&w_arena, 10240, ple_emb_dim, 0xBB01, 0.0025);
    @memcpy(ple_jkv.hint8.w_q.hostSlice(i8).?[0 .. 8192 * @as(usize, @intCast(ple_emb_dim))], ple_kp.hint8.w_q.hostSlice(i8).?);
    @memcpy(ple_jkv.hint8.w_q.hostSlice(i8).?[8192 * @as(usize, @intCast(ple_emb_dim)) ..], ple_vp.hint8.w_q.hostSlice(i8).?);
    const ple_nk = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nq = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nc = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_cw = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    Helpers.fillBf16Const(ple_nk, 1.0);
    Helpers.fillBf16Const(ple_nq, 1.0);
    Helpers.fillBf16Const(ple_nc, 1.0);
    fillBf16(ple_cw.hostSlice(u16).?, 0xBB03, 0.12);
    const ple_block: qwen4.model_weights.PleLayerTensors = .{
        .key_proj = ple_kp,
        .value_proj = ple_vp,
        .joined_kv = ple_jkv,
        .norm_key = ple_nk,
        .norm_query = ple_nq,
        .norm_conv = ple_nc,
        .conv_w = ple_cw,
    };

    const ple_pages: i32 = @intCast((@as(usize, @intCast(ple_nh.total_rows)) * 256 + 4095) / 4096);
    const ple_tbl = try w_arena.allocTensor(&.{ ple_pages, 512 }, .uint64);
    fillBf16(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(ple_tbl.hostSlice(u64).?)), 0xBB10, 0.08);

    const layers = try alloc.alloc(qwen4.model_weights.LayerTensors, 2);
    layers[0] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = ple_block };
    layers[1] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .full = full_block }, .moe = moe_block, .ple = null };

    const gdn_qs = try w_arena.allocTensor(&.{1}, .bfloat16);
    const gdn_ks = try w_arena.allocTensor(&.{1}, .bfloat16);
    Helpers.fillBf16Const(gdn_qs, 1.0 / 128.0);
    Helpers.fillBf16Const(gdn_ks, 1.0 / @sqrt(128.0));

    var weights: qwen4.model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = embed_t },
        .lm_head = lm_head,
        .final_mixer = final_mixer,
        .layers = layers,
        .gdn_q_scale_bf16 = gdn_qs,
        .gdn_k_scale_bf16 = gdn_ks,
        .ple_table = ple_tbl,
        .ple_format = .bf16,
        .ple_row_bytes = 256,
    };
    defer weights.deinit();

    const fast_caps = qwen4.routes.forward_dataflow.FastWeightCaps.fromWeights(&weights, true);
    const scratch_bytes = qwen4.routes.forward_dataflow.computeExecutorScratchBytesWithCaps(
        cfg,
        .hint8,
        ctx_win,
        8,
        8,
        32,
        16,
        128,
        512,
        @intCast(ple_emb_dim),
        4,
        true,
        ple_nh.n_heads,
        fast_caps,
    );
    var state_arena = try ctx.createArena(64 * 1024 * 1024);
    defer state_arena.deinit();
    var sc_arena = try ctx.createArena(@intCast(scratch_bytes));
    defer sc_arena.deinit();

    const rt_before = ctx.dev.runtimeCompileCount();

    // Reference 8-node branching tree & non-sequential path `[0, 2, 5, 7]`
    const tree_tokens = [_]u32{ 101, 201, 202, 301, 302, 303, 401, 402 };
    const tree_parents = [_]i16{ -1, 0, 0, 1, 1, 2, 3, 5 };
    const tree = try qwen4.spec_tree.SpecTree.fromNodes(&tree_tokens, &tree_parents);
    try std.testing.expect(!tree.isLinearChain());
    const path = [_]u16{ 0, 2, 5, 7 };

    // ── Part 1: Direct `PleTreeConvAddCore` GPU parity vs scalar F32 reference on the 8-node tree ──
    {
        const w_nodes: u32 = 8;
        const ch: u32 = 8192;
        const k_size: u32 = 4;
        const state_len: u32 = 9; // (4 - 1) * 3
        try sc_arena.reset();
        const conv_cat = try sc_arena.allocTensor(&.{ @intCast(state_len + w_nodes), @intCast(ch) }, .bfloat16);
        const conv_w = try sc_arena.allocTensor(&.{ @intCast(ch), @intCast(k_size) }, .bfloat16);
        const tap_idx = try sc_arena.allocTensor(&.{@intCast(w_nodes * k_size)}, .int32);
        const gv = try sc_arena.allocTensor(&.{ @intCast(w_nodes), @intCast(ch) }, .bfloat16);
        const stream_in = try sc_arena.allocTensor(&.{ @intCast(w_nodes), @intCast(ch) }, .bfloat16);
        const out_gpu = try sc_arena.allocTensor(&.{ @intCast(w_nodes), @intCast(ch) }, .bfloat16);
        fillBf16(conv_cat.hostSlice(u16).?, 0xBC01, 0.6);
        fillBf16(conv_w.hostSlice(u16).?, 0xBC02, 0.3);
        fillBf16(gv.hostSlice(u16).?, 0xBC03, 0.5);
        fillBf16(stream_in.hostSlice(u16).?, 0xBC04, 0.8);
        tree.fillPleConvTaps(tap_idx.hostSlice(i32).?, state_len, k_size, 3);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodePleTreeConvAdd(ctx.dev, &ctx.pipelines, &enc, .{
            .conv_cat = conv_cat,
            .conv_w = conv_w,
            .tap_idx = tap_idx,
            .gv = gv,
            .stream_in = stream_in,
            .out = out_gpu,
            .src_rows = state_len + w_nodes,
            .w_nodes = w_nodes,
            .ch = ch,
            .k_size = k_size,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const cat_s = conv_cat.hostSlice(u16).?;
        const cw_s = conv_w.hostSlice(u16).?;
        const tap_s = tap_idx.hostSlice(i32).?;
        const gv_s = gv.hostSlice(u16).?;
        const st_s = stream_in.hostSlice(u16).?;
        const out_s = out_gpu.hostSlice(u16).?;
        var ple_max_ulp: u32 = 0;
        var ple_max_abs: f32 = 0.0;
        for (0..w_nodes) |r| {
            for (0..ch) |c| {
                var acc: f32 = 0.0;
                for (0..k_size) |k| {
                    const row_i: usize = @intCast(tap_s[r * k_size + k]);
                    acc = @mulAdd(f32, qs.bf16ToF32(cat_s[row_i * ch + c]), qs.bf16ToF32(cw_s[c * k_size + k]), acc);
                }
                const conv_bf: f32 = qs.bf16ToF32(qs.f32ToBf16(acc));
                const sig: f32 = qs.bf16ToF32(qs.f32ToBf16(1.0 / (1.0 + @exp(-conv_bf))));
                const conv_act: f32 = qs.bf16ToF32(qs.f32ToBf16(conv_bf * sig));
                const flat = r * ch + c;
                const addend: f32 = qs.bf16ToF32(qs.f32ToBf16(qs.bf16ToF32(gv_s[flat]) + conv_act));
                const ref_u16: u16 = qs.f32ToBf16(qs.bf16ToF32(st_s[flat]) + addend);
                const got_u16: u16 = out_s[flat];
                const ord_r: u32 = if ((ref_u16 & 0x8000) != 0) @as(u32, ~ref_u16) else @as(u32, ref_u16 ^ 0x8000);
                const ord_g: u32 = if ((got_u16 & 0x8000) != 0) @as(u32, ~got_u16) else @as(u32, got_u16 ^ 0x8000);
                const d_u: u32 = if (ord_g >= ord_r) ord_g - ord_r else ord_r - ord_g;
                if (d_u > ple_max_ulp) ple_max_ulp = d_u;
                const d_abs = @abs(qs.bf16ToF32(got_u16) - qs.bf16ToF32(ref_u16));
                if (d_abs > ple_max_abs) ple_max_abs = d_abs;
            }
        }
        try std.testing.expect(ple_max_ulp <= 1);
        try std.testing.expect(ple_max_abs < 1e-3);
    }

    // ── Part 2: Full 2-layer branching-tree verify vs sequential decode on TWO independent slots ──
    const SlotBundle = struct {
        gdn_st: [1]qwen4.quickweights.GdnStateDvDk,
        gdn_st_alt: [1]qwen4.quickweights.GdnStateDvDk,
        gdn_cv: [1]qs.Tensor,
        gdn_cv_alt: [1]qs.Tensor,
        gdn_pk: [1]qs.Tensor,
        gdn_pv: [1]qs.Tensor,
        gdn_pg: [1]qs.Tensor,
        gdn_ci: [1]qs.Tensor,
        kvk: [1]qs.Tensor,
        kvv: [1]qs.Tensor,
        qkp: [1]qs.Tensor,
        qkt: [1]qs.Tensor,
        qtl: [1]u32,
        qnb: [1]u32,
        ck: [1]qs.Tensor,
        cv: [1]qs.Tensor,
        ckr: [1]qs.Tensor,
        ple_cs: qs.Tensor,
        ple_cat: qs.Tensor,
        logits: qs.Tensor,
        vh_stream: qs.Tensor,

        fn init(a: *qs.Arena, cw: u32, v_sz: usize) !@This() {
            var self: @This() = .{
                .gdn_st = .{.{ .raw = try a.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) }},
                .gdn_st_alt = .{.{ .raw = try a.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) }},
                .gdn_cv = .{try a.allocTensor(&.{ 3, 8192 }, .bfloat16)},
                .gdn_cv_alt = .{try a.allocTensor(&.{ 3, 8192 }, .bfloat16)},
                .gdn_pk = .{try a.allocTensor(&.{ 8, 16, 128 }, .float32)},
                .gdn_pv = .{try a.allocTensor(&.{ 8, 32, 128 }, .float32)},
                .gdn_pg = .{try a.allocTensor(&.{ 8, 32, 2 }, .float32)},
                .gdn_ci = .{try a.allocTensor(&.{ 11, 8192 }, .bfloat16)},
                .kvk = .{try a.allocTensor(&.{ 1, 2, @intCast(cw), 256 }, .bfloat16)},
                .kvv = .{try a.allocTensor(&.{ 1, 2, @intCast(cw), 256 }, .bfloat16)},
                .qkp = .{try a.allocTensor(&.{ @intCast(cw / 4), 128 }, .bfloat16)},
                .qkt = .{try a.allocTensor(&.{ 4, 128 }, .bfloat16)},
                .qtl = .{0},
                .qnb = .{0},
                .ck = .{try a.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)},
                .cv = .{try a.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)},
                .ckr = .{try a.allocTensor(&.{ 8, 128 }, .bfloat16)},
                .ple_cs = try a.allocTensor(&.{ 1, 9, 8192 }, .bfloat16),
                .ple_cat = try a.allocTensor(&.{ 1, 17, 8192 }, .bfloat16),
                .logits = try a.allocTensor(&.{ 8, @intCast(v_sz) }, .float32),
                .vh_stream = try a.allocTensor(&.{ 8, 8192 }, .bfloat16),
            };
            @memset(self.gdn_st[0].raw.hostSlice(u16).?, 0);
            @memset(self.gdn_st_alt[0].raw.hostSlice(u16).?, 0);
            @memset(self.gdn_cv[0].hostSlice(u16).?, 0);
            @memset(self.gdn_cv_alt[0].hostSlice(u16).?, 0);
            @memset(self.kvk[0].hostSlice(u16).?, 0);
            @memset(self.kvv[0].hostSlice(u16).?, 0);
            @memset(self.qkp[0].hostSlice(u16).?, 0);
            @memset(self.qkt[0].hostSlice(u16).?, 0);
            @memset(self.ple_cs.hostSlice(u16).?, 0);
            return self;
        }

        fn toSlotState(self: *@This(), with_vc: bool) qwen4.routes.forward_dataflow.SlotDataflowState {
            return .{
                .gdn_states = &self.gdn_st,
                .gdn_conv_states = &self.gdn_cv,
                .gdn_states_alt = &self.gdn_st_alt,
                .gdn_conv_states_alt = &self.gdn_cv_alt,
                .gdn_buf_idx = @splat(0),
                .kv_k_caches = &self.kvk,
                .kv_v_caches = &self.kvv,
                .qsa_k_pools = &self.qkp,
                .qsa_k_raw_tails = &self.qkt,
                .qsa_k_tail_lens = &self.qtl,
                .qsa_nb_cached = &self.qnb,
                .ple_conv_state = self.ple_cs,
                .ple_conv_valid = false,
                .kv_pos = 0,
                .logits_f32 = self.logits,
                .verify_capture = if (with_vc) .{
                    .gdn_pk = &self.gdn_pk,
                    .gdn_pv = &self.gdn_pv,
                    .gdn_pg = &self.gdn_pg,
                    .gdn_conv_in = &self.gdn_ci,
                    .attn_cand_k = &self.ck,
                    .attn_cand_v = &self.cv,
                    .attn_cand_kraw = &self.ckr,
                    .ple_conv_cat = self.ple_cat,
                    .verify_h_stream = self.vh_stream,
                    .has_verify_h_stream = true,
                } else null,
            };
        }
    };

    var sb_seq = try SlotBundle.init(&state_arena, ctx_win, vocab);
    var sb_tree = try SlotBundle.init(&state_arena, ctx_win, vocab);
    var slot_seq = sb_seq.toSlotState(false);
    var slot_tree = sb_tree.toSlotState(true);

    const prompt = [_]u32{ 11, 22, 33, 44 };
    var tel_pf: qwen4.call_telemetry.CallTelemetry = .{};
    _ = try qwen4.routes.forward_dataflow.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &sc_arena, &weights, cfg, .hint8, .prefill, &prompt, &slot_seq, true, null, &ple_nh, &tel_pf);
    _ = try qwen4.routes.forward_dataflow.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &sc_arena, &weights, cfg, .hint8, .prefill, &prompt, &slot_tree, true, null, &ple_nh, &tel_pf);
    try std.testing.expectEqual(@as(u32, 4), slot_seq.kv_pos);
    try std.testing.expectEqual(@as(u32, 4), slot_tree.kv_pos);
    // Identical prefill logits bit-for-bit across the two slots
    {
        const lp_s = slot_seq.logits_f32.hostSlice(f32).?[0..vocab];
        const lp_t = slot_tree.logits_f32.hostSlice(f32).?[0..vocab];
        for (lp_s, lp_t) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }

    // Verify 8-node branching tree on `slot_tree` (read-only!)
    const gdn_idx_pre = slot_tree.gdn_buf_idx;
    var tel_tree: qwen4.call_telemetry.CallTelemetry = .{};
    _ = try qwen4.routes.forward_dataflow.executeForwardStepTree(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &sc_arena,
        &weights,
        cfg,
        .hint8,
        .tree_verify,
        tree.tokens[0..tree.len],
        &tree,
        &slot_tree,
        true,
        null,
        &ple_nh,
        &tel_tree,
    );
    try std.testing.expectEqual(@as(u32, 4), slot_tree.kv_pos);
    try std.testing.expectEqual(gdn_idx_pre, slot_tree.gdn_buf_idx);
    try std.testing.expect(slot_tree.verify_capture.?.gdn_replay_valid);

    // Run sequential 1-token `.decode_batch` steps on `slot_seq` for non-sequential path `[0, 2, 5, 7]`
    var seq_logits: [4][vocab]f32 = undefined;
    for (path, 0..) |node, pi| {
        const one_tok = [_]u32{tree.tokens[node]};
        var tel_sq: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &sc_arena, &weights, cfg, .hint8, .decode_batch, &one_tok, &slot_seq, true, null, &ple_nh, &tel_sq);
        @memcpy(&seq_logits[pi], slot_seq.logits_f32.hostSlice(f32).?[0..vocab]);
    }

    // Compare `slot_tree` verify logits at row `node` vs `slot_seq` sequential decode logits at step `pi`!
    const tree_lp_all = slot_tree.logits_f32.hostSlice(f32).?;
    var overall_max_abs: f32 = 0.0;
    for (path, 0..) |node, pi| {
        const tree_row = tree_lp_all[@as(usize, node) * vocab .. (@as(usize, node) + 1) * vocab];
        const seq_row = seq_logits[pi][0..vocab];
        var row_max_abs: f32 = 0.0;
        for (tree_row, seq_row) |tv, sv| {
            const d = @abs(tv - sv);
            if (d > row_max_abs) row_max_abs = d;
        }
        if (row_max_abs > overall_max_abs) overall_max_abs = row_max_abs;
        try std.testing.expect(row_max_abs < 8e-2);
        try std.testing.expectEqual(argmaxF32Slice(seq_row), argmaxF32Slice(tree_row));
    }

    // ── Part 3: 4-subsystem path-gather commit on `slot_tree` + follow-up decode parity ──
    {
        try sc_arena.reset();
        const path_t = try sc_arena.allocTensor(&.{4}, .int32);
        for (path, 0..) |node, pi| path_t.hostSlice(i32).?[pi] = @intCast(node);
        const n_path_t = try sc_arena.allocTensor(&.{1}, .int32);
        n_path_t.hostSlice(i32).?[0] = 4;
        const conv_rows_t = try sc_arena.allocTensor(&.{3}, .int32);
        // Last 3 nodes of accepted path `[0, 2, 5, 7]` are `[2, 5, 7]` -> rows `[3+2, 3+5, 3+7]` in `gdn_conv_in`
        conv_rows_t.hostSlice(i32).?[0] = 3 + @as(i32, path[1]);
        conv_rows_t.hostSlice(i32).?[1] = 3 + @as(i32, path[2]);
        conv_rows_t.hostSlice(i32).?[2] = 3 + @as(i32, path[3]);

        const kraw_dst = try sc_arena.allocTensor(&.{ 4, 128 }, .bfloat16);
        const ple_rows_t = try sc_arena.allocTensor(&.{9}, .int32);
        const ple_src_rows = [_]i32{ 4, 5, 6, 7, 8, 9 + @as(i32, path[0]), 9 + @as(i32, path[1]), 9 + @as(i32, path[2]), 9 + @as(i32, path[3]) };
        @memcpy(ple_rows_t.hostSlice(i32).?, &ple_src_rows);

        const st_in = if (slot_tree.gdnBufIdx(0) == 1) slot_tree.gdn_states_alt.?[0].raw else slot_tree.gdn_states[0].raw;
        const st_out = if (slot_tree.gdnBufIdx(0) == 0) slot_tree.gdn_states_alt.?[0].raw else slot_tree.gdn_states[0].raw;
        const co_raw = if (slot_tree.gdnBufIdx(0) == 0) slot_tree.gdn_conv_states_alt.?[0] else slot_tree.gdn_conv_states[0];
        const vc = &slot_tree.verify_capture.?;
        var pk_v = try qs.Tensor.initContiguous(vc.gdn_pk[0].mtlBuf(), vc.gdn_pk[0].byteOffset(), vc.gdn_pk[0].hostPtr(), &.{ 8, 16, 128 }, .float32);
        pk_v.owner = vc.gdn_pk[0].owner;
        var pv_v = try qs.Tensor.initContiguous(vc.gdn_pv[0].mtlBuf(), vc.gdn_pv[0].byteOffset(), vc.gdn_pv[0].hostPtr(), &.{ 8, 32, 128 }, .float32);
        pv_v.owner = vc.gdn_pv[0].owner;
        var pg_v = try qs.Tensor.initContiguous(vc.gdn_pg[0].mtlBuf(), vc.gdn_pg[0].byteOffset(), vc.gdn_pg[0].hostPtr(), &.{ 8, 32, 2 }, .float32);
        pg_v.owner = vc.gdn_pg[0].owner;
        var ci_v = try qs.Tensor.initContiguous(vc.gdn_conv_in[0].mtlBuf(), vc.gdn_conv_in[0].byteOffset(), vc.gdn_conv_in[0].hostPtr(), &.{ 1, 11, 8192 }, .bfloat16);
        ci_v.owner = vc.gdn_conv_in[0].owner;
        var co_v = try qs.Tensor.initContiguous(co_raw.mtlBuf(), co_raw.byteOffset(), co_raw.hostPtr(), &.{ 1, 3, 8192 }, .bfloat16);
        co_v.owner = co_raw.owner;

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        // Wave 1 (ALL concurrent, zero intermediate barriers):
        // 1) GDN non-sequential path replay
        _ = try turbonax_gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &enc, .{
            .state_in = st_in,
            .pk = pk_v,
            .pv = pv_v,
            .pg = pg_v,
            .path = path_t,
            .n_path = n_path_t,
            .conv_in = ci_v,
            .conv_rows = conv_rows_t,
            .state_out = st_out,
            .conv_out = co_v,
        });
        // 2) Full-Attn KV + kraw single-dispatch KGDAG path-gather & append (`[0, 2, 5, 7]` -> `kv_pos = 4`)
        _ = try qwen4_model.dispatch.encodeKvPathGatherAppend(ctx.dev, &ctx.pipelines, &enc, .{
            .cand_k = vc.attn_cand_k[0],
            .cand_v = vc.attn_cand_v[0],
            .cand_kraw = vc.attn_cand_kraw[0],
            .path = path_t,
            .kv_k_dst = slot_tree.kv_k_caches[0],
            .kv_v_dst = slot_tree.kv_v_caches[0],
            .kraw_dst = kraw_dst,
            .k_commit = 4,
            .hkv = 2,
            .hd = 256,
            .qsa_hd = 128,
            .active_len = 8,
            .ctx_win = ctx_win,
            .base_pos = slot_tree.kv_pos,
        });
        // 3) PLE rolling conv state single-dispatch KGDAG row gather (`state_len = 9`)
        const pcat = vc.ple_conv_cat.?;
        const pcs = slot_tree.ple_conv_state.?;
        var pcat_2d = try qs.Tensor.initContiguous(pcat.mtlBuf(), pcat.byteOffset(), pcat.hostPtr(), &.{ 17, 8192 }, .bfloat16);
        pcat_2d.owner = pcat.owner;
        var pcs_2d = try qs.Tensor.initContiguous(pcs.mtlBuf(), pcs.byteOffset(), pcs.hostPtr(), &.{ 9, 8192 }, .bfloat16);
        pcs_2d.owner = pcs.owner;
        _ = try qwen4_model.dispatch.encodeRowGatherBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .src = pcat_2d,
            .row_idx = ple_rows_t,
            .dst = pcs_2d,
            .src_rows = 17,
            .n_rows = 9,
            .width = 8192,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Verify bit-exact 0-ULP `kraw_dst` gather from `encodeKvPathGatherAppend`
        const kr_src_s = vc.attn_cand_kraw[0].hostSlice(u16).?;
        const kr_dst_s = kraw_dst.hostSlice(u16).?;
        for (path, 0..) |node, pi| {
            for (0..128) |d_i| {
                try std.testing.expectEqual(kr_src_s[@as(usize, node) * 128 + d_i], kr_dst_s[pi * 128 + d_i]);
            }
        }

        slot_tree.gdn_buf_idx[0] ^= 1;
        slot_tree.kv_pos += 4;
        slot_tree.qsa_nb_cached[0] = slot_tree.kv_pos / 4;
        slot_tree.qsa_k_tail_lens[0] = slot_tree.kv_pos % 4;
        slot_tree.ple_conv_valid = true;
        slot_tree.ple_prev_toks[0] = tree.tokens[path[2]]; // 303
        slot_tree.ple_prev_toks[1] = tree.tokens[path[3]]; // 402
        slot_tree.ple_prev_valid = true;
    }

    // Run follow-up 1-token `.decode_batch` step `[450]` on BOTH slots to prove committed state parity!
    const next_tok = [_]u32{450};
    var tel_post: qwen4.call_telemetry.CallTelemetry = .{};
    _ = try qwen4.routes.forward_dataflow.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &sc_arena, &weights, cfg, .hint8, .decode_batch, &next_tok, &slot_seq, true, null, &ple_nh, &tel_post);
    _ = try qwen4.routes.forward_dataflow.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &sc_arena, &weights, cfg, .hint8, .decode_batch, &next_tok, &slot_tree, true, null, &ple_nh, &tel_post);
    var post_max_abs: f32 = 0.0;
    {
        const seq_post = slot_seq.logits_f32.hostSlice(f32).?[0..vocab];
        const tree_post = slot_tree.logits_f32.hostSlice(f32).?[0..vocab];
        for (seq_post, tree_post) |sv, tv| {
            const d = @abs(tv - sv);
            if (d > post_max_abs) post_max_abs = d;
        }
        try std.testing.expect(post_max_abs < 8e-2);
        try std.testing.expectEqual(argmaxF32Slice(seq_post), argmaxF32Slice(tree_post));
    }

    const rt_after = ctx.dev.runtimeCompileCount();
    try std.testing.expectEqual(rt_before, rt_after);
    std.debug.print(
        "[qwen4 branching-tree verify + 4-subsystem commit parity] PASS (path=[0,2,5,7], verify_max_abs={d:.5}, post_commit_max_abs={d:.5}, rt_jit=0)\n",
        .{ overall_max_abs, post_max_abs },
    );
}

test "qwen4 DFlash2 candidate_selector + expandBestFirstTree GPU E2E (2x bit-exact, finite probs, valid SpecTree, rt_jit==0)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // Register embedded AOT served metallib + pre-warm PSOs so we PROVE `rt_jit == 0`!
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture());
    const rt_before = ctx.dev.runtimeCompileCount();

    var w_arena = try ctx.createArena(128 * 1024 * 1024);
    defer w_arena.deinit();
    var sc_arena = try ctx.createArena(128 * 1024 * 1024);
    defer sc_arena.deinit();

    const vocab: i32 = 1024;
    const h: i32 = 2048;
    const inter: i32 = 6144;
    const rank: i32 = 256;
    const k_sel: u32 = 16;
    const q_len: u32 = 8;
    const r_pos: u32 = q_len - 1; // 7
    const ring_cap: u32 = 384;

    const trunk_cfg = qwen4.served_model.withServedSizes(.{
        .vocab_size = @intCast(vocab),
        .hidden_size = @intCast(h),
        .num_hidden_layers = 4,
    });

    const embed_tok = try w_arena.allocTensor(&.{ vocab, h }, .bfloat16);
    fillBf16(embed_tok.hostSlice(u16).?, 0x5E01, 0.25);
    const lm_wq = try w_arena.allocTensor(&.{ vocab, h }, .int8);
    const lm_ws = try w_arena.allocTensor(&.{ @divExact(h, 256), vocab }, .float32);
    {
        var st: u64 = 0x5E02_BEEF;
        for (lm_wq.hostSlice(i8).?) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = @intCast(@as(i32, @intCast((st >> 56) & 63)) - 32);
        }
        for (lm_ws.hostSlice(f32).?) |*v| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            v.* = 0.002 + 0.004 * @as(f32, @floatFromInt((st >> 52) & 255)) / 255.0;
        }
    }
    const lm_q2_wq = try w_arena.allocTensor(&.{ vocab, @divExact(h, 4) }, .uint8);
    const lm_q2_ws = try w_arena.allocTensor(&.{ vocab, @divExact(h, 64) }, .float16);
    const lm_q2_wb = try w_arena.allocTensor(&.{ vocab, @divExact(h, 64) }, .float16);
    const lm_q2_mask = try w_arena.allocTensor(&.{1}, .uint8);
    lm_q2_mask.hostSlice(u8).?[0] = 0;
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, @import("turbonax_nax_int8").q2_lm_head.hint8_to_q2_bundle);
        try @import("turbonax_nax_int8").q2_lm_head.encodeHint8ToQ2WithPso(
            &enc,
            pso,
            .{ .n_rows = @intCast(vocab), .k_dim = @intCast(h) },
            lm_wq,
            lm_ws,
            lm_q2_wq,
            lm_q2_ws,
            lm_q2_wb,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }

    const trunk_weights: qwen4.model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = embed_tok },
        .lm_head = .{ .hint8 = .{ .w_q = lm_wq, .w_s = lm_ws } },
        .lm_head_q2 = .{
            .wq_q2 = lm_q2_wq,
            .ws_q2 = lm_q2_ws,
            .wb_q2 = lm_q2_wb,
            .suppress_mask = lm_q2_mask,
            .vocab = @intCast(vocab),
            .k_dim = @intCast(h),
        },
        .final_mixer = undefined,
        .layers = &.{},
    };

    const makeQ4 = struct {
        fn build(
            c: *qs.Context,
            wa: *qs.Arena,
            sa: *qs.Arena,
            n_out: i32,
            k_in: i32,
            seed: u64,
        ) !qwen4.model_weights.LinearTensor {
            try sa.reset();
            const src = try sa.allocTensor(&.{ n_out, k_in }, .bfloat16);
            fillBf16(src.hostSlice(u16).?, seed, 0.08);
            const w_q = try wa.allocTensor(&.{ n_out, @divExact(k_in, 8) }, .uint32);
            const w_s = try wa.allocTensor(&.{ n_out, @divExact(k_in, 64) }, .bfloat16);
            const w_b = try wa.allocTensor(&.{ n_out, @divExact(k_in, 64) }, .bfloat16);
            var cb = try c.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeQuantBf16ToQ4G64(c.dev, &c.pipelines, &enc, .{
                .x_in = src,
                .w_q = w_q,
                .scales = w_s,
                .biases = w_b,
            });
            enc.end();
            _ = try cb.commitAndWait();
            return .{ .q4_g64 = .{ .w_q = w_q, .scales = w_s, .biases = w_b } };
        }
    }.build;

    const df2_cfg = qwen4.drafter_dflash2.withServedSizes(.{
        .hidden_size = @intCast(h),
        .vocab_size = @intCast(vocab),
        .num_hidden_layers = 1,
        .intermediate_size = @intCast(inter),
        .sliding_window = ring_cap,
        .block_size = q_len,
        .mask_token_id = 777,
        .num_target_layers = 5,
        .selector_rank = @intCast(rank),
        .selector_top_k = k_sel,
    });

    const ln_w = try w_arena.allocTensor(&.{h}, .bfloat16);
    fillBf16(ln_w.hostSlice(u16).?, 0x5E10, 1.0);
    const qk_norm = try w_arena.allocTensor(&.{128}, .bfloat16);
    fillBf16(qk_norm.hostSlice(u16).?, 0x5E11, 1.0);
    const conv_base = try w_arena.allocTensor(&.{ 2, 2, h }, .bfloat16);
    fillBf16(conv_base.hostSlice(u16).?, 0x5E12, 0.15);
    const conv_proj = try w_arena.allocTensor(&.{ 512, h }, .bfloat16); // 2 * conv_kernel_size * (h / conv_group_size), as the loader demands
    fillBf16(conv_proj.hostSlice(u16).?, 0x5E13, 0.05);

    const sel_hp = try w_arena.allocTensor(&.{ rank, h }, .bfloat16);
    const sel_pred = try w_arena.allocTensor(&.{ vocab, rank }, .bfloat16);
    const sel_succ = try w_arena.allocTensor(&.{ vocab, rank }, .bfloat16);
    fillBf16(sel_hp.hostSlice(u16).?, 0x5E14, 0.08);
    fillBf16(sel_pred.hostSlice(u16).?, 0x5E15, 0.15);
    fillBf16(sel_succ.hostSlice(u16).?, 0x5E16, 0.15);

    var q4_layers = [_]qwen4.drafter_dflash2.DFlash2LayerWeights{.{
        .input_layernorm = ln_w,
        .post_attention_layernorm = ln_w,
        .qkv_proj = try makeQ4(&ctx, &w_arena, &sc_arena, 2560, h, 0x5E20),
        .kv_proj = try makeQ4(&ctx, &w_arena, &sc_arena, 512, h, 0x5E21),
        .o_proj = try makeQ4(&ctx, &w_arena, &sc_arena, h, h, 0x5E22),
        .q_norm = qk_norm,
        .k_norm = qk_norm,
        .attention_conv = .{ .base_kernel = conv_base, .kernel_projection = .{ .bf16 = conv_proj } },
        .gate_up_proj = try makeQ4(&ctx, &w_arena, &sc_arena, 2 * inter, h, 0x5E23),
        .mlp_down = try makeQ4(&ctx, &w_arena, &sc_arena, h, inter, 0x5E24),
        .mlp_conv = .{ .base_kernel = conv_base, .kernel_projection = .{ .bf16 = conv_proj } },
    }};
    const df2_w_q4: qwen4.drafter_dflash2.DFlash2Weights = .{
        .allocator = alloc,
        .config = df2_cfg,
        .quantized_q4 = true,
        .fc = try makeQ4(&ctx, &w_arena, &sc_arena, h, 5 * h, 0x5E25),
        .hidden_norm = ln_w,
        .norm = ln_w,
        .layers = &q4_layers,
        .selector = .{
            .hidden_projection = .{ .bf16 = sel_hp },
            .predecessor_codebook = sel_pred,
            .successor_codebook = sel_succ,
        },
    };

    var k_rings = [_]qs.Tensor{try w_arena.allocTensor(&.{ 2, @intCast(ring_cap), 128 }, .bfloat16)};
    var v_rings = [_]qs.Tensor{try w_arena.allocTensor(&.{ 2, @intCast(ring_cap), 128 }, .bfloat16)};
    var taps: [5]qs.Tensor = undefined;
    for (0..5) |ti| {
        taps[ti] = try w_arena.allocTensor(&.{ 340, h }, .bfloat16);
        fillBf16(taps[ti].hostSlice(u16).?, 0x5E30 + ti * 13, 0.2);
    }

    var slot: qwen4.drafter_dflash2.DFlash2SlotState = .{
        .k_rings = &k_rings,
        .v_rings = &v_rings,
        .prefill_taps = &taps,
        .ring_cap = ring_cap,
        .sliding_window = ring_cap,
    };

    // Populate KV ring past `ring_cap` so `splits >= 2` is exercised!
    for ([_]u32{ 16, 340, 60 }) |n_step| {
        try sc_arena.reset();
        const pos_arr = try sc_arena.allocTensor(&.{2}, .int32);
        pos_arr.hostSlice(i32).?[0] = @intCast(slot.absLen());
        pos_arr.hostSlice(i32).?[1] = @intCast(n_step);
        var sc_cur = qwen4.drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        const plan = try qwen4.drafter_dflash2.encodeAppendContext(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            &sc_cur,
            pos_arr,
            &df2_w_q4,
            &slot,
            &taps,
            n_step,
        );
        enc.end();
        _ = try cb.commitAndWait();
        slot.commitAppendPlan(plan);
    }

    const attn_plan = try qwen4.drafter_dflash2.planDraftAttn(&slot, slot.absLen(), q_len, ring_cap);
    try std.testing.expect(attn_plan.splits >= 2);

    const n_cands: usize = r_pos * k_sel; // 112
    const n_probs: usize = r_pos * k_sel * k_sel; // 1792
    var first_cands: [n_cands]i32 = undefined;
    var first_probs: [n_probs]f32 = undefined;

    for (0..2) |rep| {
        try sc_arena.reset();
        const q_pos = try sc_arena.allocTensor(&.{1}, .int32);
        q_pos.hostSlice(i32).?[0] = @intCast(slot.absLen());
        const meta_t = try sc_arena.allocTensor(&.{5}, .int32);
        for (0..5) |mi| meta_t.hostSlice(i32).?[mi] = attn_plan.meta[mi];
        const draft_ids = try sc_arena.allocTensor(&.{@intCast(q_len)}, .int32);
        draft_ids.hostSlice(i32).?[0] = 42;
        for (1..q_len) |di| draft_ids.hostSlice(i32).?[di] = 777;
        const out_cands = try sc_arena.allocTensor(&.{ @intCast(r_pos), @intCast(k_sel) }, .int32);
        const out_probs = try sc_arena.allocTensor(&.{ @intCast(r_pos), @intCast(k_sel), @intCast(k_sel) }, .float32);
        const nf = try sc_arena.allocTensor(&.{1}, .uint32);
        nf.hostSlice(u32).?[0] = 0;

        var sc_cur = qwen4.drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.drafter_dflash2.encodeDraftSelector(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            &sc_cur,
            q_pos,
            meta_t,
            attn_plan,
            &trunk_weights,
            &df2_w_q4,
            trunk_cfg,
            &slot,
            draft_ids,
            q_len,
            out_cands,
            out_probs,
            nf,
        );
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 0), nf.hostSlice(u32).?[0]);
        const got_cands = out_cands.hostSlice(i32).?;
        const got_probs = out_probs.hostSlice(f32).?;
        for (got_cands) |cid| {
            try std.testing.expect(cid >= 0 and cid < vocab);
        }
        for (got_probs) |p| {
            try std.testing.expect(std.math.isFinite(p));
            try std.testing.expect(p >= 0.0 and p <= 1.0);
        }
        if (rep == 0) {
            @memcpy(&first_cands, got_cands[0..n_cands]);
            @memcpy(&first_probs, got_probs[0..n_probs]);
        } else {
            try std.testing.expectEqualSlices(i32, &first_cands, got_cands[0..n_cands]);
            for (first_probs, got_probs[0..n_probs]) |a, b| {
                try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
            }
        }
    }

    const rt_after = ctx.dev.runtimeCompileCount();
    try std.testing.expectEqual(rt_before, rt_after);

    // Feed selector outputs into `spec_tree.expandBestFirstTree` and validate topological `SpecTree`!
    const tree = qwen4.spec_tree.expandBestFirstTree(
        42,
        &first_cands,
        &first_probs,
        r_pos,
        k_sel,
        .{ .max_nodes = 8, .max_children = 3, .min_nodes = 3 },
        .{},
        &.{},
    );
    try std.testing.expect(tree.len >= 3 and tree.len <= 8);
    try std.testing.expectEqual(@as(u32, 42), tree.tokens[0]);
    try std.testing.expectEqual(qwen4.spec_tree.ROOT_PARENT, tree.parents[0]);
    try std.testing.expectEqual(@as(u16, 0), tree.depths[0]);
    try std.testing.expectEqual(@as(u32, 1), tree.anc_masks[0]);
    var expected_max_depth: u16 = 0;
    for (1..tree.len) |i| {
        const p = tree.parents[i];
        try std.testing.expect(p >= 0 and @as(usize, @intCast(p)) < i);
        const pu: usize = @intCast(p);
        try std.testing.expectEqual(tree.depths[pu] + 1, tree.depths[i]);
        try std.testing.expectEqual(tree.anc_masks[pu] | (@as(u32, 1) << @intCast(i)), tree.anc_masks[i]);
        try std.testing.expect(tree.tokens[i] < @as(u32, @intCast(vocab)));
        if (tree.depths[i] > expected_max_depth) expected_max_depth = tree.depths[i];
    }
    try std.testing.expectEqual(expected_max_depth, tree.max_depth);

    std.debug.print(
        "[qwen4 DFlash2 selector + expandBestFirstTree GPU E2E] PASS (splits={d}, 2x bit-exact, tree_len={d}, max_depth={d}, rt_jit=0)\n",
        .{ attn_plan.splits, tree.len, tree.max_depth },
    );
}

test "qwen4 DFlash2 Q4-G64 M=2..16 qs_ops.ops.q4G64Gemm(.mlx) vs q4_row_inv (dflash2-q4-qmm: M=1,4,7,8,16 and draft-step parity, rt_jit==0)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // Register AOT `qwen4_served.metallib` and warm all served PSOs first so `rt_jit == 0` is verified.
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture());
    const rt_before = ctx.dev.runtimeCompileCount();

    const H: i32 = 2048;
    const INTER: i32 = 6144;
    const QKV_N: i32 = 2560;
    const GU_N: i32 = 2 * INTER;
    const NUM_LAYERS: usize = 5;
    const RING_CAP: u32 = 2048;
    const CTX_LEN: u32 = 1024;
    const VOCAB: i32 = 2048;

    var w_arena = try ctx.createArena(768 * 1024 * 1024);
    defer w_arena.deinit();
    var sc_arena = try ctx.createArena(256 * 1024 * 1024);
    defer sc_arena.deinit();

    const Q4Helper = struct {
        fn makeQ4(arena: *qs.Arena, n_rows: i32, k_cols: i32, seed: u64) !qwen4.model_weights.LinearTensor {
            const wq = try arena.allocTensor(&.{ n_rows, @divExact(k_cols, 8) }, .uint32);
            const sc = try arena.allocTensor(&.{ n_rows, @divExact(k_cols, 64) }, .bfloat16);
            const bi = try arena.allocTensor(&.{ n_rows, @divExact(k_cols, 64) }, .bfloat16);
            var rng = std.Random.DefaultPrng.init(seed);
            const r = rng.random();
            for (wq.hostSlice(u32).?) |*v| v.* = r.int(u32);
            const sc_s = sc.hostSlice(u16).?;
            const bi_s = bi.hostSlice(u16).?;
            for (sc_s, bi_s) |*sv, *bv| {
                const s_val: f32 = (r.float(f32) * 0.004) + 0.0005;
                sv.* = qs.f32ToBf16(s_val);
                // Realistic zero-mean affine Q4 weights (`q in [0..15]`, center at 7.5).
                bv.* = qs.f32ToBf16(-7.5 * s_val);
            }
            return .{ .q4_g64 = .{ .w_q = wq, .scales = sc, .biases = bi } };
        }

        fn compareBf16(ref: []const u16, got: []const u16) struct { max_abs: f32, rel_l2: f64, ref_non_finite: usize, non_finite: usize } {
            var max_abs: f32 = 0.0;
            var diff_sq: f64 = 0.0;
            var ref_sq: f64 = 0.0;
            var ref_non_finite: usize = 0;
            var non_finite: usize = 0;
            for (ref, got) |rb, gb| {
                const rv = bf16ToF32(rb);
                const gv = bf16ToF32(gb);
                if (!std.math.isFinite(rv)) ref_non_finite += 1;
                if (!std.math.isFinite(gv)) non_finite += 1;
                const d = @abs(rv - gv);
                if (d > max_abs) max_abs = d;
                diff_sq += @as(f64, d) * @as(f64, d);
                ref_sq += @as(f64, rv) * @as(f64, rv);
            }
            const rel = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq);
            return .{ .max_abs = max_abs, .rel_l2 = rel, .ref_non_finite = ref_non_finite, .non_finite = non_finite };
        }
    };

    // Allocate 5 independent Q4-G64 DFlash2 layers (exact Qwen4-35B-A3B-Dflash2 geometry = 118 MB Q4).
    var layers: [NUM_LAYERS]qwen4.drafter_dflash2.DFlash2LayerWeights = undefined;
    var k_rings: [NUM_LAYERS]qs.Tensor = undefined;
    var v_rings: [NUM_LAYERS]qs.Tensor = undefined;
    const conv_base = try w_arena.allocTensor(&.{ 2, 2, H }, .bfloat16);
    fillBf16(conv_base.hostSlice(u16).?, 0xC001, 0.05);
    const conv_proj_w = try w_arena.allocTensor(&.{ 512, H }, .bfloat16); // 2 * conv_kernel_size * (H / conv_group_size), as the loader demands
    fillBf16(conv_proj_w.hostSlice(u16).?, 0xC002, 0.02);
    const ln_w = try w_arena.allocTensor(&.{H}, .bfloat16);
    for (ln_w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
    const qk_norm_w = try w_arena.allocTensor(&.{128}, .bfloat16);
    for (qk_norm_w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);

    for (0..NUM_LAYERS) |li| {
        const sbase: u64 = 0xD4F00000 + @as(u64, li) * 16;
        layers[li] = .{
            .input_layernorm = ln_w,
            .post_attention_layernorm = ln_w,
            .qkv_proj = try Q4Helper.makeQ4(&w_arena, QKV_N, H, sbase + 1),
            .kv_proj = try Q4Helper.makeQ4(&w_arena, 512, H, sbase + 2),
            .o_proj = try Q4Helper.makeQ4(&w_arena, H, H, sbase + 3),
            .q_norm = qk_norm_w,
            .k_norm = qk_norm_w,
            .attention_conv = .{ .base_kernel = conv_base, .kernel_projection = .{ .bf16 = conv_proj_w } },
            .gate_up_proj = try Q4Helper.makeQ4(&w_arena, GU_N, H, sbase + 4),
            .mlp_down = try Q4Helper.makeQ4(&w_arena, H, INTER, sbase + 5),
            .mlp_conv = .{ .base_kernel = conv_base, .kernel_projection = .{ .bf16 = conv_proj_w } },
        };
        k_rings[li] = try w_arena.allocTensor(&.{ 2, @intCast(RING_CAP), 128 }, .bfloat16);
        v_rings[li] = try w_arena.allocTensor(&.{ 2, @intCast(RING_CAP), 128 }, .bfloat16);
        fillBf16(k_rings[li].hostSlice(u16).?, sbase + 6, 0.05);
        fillBf16(v_rings[li].hostSlice(u16).?, sbase + 7, 0.05);
    }

    const embed_w = try w_arena.allocTensor(&.{ VOCAB, H }, .bfloat16);
    fillBf16(embed_w.hostSlice(u16).?, 0xE8B1, 0.08);
    const trunk_weights: qwen4.model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = embed_w },
        .lm_head = .{ .bf16 = embed_w },
        .final_mixer = undefined,
        .layers = &.{},
    };
    const df2_cfg = qwen4.drafter_dflash2.withServedSizes(.{
        .hidden_size = @intCast(H),
        .vocab_size = @intCast(VOCAB),
        .num_hidden_layers = NUM_LAYERS,
        .intermediate_size = @intCast(INTER),
        .sliding_window = RING_CAP,
        .block_size = 8,
        .mask_token_id = 17,
        .num_target_layers = 5,
    });
    const df2_w: qwen4.drafter_dflash2.DFlash2Weights = .{
        .allocator = alloc,
        .config = df2_cfg,
        .quantized_q4 = true,
        .fc = layers[0].o_proj,
        .hidden_norm = ln_w,
        .norm = ln_w,
        .layers = &layers,
        .selector = null,
    };

    // Part A: All 20 5-layer DFlash2 Q4-G64 linears in 1 CB across M in {1, 4, 7, 8, 16}.
    // Verifies M=1 stays 0-ULP identical on q4_row_inv, and checks M=4, 7, 8, 16 parity.
    std.debug.print("\n=== DFLASH2 20x Q4-G64 LINEARS (5 layers = 118 MB Q4): q4_row_inv vs qs_ops.ops.q4G64Gemm(.mlx) ===\n", .{});
    for ([_]i32{ 1, 4, 7, 8, 16 }) |m_rows| {
        try sc_arena.reset();
        const x_h = try sc_arena.allocTensor(&.{ m_rows, H }, .bfloat16);
        const x_i = try sc_arena.allocTensor(&.{ m_rows, INTER }, .bfloat16);
        fillBf16(x_h.hostSlice(u16).?, 0xA100 + @as(u64, @intCast(m_rows)), 0.15);
        fillBf16(x_i.hostSlice(u16).?, 0xA200 + @as(u64, @intCast(m_rows)), 0.15);
        const y_qkv = try sc_arena.allocTensor(&.{ m_rows, QKV_N }, .bfloat16);
        const y_o = try sc_arena.allocTensor(&.{ m_rows, H }, .bfloat16);
        const y_gu = try sc_arena.allocTensor(&.{ m_rows, GU_N }, .bfloat16);
        const y_dn = try sc_arena.allocTensor(&.{ m_rows, H }, .bfloat16);

        const ref_dn = try alloc.alloc(u16, @intCast(m_rows * H));
        defer alloc.free(ref_dn);
        const got_dn = try alloc.alloc(u16, @intCast(m_rows * H));
        defer alloc.free(got_dn);

        for ([_]bool{ true, false }) |force_old| {
            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var ac: qwen4.linear_dispatch.ActCache = .{};
            const lsc: qwen4.linear_dispatch.LinearScratch = .{ .q4_force_row_inv = force_old };
            for (layers) |lw| {
                try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x_h, lw.qkv_proj, y_qkv, &ac, lsc);
                try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x_h, lw.o_proj, y_o, &ac, lsc);
                try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x_h, lw.gate_up_proj, y_gu, &ac, lsc);
                try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x_i, lw.mlp_down, y_dn, &ac, lsc);
                enc.memoryBarrierBuffers();
            }
            enc.end();
            _ = try cb.commitAndWait();
            if (force_old) @memcpy(ref_dn, y_dn.hostSlice(u16).?) else @memcpy(got_dn, y_dn.hostSlice(u16).?);
        }

        const cmp = Q4Helper.compareBf16(ref_dn, got_dn);
        try std.testing.expectEqual(@as(usize, 0), cmp.non_finite);
        if (m_rows == 1) {
            try std.testing.expectEqualSlices(u16, ref_dn, got_dn);
        } else {
            try std.testing.expect(cmp.max_abs <= 0.125 and cmp.rel_l2 < 1e-2);
        }
        std.debug.print("  [20x_q4_linears] M={d:2}: max_abs={d:.5} rel_l2={d:.6}\n", .{ m_rows, cmp.max_abs, cmp.rel_l2 });
    }

    // Part B: Complete 5-layer DFlash2 `encodeDraftHidden` (embed + RMSNorm + DynConv + QkvNormRope +
    // Split-K Attn @ ctx=1024 + SwiGLU + 20x Q4-G64 linears) across M in {4, 7, 8}.
    std.debug.print("=== DFLASH2 FULL 5-LAYER encodeDraftHidden (ctx=1024): q4_row_inv vs qs_ops.ops.q4G64Gemm(.mlx) ===\n", .{});
    for ([_]u32{ 4, 7, 8 }) |q_len| {
        const q_i32: i32 = @intCast(q_len);
        const slot: qwen4.drafter_dflash2.DFlash2SlotState = .{
            .k_rings = &k_rings,
            .v_rings = &v_rings,
            .prefill_taps = &.{},
            .ring_cap = RING_CAP,
            .sliding_window = RING_CAP,
            .head = 0,
            .ctx_len = CTX_LEN,
            .base_pos = 0,
        };
        const attn_plan = try qwen4.drafter_dflash2.planDraftAttn(&slot, CTX_LEN, q_len, RING_CAP);

        try sc_arena.reset();
        const draft_ids = try sc_arena.allocTensor(&.{q_i32}, .int32);
        draft_ids.hostSlice(i32).?[0] = 42;
        for (1..q_len) |di| draft_ids.hostSlice(i32).?[di] = 17;
        const q_pos = try sc_arena.allocTensor(&.{1}, .int32);
        q_pos.hostSlice(i32).?[0] = @intCast(CTX_LEN);
        const meta_t = try sc_arena.allocTensor(&.{5}, .int32);
        for (0..5) |mi| meta_t.hostSlice(i32).?[mi] = attn_plan.meta[mi];
        const normed_out = try sc_arena.allocTensor(&.{ q_i32, H }, .bfloat16);
        const sc_base_off = sc_arena.offset;

        const n_out_elems: usize = @intCast((q_len - 1) * @as(u32, @intCast(H)));
        const ref_h = try alloc.alloc(u16, n_out_elems);
        defer alloc.free(ref_h);
        const got_h = try alloc.alloc(u16, n_out_elems);
        defer alloc.free(got_h);

        for ([_]bool{ true, false }) |force_old| {
            sc_arena.offset = sc_base_off;
            var sc_cur = qwen4.drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4.drafter_dflash2.encodeDraftHiddenWithQ4Mode(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                &enc,
                &sc_cur,
                q_pos,
                meta_t,
                attn_plan,
                &trunk_weights,
                &df2_w,
                &slot,
                draft_ids,
                q_len,
                normed_out,
                force_old,
            );
            enc.end();
            _ = try cb.commitAndWait();
            const dst = if (force_old) ref_h else got_h;
            @memcpy(dst, normed_out.hostSlice(u16).?[@intCast(H) .. @intCast(q_len * @as(u32, @intCast(H)))]);
        }

        const cmp = Q4Helper.compareBf16(ref_h, got_h);
        std.debug.print(
            "  [draft_5l_step]  M={d:2}: old(q4_row_inv) nf={d} | new(q4G64Gemm.mlx) nf={d} | max_abs={d:.5} rel_l2={d:.6}\n",
            .{ q_len, cmp.ref_non_finite, cmp.non_finite, cmp.max_abs, cmp.rel_l2 },
        );
        try std.testing.expectEqual(@as(usize, 0), cmp.ref_non_finite);
        try std.testing.expectEqual(@as(usize, 0), cmp.non_finite);
        try std.testing.expect(cmp.rel_l2 < 5e-2);
    }

    const rt_after = ctx.dev.runtimeCompileCount();
    try std.testing.expectEqual(rt_before, rt_after);
    std.debug.print("[dflash2-q4-qmm] PASS (M=1 bit-exact, M=4/7/8/16 parity OK, rt_jit=0)\n", .{});
}

fn splitmix64(seed: u64) u64 {
    var z = seed +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// Bit patterns of `tools/gen_oq4e_shared_gate_reference.py`; both sides must build the same inputs.
const GateCase = struct {
    edge: bool,

    fn bf(sign: u64, exp: u64, mant: u64) u16 {
        return @intCast((sign << 15) | (exp << 7) | mant);
    }
    fn scale(c: GateCase, g: u64) u16 {
        const r = splitmix64(0x5CA1E000 + g);
        if (!c.edge) return bf(0, 116 + r % 4, (r >> 8) & 127);
        return switch (g % 8) {
            0 => 0,
            1 => bf(1, 118, r & 127),
            2 => bf(0, 0, r & 127),
            3 => bf(0, 1, r & 127),
            4 => bf(0, 130, r & 127),
            5 => bf(0, 119, 0),
            6 => bf(0, 119, 127),
            else => 0x8000,
        };
    }
    fn bias(c: GateCase, g: u64) u16 {
        const r = splitmix64(0xB1A50000 + g);
        if (!c.edge) return bf(1, 122 + r % 4, (r >> 8) & 127);
        const s = c.scale(g);
        if (g % 3 == 0 and (s >> 7) & 255 > 8) return (s ^ 0x8000) + (7 << 7);
        return switch (g % 4) {
            0 => 0,
            1 => 0x8000,
            2 => bf(1, 125, r & 127),
            else => bf(0, 0, r & 127),
        };
    }
    fn x(c: GateCase, i: u64) u16 {
        const r = splitmix64(0xAC710000 + i);
        if (c.edge and i % 11 == 0) return switch ((i / 11) % 5) {
            0 => 0,
            1 => 0x8000,
            2 => bf(0, 0, r & 127),
            3 => bf(r & 1, 134, (r >> 8) & 127),
            else => bf(r & 1, 1, 0),
        };
        return bf(r & 1, 120 + (r >> 1) % 8, (r >> 8) & 127);
    }
};

test "qwen4 oq4e shared gate: Q8-G64 [1, 2048] logits have stock MLX 0.33.0 bits; BF16-rounded weights do not" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    const K = 2048;
    const G = 64;
    const ROWS = 563;
    const MAX_M = 17725;
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    var lines = std.mem.splitScalar(u8, @embedFile("data/oq4e_shared_gate_mlx_0_33_0.txt"), '\n');
    var checked: usize = 0;
    var dequant_changed: usize = 0;
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        var f = std.mem.splitScalar(u8, line, ' ');
        const c: GateCase = .{ .edge = std.mem.eql(u8, f.next().?, "edge") };
        const m = try std.fmt.parseInt(usize, f.next().?, 10);
        try std.testing.expect(m <= MAX_M);
        try arena.reset();
        const w = try arena.allocTensor(&.{ 1, K / 4 }, .uint32);
        const s = try arena.allocTensor(&.{ 1, K / G }, .bfloat16);
        const b = try arena.allocTensor(&.{ 1, K / G }, .bfloat16);
        const deq = try arena.allocTensor(&.{ 1, K }, .bfloat16);
        const x = try arena.allocTensor(&.{ @intCast(m), K }, .bfloat16);
        const y = try arena.allocTensor(&.{ @intCast(m), 1 }, .bfloat16);
        const y_deq = try arena.allocTensor(&.{ @intCast(m), 1 }, .bfloat16);
        const splitk = try arena.allocTensor(&.{qwen4.linear_dispatch.MTP_SPLITK_FLOATS}, .float32);
        for (w.hostSlice(u32).?, 0..) |*v, i| v.* = @truncate(splitmix64(0x3E160000 + i));
        for (s.hostSlice(u16).?, b.hostSlice(u16).?, 0..) |*sv, *bv, g| {
            sv.* = c.scale(g);
            bv.* = c.bias(g);
        }
        const codes = std.mem.sliceAsBytes(w.hostSlice(u32).?);
        for (deq.hostSlice(u16).?, codes, 0..) |*d, q, i| {
            d.* = qs.f32ToBf16(@as(f32, @floatFromInt(q)) * bf16ToF32(s.hostSlice(u16).?[i / G]) + bf16ToF32(b.hostSlice(u16).?[i / G]));
        }
        const xs = x.hostSlice(u16).?;
        const fresh: usize = @min(m, ROWS);
        for (xs[0 .. fresh * K], 0..) |*v, i| v.* = c.x(i);
        for (ROWS..@max(m, ROWS)) |r| @memcpy(xs[r * K ..][0..K], xs[(r % ROWS) * K ..][0..K]);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        var cache: qwen4.linear_dispatch.ActCache = .{};
        const gate: qwen4.model_weights.LinearTensor = .{ .affine = .{ .w_q = w, .scales = s, .biases = b, .bits = 8, .group_size = 64 } };
        try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x, gate, y, &cache, .{ .affine_splitk_scratch = splitk });
        try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x, .{ .bf16 = deq }, y_deq, &cache, .{});
        enc.end();
        _ = try cb.commitAndWait();

        const got = y.hostSlice(u16).?;
        const first = f.next().?;
        if (std.mem.startsWith(u8, first, "fnv1a64=")) {
            var h: u64 = 0xcbf29ce484222325;
            for (std.mem.sliceAsBytes(got)) |byte| h = (h ^ byte) *% 0x100000001b3;
            try std.testing.expectEqual(try std.fmt.parseInt(u64, first["fnv1a64=".len..], 16), h);
        } else {
            var want: ?[]const u8 = first;
            for (got, 0..) |v, i| {
                const bits = try std.fmt.parseInt(u16, want.?, 16);
                if (bits != v) std.debug.print("[oq4e shared gate] edge={} m={d} row={d}: stock={x:0>4} got={x:0>4}\n", .{ c.edge, m, i, bits, v });
                try std.testing.expectEqual(bits, v);
                want = f.next();
            }
            try std.testing.expect(want == null);
        }
        dequant_changed += countDiffU16(got, y_deq.hostSlice(u16).?);
        checked += m;
    }
    // Why the gate is not rounded to BF16 at load.
    try std.testing.expect(dequant_changed > 0);
    std.debug.print("[oq4e shared gate] {d} logits equal stock MLX; BF16-rounded weights change {d} of them\n", .{ checked, dequant_changed });
}

/// How `buildOq4ePack` stores `shared_expert_gate`. The first two are the same gate exactly:
/// `code / 1024` needs 8 significant bits. The BF16 forms also store the PLE table's `weight_scale`
/// of 0.5 inside the table (halved scales and biases, `weight_scale` 1), the same rows exactly.
const GateForm = enum { quantized, same_in_bf16, other_in_bf16 };

/// Writes the first four layers and the MTP head of the real oQ4e pack to `dir` with invented
/// weights: every name, format and matrix shape comes from the committed layout, with a smaller
/// vocabulary, expert count and PLE table.
fn buildOq4ePack(dir: []const u8, gate_form: GateForm) ![]const u8 {
    return buildOq4ePackWithTable(dir, null, gate_form);
}

const TableFolder = struct { dir: []const u8, with_scale: bool = true };

/// With `table_folder`, the PLE table goes to a folder of its own, with or without its scale.
fn buildOq4ePackWithTable(dir: []const u8, table_folder: ?TableFolder, gate_form: GateForm) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const VOCAB = 1024;
    const PLE_BASE = 61;
    // The hash constants the config implies, as in the real pack.
    const hash = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const pack = try oq4e_pack_layout.build(a, .{
        .layers = 4,
        .vocab = VOCAB,
        .experts = 16,
        .ple_shards = 2,
        .ple_shard_rows = @divExact(hash.total_rows, 2),
        .ple_base = PLE_BASE,
    });
    var out: std.ArrayList(SynthTensor) = .empty;
    for (pack.tensors, 0..) |t, ti| {
        var elems: usize = 1;
        for (t.shape) |d| elems *= @intCast(d);
        const is_gate = std.mem.indexOf(u8, t.name, ".shared_expert_gate.") != null;
        var rng = std.Random.DefaultPrng.init(0x0E4E0000 + ti);
        const r = rng.random();
        if (std.mem.eql(u8, t.dtype, "U32")) {
            const bytes = try a.alloc(u8, elems * 4);
            r.bytes(bytes);
            if (is_gate and gate_form != .quantized) {
                const w = try a.alloc(u16, bytes.len);
                for (w, bytes) |*v, q| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(q)) * @as(f32, if (gate_form == .same_in_bf16) 1.0 else -1.0) / 1024.0);
                const shape = try a.dupe(u64, &.{ 1, w.len });
                try out.append(a, .{ .name = t.name, .dtype = "BF16", .shape = shape, .bytes = std.mem.sliceAsBytes(w) });
                continue;
            }
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = bytes });
        } else if (std.mem.eql(u8, t.dtype, "I64")) {
            const v = try a.alloc(i64, elems);
            const from: []const i64 = if (std.mem.endsWith(u8, t.name, "vocab_sizes")) &hash.vocab else if (std.mem.endsWith(u8, t.name, "offsets")) &hash.offsets else &hash.multipliers;
            @memcpy(v, from[0..v.len]);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
        } else {
            if (is_gate and gate_form != .quantized) continue;
            const v = try a.alloc(u16, elems);
            const af = t.affine;
            for (v) |*e| e.* = qs.f32ToBf16(if (af) |q| blk: {
                if (is_gate) break :blk if (q.field == .scales) 1.0 / 1024.0 else 0.0;
                // Codes spread evenly around zero with standard deviation 1/sqrt(k).
                const k: f32 = @floatFromInt(t.shape[t.shape.len - 1] * q.group);
                const top: f32 = @floatFromInt((@as(u32, 1) << @intCast(q.bits)) - 1);
                const step = @sqrt(12.0 / k) / top;
                const fold: f32 = if (std.mem.indexOf(u8, t.name, ".shards.") != null and gate_form != .quantized) 0.5 else 1.0;
                break :blk fold * (if (q.field == .scales) step else -step * top / 2.0);
            } else if (std.mem.endsWith(u8, t.name, "linear_attn.norm.weight"))
                1.0
            else if (std.mem.endsWith(u8, t.name, ".weight_scale"))
                if (gate_form == .quantized) 0.5 else 1.0
            else if (std.mem.endsWith(u8, t.name, ".self_attn.q_norm.weight") or std.mem.endsWith(u8, t.name, ".self_attn.k_norm.weight"))
                r.floatNorm(f32) * 0.1
            else if (std.mem.indexOf(u8, t.name, "norm") != null)
                0.0 // stored as an offset from 1
            else if (std.mem.endsWith(u8, t.name, ".mlp.gate.weight"))
                r.floatNorm(f32) * 0.02
            else
                r.floatNorm(f32) * 0.2);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
        }
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, dir);
    const f = try cwd.createFile(io, try std.fs.path.join(a, &.{ dir, "config.json" }), .{ .truncate = true });
    try f.writeStreamingAll(io, pack.config_json);
    f.close(io);
    if (table_folder) |tf| {
        var table: std.ArrayList(SynthTensor) = .empty;
        var rest: std.ArrayList(SynthTensor) = .empty;
        for (out.items) |t| {
            const moves = std.mem.indexOf(u8, t.name, ".ngram_embedding.") != null and (tf.with_scale or !std.mem.endsWith(u8, t.name, ".weight_scale"));
            try (if (moves) &table else &rest).append(a, t);
        }
        try cwd.createDirPath(io, tf.dir);
        try writeSyntheticSafetensors(a, io, try std.fs.path.join(a, &.{ tf.dir, "model.safetensors" }), table.items);
        out = rest;
    }
    try writeSyntheticSafetensors(a, io, try std.fs.path.join(a, &.{ dir, "model.safetensors" }), out.items);
    return std.testing.allocator.dupe(u8, pack.config_json);
}

test "qwen4 #256: a PLE table with a scale of 0.5 gives the same logits in the checkpoint and in its own folder" {
    var probe_ctx = try qs.Context.init(std.testing.allocator);
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const env = struct {
        extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
        extern "c" fn unsetenv([*:0]const u8) c_int;
    };
    _ = env.setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "0", 1);
    defer _ = env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
    defer _ = env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");
    const VOCAB = 1024;
    const PROMPT = 65;
    const vt = qwen4.vtable.loadVtableV3();
    // The last row of the prompt, then one decode step. Run 0: the table in the checkpoint. Run 3: only its scale.
    var logits: [4][2][VOCAB]f32 = undefined;
    for (&logits, [_][]const u8{ "resident", "resident", "cached", "resident" }, 0..) |*view, mode, run| {
        const dir = ".zig-cache/test-qwen4-table-scale";
        const table_dir = ".zig-cache/test-qwen4-table-scale-ngram";
        defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};
        defer std.Io.Dir.cwd().deleteTree(io, table_dir) catch {};
        const cfg_json = try buildOq4ePackWithTable(dir, if (run == 0) null else .{ .dir = table_dir, .with_scale = run != 3 }, .quantized);
        defer alloc.free(cfg_json);
        if (run > 0) _ = env.setenv("MLX_SERVE_QWEN4_NGRAM_TABLE", table_dir, 1);

        var options_buf: [96]u8 = undefined;
        var dummy_ctx: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
        const open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 16 * 1024 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of(try std.fmt.bufPrint(&options_buf, "{{\"route\":\"oq4e\",\"prefill_chunk\":2048,\"ple_mode\":\"{s}\"}}", .{mode})),
            .host = &host,
        };
        var info: qwen4.vtable.QsModelInfo = .{};
        var ov: qwen4.vtable.Verdict = .{};
        const handle = vt.open.?(&open_req, &info, &ov) orelse {
            std.debug.print("[table-scale] run {d}: open failed: {s}\n", .{ run, ov.whySlice() });
            return error.TestUnexpectedResult;
        };
        defer vt.close.?(handle);
        var prompt: [PROMPT]u32 = undefined;
        for (&prompt, 0..) |*p, i| p.* = @intCast(splitmix64(i) % VOCAB);
        const toks = qwen4.vtable.Span(u32).of(&prompt);
        var slot: u64 = 99;
        var cached: u32 = 99;
        const hint: qwen4.vtable.CacheHint = .{};
        try std.testing.expect(vt.alloc_slot.?(handle, 1, toks, &hint, &slot, &cached).isOk());
        defer vt.free_slot.?(handle, slot, 0, 0);
        var n: usize = 0;
        try std.testing.expect(vt.prefill.?(handle, slot, toks, 0, true, &view[0], VOCAB, &n).isOk());
        const slots = [_]u64{slot};
        const next = [_]u32{77};
        try std.testing.expect(vt.decode_step.?(handle, qwen4.vtable.Span(u64).of(&slots), qwen4.vtable.Span(u32).of(&next), &view[1], VOCAB, &n).isOk());
    }
    for (logits[1..], 1..) |*view, run| for (0..2) |step| {
        var wrong: usize = 0;
        for (view[step], logits[0][step]) |got, want| wrong += @intFromBool(@as(u32, @bitCast(got)) != @as(u32, @bitCast(want)));
        std.debug.print("[table-scale] run {d} step {d}: {d} of {d} logits differ\n", .{ run, step, wrong, VOCAB });
        try std.testing.expectEqual(@as(usize, 0), wrong);
    };
}

test "qwen4 oq4e routing: experts, order and scores of stock MLX 0.33.0 (synthetic routers at every step size, rows with ties)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    const E = 256;
    const K = 2048;
    const TOPK = 8;
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    const fnv = struct {
        fn f(bytes: []const u8) u64 {
            var h: u64 = 0xcbf29ce484222325;
            for (bytes) |b| h = (h ^ b) *% 0x100000001b3;
            return h;
        }
    }.f;
    const value = struct {
        /// Multiples of 1/1024 in [-1, 1).
        fn f(i: u64) u16 {
            const v: i32 = @intCast(splitmix64(i) % 2048);
            return qs.f32ToBf16(@as(f32, @floatFromInt(v - 1024)) / 1024.0);
        }
    }.f;

    // The whole routing step. Every line: rows, then FNV-1a of stock's logits, experts and scores.
    var lines = std.mem.tokenizeScalar(u8, @embedFile("data/oq4e_routing_mlx_0_33_0.txt"), '\n');
    var cases: usize = 0;
    while (lines.next()) |line| {
        if (line[0] == '#') continue;
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const m = try std.fmt.parseInt(usize, f.next().?, 10);
        try arena.reset();
        const w = try arena.allocTensor(&.{ E, K }, .bfloat16);
        const x = try arena.allocTensor(&.{ @intCast(m), K }, .bfloat16);
        for (w.hostSlice(u16).?, 0..) |*v, i| v.* = value(0x40000000 + i);
        for (x.hostSlice(u16).?, 0..) |*v, i| v.* = value(0x80000000 + i);
        const gate = try arena.allocTensor(&.{ 1, K }, .bfloat16);
        @memcpy(gate.hostSlice(u16).?, w.hostSlice(u16).?[0..K]);
        const logits = try arena.allocTensor(&.{ @intCast(m), E }, .bfloat16);
        const inds = try arena.allocTensor(&.{@intCast(m * TOPK)}, .uint32);
        const scores = try arena.allocTensor(&.{@intCast(m * TOPK)}, .bfloat16);
        const sg = try arena.allocTensor(&.{@intCast(m)}, .bfloat16);
        var moe: qwen4.model_weights.MoeTensorBlock = undefined;
        moe.router = .{ .bf16 = w };
        moe.shared_expert_gate = .{ .bf16 = gate };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qwen4.routes.forward_dataflow.encodeStockRouting(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x, &moe, logits, inds, scores, sg, TOPK, .{ .affine_splitk_scratch = try arena.allocTensor(&.{qwen4.linear_dispatch.MTP_SPLITK_FLOATS}, .float32) });
        enc.end();
        _ = try cb.commitAndWait();
        for ([_][]const u8{ logits.hostSlice(u8).?[0..logits.nbytes()], inds.hostSlice(u8).?[0..inds.nbytes()], scores.hostSlice(u8).?[0..scores.nbytes()] }, [_][]const u8{ "logits", "experts", "scores" }) |got, what| {
            const want = try std.fmt.parseInt(u64, f.next().?, 16);
            if (fnv(got) != want) std.debug.print("[oq4e-routing] {d} rows: {s} differ from stock\n", .{ m, what });
            try std.testing.expectEqual(want, fnv(got));
        }
        cases += 1;
    }
    try std.testing.expect(cases >= 10);

    // Rows with equal probabilities: stock's logits in, stock's choice out. Row: 256 logits, 8 experts, 8 scores.
    const TIES_RAW align(4) = @embedFile("data/oq4e_routing_ties.safetensors").*;
    const TIES = comptime @import("oq4e_decode_fixture.zig").safetensorsPayload(&TIES_RAW);
    const ROW = (E + 2 * TOPK) * 2;
    const rows = TIES.len / ROW;
    try std.testing.expect(TIES.len == rows * ROW and rows >= 100);
    try arena.reset();
    const logits = try arena.allocTensor(&.{ @intCast(rows), E }, .bfloat16);
    const inds = try arena.allocTensor(&.{@intCast(rows * TOPK)}, .uint32);
    const scores = try arena.allocTensor(&.{@intCast(rows * TOPK)}, .bfloat16);
    for (0..rows) |r| @memcpy(std.mem.sliceAsBytes(logits.hostSlice(u16).?[r * E ..][0..E]), TIES[r * ROW ..][0 .. E * 2]);
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    _ = try qwen4_model.dispatch.encodeMoeRouterTopkMlx(ctx.dev, &ctx.pipelines, &enc, .{ .logits = logits, .inds = inds, .scores = scores, .topk = TOPK });
    enc.end();
    _ = try cb.commitAndWait();
    var wrong: usize = 0;
    for (0..rows) |r| {
        var want: [2 * TOPK]u16 = undefined;
        @memcpy(std.mem.sliceAsBytes(&want), TIES[r * ROW + E * 2 ..][0 .. 4 * TOPK]);
        var ok = true;
        for (0..TOPK) |j| {
            ok = ok and inds.hostSlice(u32).?[r * TOPK + j] == want[j] and scores.hostSlice(u16).?[r * TOPK + j] == want[TOPK + j];
        }
        if (!ok) wrong += 1;
    }
    std.debug.print("[oq4e-routing] {d} step sizes equal stock; rows with ties wrong: {d} of {d}\n", .{ cases, wrong, rows });
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "qwen4 hint routing: experts of stock MLX 0.33.0 on rows with ties (both decode routers)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    const E = 256;
    const K = 2048;
    const TOPK = 8;
    // Row: 256 BF16 logits, stock's 8 experts, 8 scores. Stock ranks BF16 probabilities, these routers BF16 logits.
    // On `ROUNDED` synthetic rows the rounding makes unequal logits equal; they are only counted. Rows captured
    // from the oQ4e pack had none (0 of 28,440).
    const ROUNDED = 29;
    const TIES_RAW align(4) = @embedFile("data/oq4e_routing_ties.safetensors").*;
    const TIES = comptime @import("oq4e_decode_fixture.zig").safetensorsPayload(&TIES_RAW);
    const ROW = (E + 2 * TOPK) * 2;
    const rows = TIES.len / ROW;
    try std.testing.expect(TIES.len == rows * ROW and rows >= 100 and rows <= K);
    var arena = try ctx.createArena(8 << 20);
    defer arena.deinit();

    // Row r of w_r holds the logits of row r from the fixture.
    const w_r = try arena.allocTensor(&.{ K, E }, .bfloat16);
    @memset(w_r.hostSlice(u16).?, 0);
    for (0..rows) |r| @memcpy(std.mem.sliceAsBytes(w_r.hostSlice(u16).?[r * E ..][0..E]), TIES[r * ROW ..][0 .. E * 2]);
    const M = 16;
    const logits = try arena.allocTensor(&.{ M, E }, .bfloat16);
    const inds = try arena.allocTensor(&.{ M, TOPK }, .uint32);
    const scores = try arena.allocTensor(&.{ M, TOPK }, .bfloat16);

    // The experts of the rule itself: equal logits go to the highest index.
    const stock = try alloc.alloc([E]bool, rows);
    defer alloc.free(stock);
    const comparable = try alloc.alloc(bool, rows);
    defer alloc.free(comparable);
    var rounded: usize = 0;
    for (0..rows) |r| {
        stock[r] = @splat(false);
        for (0..TOPK) |j| stock[r][std.mem.readInt(u16, TIES[r * ROW + 2 * (E + j) ..][0..2], .little)] = true;
        var row: [E]f64 = undefined;
        for (&row, w_r.hostSlice(u16).?[r * E ..][0..E]) |*v, bits| v.* = qwen4.qwen4_math_ref.bf16ToF64(bits);
        var top: [TOPK]u32 = undefined;
        var weights: [TOPK]f64 = undefined;
        qwen4.qwen4_math_ref.moeRouterRowRef(&row, TOPK, &top, &weights);
        var ranked: [E]bool = @splat(false);
        for (top) |e| ranked[e] = true;
        comparable[r] = std.mem.eql(bool, &ranked, &stock[r]);
        if (!comparable[r]) rounded += 1;
    }
    try std.testing.expectEqual(@as(usize, ROUNDED), rounded);

    var wrong: usize = 0;
    var at: usize = 0;
    while (at < rows) : (at += M) {
        for (0..M) |m| {
            const r: usize = @min(at + m, rows - 1);
            @memcpy(logits.hostSlice(u16).?[m * E ..][0..E], w_r.hostSlice(u16).?[r * E ..][0..E]);
        }
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{ .logits = logits, .inds = inds, .scores = scores });
        enc.end();
        _ = try cb.commitAndWait();
        const here: usize = @min(M, rows - at);
        for (0..here) |m| {
            var picked: [E]bool = @splat(false);
            for (inds.hostSlice(u32).?[m * TOPK ..][0..TOPK]) |e| picked[e] = true;
            if (comparable[at + m] and !std.mem.eql(bool, &picked, &stock[at + m])) wrong += 1;
        }
    }
    std.debug.print("[hint-routing] rows with other experts than stock: softmax router {d}, of {d}\n", .{ wrong, rows - rounded });
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

// tools/gen_oq4e_model_reference.py reads the pack from QWEN4_OQ4E_PACK_OUT. Without it, a temporary folder is used.
test "qwen4 oQ4e reference pack: write it to QWEN4_OQ4E_PACK_OUT for tools/gen_oq4e_model_reference.py" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [128]u8 = undefined;
    const out = if (std.c.getenv("QWEN4_OQ4E_PACK_OUT")) |dir|
        std.mem.span(dir)
    else
        try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    const cfg_json = try buildOq4ePack(out, .quantized);
    std.testing.allocator.free(cfg_json);
}

const OQ4E_LOADER_REF_BYTES: usize = (32 + 256 + 256) * 4;

fn expectOq4eLoaderBitExact(handle: *anyopaque, ref_bytes: []const u8) !void {
    try std.testing.expectEqual(OQ4E_LOADER_REF_BYTES, ref_bytes.len);
    const weights = qwen4.vtable.debugModelWeights(handle) orelse return error.TestUnexpectedResult;

    const inv_t = weights.attn_rope_inv_freq_f32 orelse return error.TestUnexpectedResult;
    const got_inv_f32 = inv_t.hostSlice(f32) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 32), got_inv_f32.len);
    var want_inv_bits: [32]u32 = undefined;
    @memcpy(std.mem.asBytes(&want_inv_bits), ref_bytes[0 .. 32 * 4]);
    const got_inv_bits: *const [32]u32 = @ptrCast(got_inv_f32.ptr);
    try std.testing.expectEqualSlices(u32, &want_inv_bits, got_inv_bits);

    var found_full = false;
    for (weights.layers) |lw| {
        switch (lw.attn) {
            .full => |full| {
                const q_t = full.q_norm_f32 orelse return error.TestUnexpectedResult;
                const k_t = full.k_norm_f32 orelse return error.TestUnexpectedResult;
                const got_q_f32 = q_t.hostSlice(f32) orelse return error.TestUnexpectedResult;
                const got_k_f32 = k_t.hostSlice(f32) orelse return error.TestUnexpectedResult;
                try std.testing.expectEqual(@as(usize, 256), got_q_f32.len);
                try std.testing.expectEqual(@as(usize, 256), got_k_f32.len);
                var want_q_bits: [256]u32 = undefined;
                var want_k_bits: [256]u32 = undefined;
                @memcpy(std.mem.asBytes(&want_q_bits), ref_bytes[32 * 4 .. (32 + 256) * 4]);
                @memcpy(std.mem.asBytes(&want_k_bits), ref_bytes[(32 + 256) * 4 .. OQ4E_LOADER_REF_BYTES]);
                const got_q_bits: *const [256]u32 = @ptrCast(got_q_f32.ptr);
                const got_k_bits: *const [256]u32 = @ptrCast(got_k_f32.ptr);
                try std.testing.expectEqualSlices(u32, &want_q_bits, got_q_bits);
                try std.testing.expectEqualSlices(u32, &want_k_bits, got_k_bits);
                found_full = true;
                break;
            },
            .linear => {},
        }
    }
    try std.testing.expect(found_full);
}

test "qwen4 oQ4e loader bit-exactness (inv_freq and F32 1+w q/k norms vs stock MLX 0.33.0)" {
    var probe_ctx = try qs.Context.init(std.testing.allocator);
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const vt = qwen4.vtable.loadVtableV3();
    const VOCAB = 1024;
    const LENS_COUNT: usize = 7;
    const REF_LEN = 3 * VOCAB * 4;
    const REFERENCE_RAW align(4) = @embedFile("data/oq4e_model_reference.safetensors").*;
    const REFERENCE = comptime @import("oq4e_decode_fixture.zig").safetensorsPayload(&REFERENCE_RAW);
    comptime std.debug.assert(REFERENCE.len == 32 + LENS_COUNT * REF_LEN + OQ4E_LOADER_REF_BYTES);

    const env = struct {
        extern "c" fn unsetenv([*:0]const u8) c_int;
    };
    _ = env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
    defer _ = env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");

    const dir = ".zig-cache/test-qwen4-oq4e-loader-exact";
    const cfg_json = try buildOq4ePack(dir, .quantized);
    defer alloc.free(cfg_json);
    defer std.Io.Dir.cwd().deleteTree(std.Io.Threaded.global_single_threaded.io(), dir) catch {};

    const st_path = try std.fs.path.join(alloc, &.{ dir, "model.safetensors" });
    defer alloc.free(st_path);
    const pack_bytes = try std.Io.Dir.cwd().readFileAlloc(std.Io.Threaded.global_single_threaded.io(), st_path, alloc, .limited(1 << 30));
    defer alloc.free(pack_bytes);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(pack_bytes, &sha, .{});
    try std.testing.expectEqualSlices(u8, REFERENCE[0..32], &sha);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 8192,
        .max_concurrent = 1,
        .memory_budget = 16 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":2048}"),
        .host = &host,
    };
    var info: qwen4.vtable.QsModelInfo = .{};
    var ov: qwen4.vtable.Verdict = .{};
    const handle = vt.open.?(&open_req, &info, &ov) orelse {
        std.debug.print("[oq4e-loader-exact] open failed: code={s} why={s}\n", .{ @tagName(ov.code), ov.whySlice() });
        return error.TestUnexpectedResult;
    };
    defer vt.close.?(handle);
    try std.testing.expect(ov.isOk());
    try expectOq4eLoaderBitExact(handle, REFERENCE[32 + LENS_COUNT * REF_LEN ..]);
    std.debug.print("[oq4e-loader-exact] PASS (inv_freq 32/32, q_norm_f32 256/256, k_norm_f32 256/256 bit-exact)\n", .{});
}

test "qwen4 oQ4e real-layout live GPU E2E (first 4 layers of the pack's tensor table, prefill/decode against stock MLX, rt_jit==0)" {
    var probe_ctx = try qs.Context.init(std.testing.allocator);
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    const rt_before = probe_ctx.dev.runtimeCompileCount();
    const late_before = qwen4.fc_dispatch.lateFcSpecializations();
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const vt = qwen4.vtable.loadVtableV3();
    const VOCAB = 1024;
    // Prefill lengths of the first-token ladder up to a second prefill chunk and past the QSA budget;
    // each is followed by 17 decode steps; the first and the last are compared.
    const LENS = [_]usize{ 1, 4, 16, 65, 131, 563, 2600 };
    const VIEWS = LENS.len * 3;
    const RUNS = 4;
    // Stock MLX 0.33.0 running oMLX's Qwen4 on the same pack (tools/gen_oq4e_model_reference.py).
    const REFERENCE_RAW align(4) = @embedFile("data/oq4e_model_reference.safetensors").*;
    const REFERENCE = comptime @import("oq4e_decode_fixture.zig").safetensorsPayload(&REFERENCE_RAW);
    const REF_LEN = 3 * VOCAB * 4;
    comptime std.debug.assert(REFERENCE.len == 32 + LENS.len * REF_LEN + OQ4E_LOADER_REF_BYTES);
    const logits = try alloc.alloc([VOCAB]f32, VIEWS * RUNS);
    defer alloc.free(logits);

    // Run 0 and 1: the pack as stored. 2: the same gate in BF16. 3: another gate.
    // Plain-decode reference loop runs with drafting explicitly disabled (`MLX_SERVE_QWEN4_MTP_DEPTH=0`);
    // linear MTP drafting on oQ4e is tested right below (and DFlash2 stays refused on oQ4e).
    const env = struct {
        extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
        extern "c" fn unsetenv([*:0]const u8) c_int;
    };
    _ = env.setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "0", 1);
    defer _ = env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
    for (0..RUNS) |run| {
        const form: GateForm = switch (run) {
            2 => .same_in_bf16,
            3 => .other_in_bf16,
            else => .quantized,
        };
        var db: [96]u8 = undefined;
        const dir = try std.fmt.bufPrint(&db, ".zig-cache/test-qwen4-oq4e-real-layout-{s}", .{@tagName(form)});
        const cfg_json = try buildOq4ePack(dir, form);
        defer alloc.free(cfg_json);
        if (run == 0) {
            // The reference belongs to exactly these weights.
            const st_path = try std.fs.path.join(alloc, &.{ dir, "model.safetensors" });
            defer alloc.free(st_path);
            const pack_bytes = try std.Io.Dir.cwd().readFileAlloc(std.Io.Threaded.global_single_threaded.io(), st_path, alloc, .limited(1 << 30));
            defer alloc.free(pack_bytes);
            var sha: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(pack_bytes, &sha, .{});
            try std.testing.expectEqualSlices(u8, REFERENCE[0..32], &sha);
        }

        const options: []const u8 = "{\"route\":\"oq4e\",\"prefill_chunk\":2048}";
        var dummy_ctx: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
        const open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 16 * 1024 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of(options),
            .host = &host,
        };
        var info: qwen4.vtable.QsModelInfo = .{};
        var ov: qwen4.vtable.Verdict = .{};
        const handle = vt.open.?(&open_req, &info, &ov) orelse {
            std.debug.print("[oq4e-real-layout] open failed: code={s} why={s}\n", .{ @tagName(ov.code), ov.whySlice() });
            return error.TestUnexpectedResult;
        };
        defer vt.close.?(handle);
        try std.testing.expect(ov.isOk());
        try std.testing.expectEqual(@as(u32, 0), info.max_draft_tokens);
        if (run == 0) {
            try expectOq4eLoaderBitExact(handle, REFERENCE[32 + LENS.len * REF_LEN ..]);
        }

        for (LENS, 0..) |len, li| {
            var prompt: [2600]u32 = undefined;
            for (prompt[0..len], 0..) |*p, i| p.* = @intCast(splitmix64(i) % VOCAB);
            const toks = qwen4.vtable.Span(u32).of(prompt[0..len]);
            var slot: u64 = 99;
            var cached: u32 = 99;
            const hint: qwen4.vtable.CacheHint = .{};
            try std.testing.expect(vt.alloc_slot.?(handle, @intCast(li + 1), toks, &hint, &slot, &cached).isOk());
            defer vt.free_slot.?(handle, slot, 0, 0);
            const view = logits[run * VIEWS + li * 3 ..][0..3];

            var pf_len: usize = 0;
            var pos: usize = 0;
            while (pos < len) {
                const n: usize = @min(len - pos, 2048);
                const is_last = pos + n == len;
                const v = vt.prefill.?(handle, slot, qwen4.vtable.Span(u32).of(prompt[pos..][0..n]), @intCast(pos), is_last, if (is_last) &view[0] else null, if (is_last) VOCAB else 0, &pf_len);
                if (!v.isOk()) std.debug.print("[oq4e-real-layout] prefill len={d} failed: {s}\n", .{ len, v.whySlice() });
                try std.testing.expect(v.isOk());
                pos += n;
            }
            try std.testing.expectEqual(@as(usize, VOCAB), pf_len);

            var dl_len: usize = 0;
            const slots = [_]u64{slot};
            const next = [_]u32{77};
            try std.testing.expect(vt.decode_step.?(handle, qwen4.vtable.Span(u64).of(&slots), qwen4.vtable.Span(u32).of(&next), &view[1], VOCAB, &dl_len).isOk());
            try std.testing.expectEqual(@as(usize, VOCAB), dl_len);

            // V07 + V03/V04: verify_step on oQ4e (and/or 15 drafts) MUST refuse fail-closed.
            var drafts: [15]u32 = undefined;
            for (&drafts, 0..) |*d, i| d.* = @intCast(81 + i);
            var vl: [16 * VOCAB]f32 = undefined;
            var vl_len: usize = 0;
            const vv = vt.verify_step.?(handle, slot, 78, qwen4.vtable.Span(u32).of(&drafts), &vl, vl.len, &vl_len);
            try std.testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, vv.code);
            try std.testing.expectEqual(@as(usize, 0), vl_len);
            for ([_]u32{ 78, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95 }) |tok| {
                const one = [_]u32{tok};
                try std.testing.expect(vt.decode_step.?(handle, qwen4.vtable.Span(u64).of(&slots), qwen4.vtable.Span(u32).of(&one), &view[2], VOCAB, &dl_len).isOk());
            }
        }
        std.debug.print("[oq4e-real-layout] run {d} ({s})\n", .{ run, @tagName(form) });
        std.Io.Dir.cwd().deleteTree(std.Io.Threaded.global_single_threaded.io(), dir) catch {};
    }

    // oQ4e linear MTP drafting E2E check:
    //   1) Opens cleanly with `MLX_SERVE_QWEN4_MTP_DEPTH=4`
    //   2) Linear verify (`M = 4..6`) matches sequential `M = 1` plain decode 0-ULP across:
    //      - dense Plan 1 (`past = 16`),
    //      - 1024-key straddle (`past = 1021`, `M = 6` -> `1022..1027`),
    //      - dense Plan 2 (`past = 1100`),
    //      - sparse QSA (`past = 2600`),
    //   3) Partial-accept (0, 1, 2) and full-accept (3) F32 GDN replay + KV/QSA/PLE/MTP commit
    //      leaves subsequent `M = 1` logits 0-ULP bit-identical to sequential `M = 1` decode!
    {
        _ = env.setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "4", 1);
        defer _ = env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        const dir = ".zig-cache/test-qwen4-oq4e-real-layout-mtp-e2e";
        const cfg_json = try buildOq4ePack(dir, .quantized);
        defer alloc.free(cfg_json);
        defer std.Io.Dir.cwd().deleteTree(std.Io.Threaded.global_single_threaded.io(), dir) catch {};
        var dummy_ctx: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
        const open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 8192,
            .max_concurrent = 2,
            .memory_budget = 16 * 1024 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":2048}"),
            .host = &host,
        };
        var info: qwen4.vtable.QsModelInfo = .{};
        var ov: qwen4.vtable.Verdict = .{};
        const handle = vt.open.?(&open_req, &info, &ov) orelse {
            std.debug.print("[oq4e-mtp-e2e] open failed: code={s} why={s}\n", .{ @tagName(ov.code), ov.whySlice() });
            return error.TestUnexpectedResult;
        };
        defer vt.close.?(handle);
        try std.testing.expect(ov.isOk());
        try std.testing.expectEqual(@as(u32, 4), qwen4.vtable.internalMaxDraftTokens(handle));
        try std.testing.expectEqual(@as(u32, 4), qwen4.vtable.maxDraftAt(handle, 2046));
        try std.testing.expectEqual(@as(u32, 1), qwen4.vtable.maxDraftAt(handle, 2049));
        try std.testing.expectEqual(@as(u32, 0), qwen4.vtable.maxDraftAt(handle, 2050));
        try std.testing.expectEqual(std.math.maxInt(u32), qwen4.vtable.maxDraftAt(handle, 2051));
        try std.testing.expectEqual(std.math.maxInt(u32), qwen4.vtable.maxDraftAt(handle, 2600));

        const CheckCase = struct { past: usize, drafts: []const u32, accept: u32 };
        const cases = [_]CheckCase{
            .{ .past = 16, .drafts = &.{ 11, 22, 33, 44 }, .accept = 0 },
            .{ .past = 16, .drafts = &.{ 11, 22, 33, 44 }, .accept = 2 },
            .{ .past = 16, .drafts = &.{ 11, 22, 33, 44 }, .accept = 4 },
            .{ .past = 1021, .drafts = &.{ 51, 52, 53, 54, 55 }, .accept = 3 }, // straddles 1024!
            .{ .past = 1100, .drafts = &.{ 61, 62, 63 }, .accept = 1 },
            .{ .past = 2051, .drafts = &.{ 71, 72, 73, 74 }, .accept = 2 }, // first sparse token (NS=64 vs NS=65, tail=3->0)!
            .{ .past = 2600, .drafts = &.{ 81, 82, 83, 84, 85, 86, 87 }, .accept = 4 }, // deep sparse 8-row verify + partial accept!
        };
        const prompt_buf = try alloc.alloc(u32, 2600);
        defer alloc.free(prompt_buf);
        for (prompt_buf, 0..) |*p, i| p.* = @intCast(splitmix64(i + 7) % VOCAB);

        for (cases, 0..) |tc, ci| {
            var sl_plain: u64 = 99;
            var sl_spec: u64 = 99;
            var c_p: u32 = 0;
            var c_s: u32 = 0;
            const hint: qwen4.vtable.CacheHint = .{};
            const pspan = qwen4.vtable.Span(u32).of(prompt_buf[0..tc.past]);
            try std.testing.expect(vt.alloc_slot.?(handle, @intCast(100 + ci * 2), pspan, &hint, &sl_spec, &c_s).isOk());
            defer vt.free_slot.?(handle, sl_spec, 0, 0);
            try std.testing.expect(vt.alloc_slot.?(handle, @intCast(101 + ci * 2), pspan, &hint, &sl_plain, &c_p).isOk());
            defer vt.free_slot.?(handle, sl_plain, 0, 0);

            // Prefill both slots identically.
            for ([_]u64{ sl_plain, sl_spec }) |sl| {
                var pf_buf: [VOCAB]f32 = undefined;
                var pf_len: usize = 0;
                var pos: usize = 0;
                while (pos < tc.past) {
                    const n: usize = @min(tc.past - pos, 2048);
                    const is_last = pos + n == tc.past;
                    try std.testing.expect(vt.prefill.?(handle, sl, qwen4.vtable.Span(u32).of(prompt_buf[pos..][0..n]), @intCast(pos), is_last, if (is_last) &pf_buf else null, if (is_last) VOCAB else 0, &pf_len).isOk());
                    pos += n;
                }
            }

            const root_tok: u32 = 90;
            const m_tot: usize = 1 + tc.drafts.len;
            var seq_toks: [8]u32 = undefined;
            seq_toks[0] = root_tok;
            @memcpy(seq_toks[1..m_tot], tc.drafts);

            // Speculative linear verify on `sl_spec` (read-only on live state).
            var vl: [8]?[]const f32 = @splat(null);
            const vv = qwen4.vtable.verifyLinearSlice(handle, @intCast(sl_spec), root_tok, qwen4.vtable.Span(u32).of(tc.drafts), &vl);
            try std.testing.expect(vv.isOk());
            var ver_logits: [8][VOCAB]f32 = undefined;
            for (0..m_tot) |ri| {
                @memcpy(&ver_logits[ri], vl[ri].?[0..VOCAB]);
            }

            // Sequential M=1 plain decode on `sl_plain` for all `m_tot` tokens: compare EVERY verify row 0-ULP!
            const k_commit: usize = 1 + @as(usize, tc.accept);
            var plain_after_k: [VOCAB]f32 = undefined;
            for (0..m_tot) |ri| {
                var dl: ?[]const f32 = null;
                try std.testing.expect(qwen4.vtable.decodeStepSlice(handle, @intCast(sl_plain), seq_toks[ri], &dl).isOk());
                const pl = dl.?[0..VOCAB];
                for (0..VOCAB) |vi| {
                    if (@as(u32, @bitCast(pl[vi])) != @as(u32, @bitCast(ver_logits[ri][vi]))) {
                        std.debug.print("[oq4e-mtp-e2e] MISMATCH past={d} row={d} vocab={d}: plain={d} (0x{x}) vs ver={d} (0x{x})\n", .{
                            tc.past, ri, vi, pl[vi], @as(u32, @bitCast(pl[vi])), ver_logits[ri][vi], @as(u32, @bitCast(ver_logits[ri][vi])),
                        });
                        return error.TestExpectedEqual;
                    }
                }
            }

            // Commit `tc.accept` drafts on `sl_spec` (replaying F32 GDN on partial accept or swapping on full accept),
            // then run ONE follow-up M=1 decode on both `sl_spec` and a fresh `sl_plain` that advanced `k_commit` tokens!
            const cv = qwen4.vtable.commitSpeculative(handle, @intCast(sl_spec), tc.accept, seq_toks[0..k_commit]);
            try std.testing.expect(cv.isOk());

            const probe_tok: u32 = 123;
            {
                var dl_s: ?[]const f32 = null;
                try std.testing.expect(qwen4.vtable.decodeStepSlice(handle, @intCast(sl_spec), probe_tok, &dl_s).isOk());
                var spec_post: [VOCAB]f32 = undefined;
                @memcpy(&spec_post, dl_s.?[0..VOCAB]);

                // Re-prefill `sl_plain` and run `k_commit` sequential M=1 decodes + `probe_tok`.
                vt.free_slot.?(handle, sl_plain, 0, 0);
                try std.testing.expect(vt.alloc_slot.?(handle, @intCast(200 + ci), pspan, &hint, &sl_plain, &c_p).isOk());
                var pf2: [VOCAB]f32 = undefined;
                var pf2_len: usize = 0;
                var pos2: usize = 0;
                while (pos2 < tc.past) {
                    const n: usize = @min(tc.past - pos2, 2048);
                    const is_last = pos2 + n == tc.past;
                    try std.testing.expect(vt.prefill.?(handle, sl_plain, qwen4.vtable.Span(u32).of(prompt_buf[pos2..][0..n]), @intCast(pos2), is_last, if (is_last) &pf2 else null, if (is_last) VOCAB else 0, &pf2_len).isOk());
                    pos2 += n;
                }
                for (0..k_commit) |ki| {
                    var dl_p: ?[]const f32 = null;
                    try std.testing.expect(qwen4.vtable.decodeStepSlice(handle, @intCast(sl_plain), seq_toks[ki], &dl_p).isOk());
                }
                var dl_p2: ?[]const f32 = null;
                try std.testing.expect(qwen4.vtable.decodeStepSlice(handle, @intCast(sl_plain), probe_tok, &dl_p2).isOk());
                @memcpy(&plain_after_k, dl_p2.?[0..VOCAB]);

                for (0..VOCAB) |vi| {
                    if (@as(u32, @bitCast(plain_after_k[vi])) != @as(u32, @bitCast(spec_post[vi]))) {
                        std.debug.print("[oq4e-mtp-e2e] POST-COMMIT MISMATCH past={d} accept={d} vocab={d}: plain={d} vs spec={d}\n", .{
                            tc.past, tc.accept, vi, plain_after_k[vi], spec_post[vi],
                        });
                        return error.TestExpectedEqual;
                    }
                }
            }
            std.debug.print("[oq4e-mtp-e2e] PASS past={d} drafts={d} accept={d} (0-ULP verify + post-commit)\n", .{ tc.past, tc.drafts.len, tc.accept });
        }

        // Test 1-CB chained `runGreedySpeculativeRound` on `past = 16` and `past = 2600` (sparse!),
        // AND dense->sparse 2052 boundary enforcement (`maxDraft(2051, kv_pos)`).
        {
            var sl_ch: u64 = 99;
            var c_ch: u32 = 0;
            const hint: qwen4.vtable.CacheHint = .{};
            try std.testing.expect(vt.alloc_slot.?(handle, 300, qwen4.vtable.Span(u32).of(prompt_buf[0..16]), &hint, &sl_ch, &c_ch).isOk());
            defer vt.free_slot.?(handle, sl_ch, 0, 0);
            var pf_buf: [VOCAB]f32 = undefined;
            var pf_len: usize = 0;
            try std.testing.expect(vt.prefill.?(handle, sl_ch, qwen4.vtable.Span(u32).of(prompt_buf[0..16]), 0, true, &pf_buf, VOCAB, &pf_len).isOk());
            var dbuf: [4]u32 = @splat(0);
            var abuf: [5]u32 = @splat(0);
            var nd: u32 = 0;
            try std.testing.expect(qwen4.vtable.runGreedySpeculativeRound(handle, @intCast(sl_ch), 42, 4, &dbuf, &abuf, &nd).isOk());
            try std.testing.expectEqual(@as(u32, 4), nd);
        }
        {
            // Dense->sparse boundary at `past = 2046`: 4 drafts (`total_kv = 2051`, dense) succeeds,
            // 5 drafts (`total_kv = 2052`, crosses boundary) is refused pre-GPU, and at `past = 2050`
            // (`maxDraft == 0`) even 1 draft is refused and `runGreedySpeculativeRound` returns `n_draft == 0`.
            var sl_cap: u64 = 99;
            var c_cap: u32 = 0;
            const hint: qwen4.vtable.CacheHint = .{};
            try std.testing.expect(vt.alloc_slot.?(handle, 302, qwen4.vtable.Span(u32).of(prompt_buf[0..2046]), &hint, &sl_cap, &c_cap).isOk());
            defer vt.free_slot.?(handle, sl_cap, 0, 0);
            var pf_buf: [VOCAB]f32 = undefined;
            var pf_len: usize = 0;
            try std.testing.expect(vt.prefill.?(handle, sl_cap, qwen4.vtable.Span(u32).of(prompt_buf[0..2046]), 0, true, &pf_buf, VOCAB, &pf_len).isOk());
            var vl_cap: [8]?[]const f32 = @splat(null);
            try std.testing.expect(qwen4.vtable.verifyLinearSlice(handle, @intCast(sl_cap), 42, qwen4.vtable.Span(u32).of(&.{ 71, 72, 73, 74 }), &vl_cap).isOk());
            const vv_cross = qwen4.vtable.verifyLinearSlice(handle, @intCast(sl_cap), 42, qwen4.vtable.Span(u32).of(&.{ 71, 72, 73, 74, 75 }), &vl_cap);
            try std.testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, vv_cross.code);
            // Advance 4 tokens to `kv_pos = 2050` (`maxDraft == 0`): 1 draft is refused, round returns `n_draft == 0`.
            for (0..4) |di| {
                var dl_cap: ?[]const f32 = null;
                try std.testing.expect(qwen4.vtable.decodeStepSlice(handle, @intCast(sl_cap), @intCast(42 + di), &dl_cap).isOk());
            }
            const vv_2050 = qwen4.vtable.verifyLinearSlice(handle, @intCast(sl_cap), 46, qwen4.vtable.Span(u32).of(&.{71}), &vl_cap);
            try std.testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, vv_2050.code);
            var dbuf_b: [4]u32 = @splat(0);
            var abuf_b: [5]u32 = @splat(0);
            var nd_b: u32 = 99;
            try std.testing.expect(qwen4.vtable.runGreedySpeculativeRound(handle, @intCast(sl_cap), 46, 4, &dbuf_b, &abuf_b, &nd_b).isOk());
            try std.testing.expectEqual(@as(u32, 0), nd_b);
            std.debug.print("[oq4e-mtp-e2e] PASS past=2046/2050 dense->sparse boundary guard\n", .{});
        }
        {
            var sl_hi: u64 = 99;
            var c_hi: u32 = 0;
            const hint: qwen4.vtable.CacheHint = .{};
            try std.testing.expect(vt.alloc_slot.?(handle, 301, qwen4.vtable.Span(u32).of(prompt_buf[0..2600]), &hint, &sl_hi, &c_hi).isOk());
            defer vt.free_slot.?(handle, sl_hi, 0, 0);
            var pf_buf: [VOCAB]f32 = undefined;
            var pf_len: usize = 0;
            try std.testing.expect(vt.prefill.?(handle, sl_hi, qwen4.vtable.Span(u32).of(prompt_buf[0..2048]), 0, false, null, 0, &pf_len).isOk());
            try std.testing.expect(vt.prefill.?(handle, sl_hi, qwen4.vtable.Span(u32).of(prompt_buf[2048..2600]), 2048, true, &pf_buf, VOCAB, &pf_len).isOk());
            // Sparse verify + chained drafter both succeed cleanly past 2,048 tokens (#114)!
            var vl_hi: [8]?[]const f32 = @splat(null);
            try std.testing.expect(qwen4.vtable.verifyLinearSlice(handle, @intCast(sl_hi), 42, qwen4.vtable.Span(u32).of(&.{ 71, 72, 73 }), &vl_hi).isOk());
            var dbuf: [4]u32 = @splat(0);
            var abuf: [5]u32 = @splat(0);
            var nd: u32 = 0;
            try std.testing.expect(qwen4.vtable.runGreedySpeculativeRound(handle, @intCast(sl_hi), 42, 4, &dbuf, &abuf, &nd).isOk());
            try std.testing.expectEqual(@as(u32, 4), nd);
            std.debug.print("[oq4e-mtp-e2e] PASS past=2600 sparse verify + chained draft (n_draft=4)\n", .{});
        }
    }

    // A valid draft_model on oQ4e (which supports linear MTP only, not DFlash2): the pack opens
    // without DFlash2 (falling back to linear MTP), the startup line says why, and the logits are
    // those of run 0 (compared with stock MLX below).
    {
        const io = std.Io.Threaded.global_single_threaded.io();
        const dir = ".zig-cache/test-qwen4-oq4e-real-layout-refuse-df2";
        const df2_dir = ".zig-cache/test-qwen4-oq4e-real-layout-dummy-df2";
        const cfg_json = try buildOq4ePack(dir, .quantized);
        defer alloc.free(cfg_json);
        defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};
        try std.Io.Dir.cwd().createDirPath(io, df2_dir);
        defer std.Io.Dir.cwd().deleteTree(io, df2_dir) catch {};
        const df2_cfg_path = try std.fs.path.join(alloc, &.{ df2_dir, "config.json" });
        defer alloc.free(df2_cfg_path);
        const df2_cfg_json =
            \\{"hidden_size":2048,"vocab_size":1024,"num_hidden_layers":1,"num_attention_heads":16,
            \\"num_key_value_heads":2,"head_dim":128,"intermediate_size":6144,"sliding_window":2048,
            \\"block_size":8,"mask_token_id":1,"dflash_config":{"target_layer_ids":[0,1,2]}}
        ;
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = df2_cfg_path, .data = df2_cfg_json });

        var dummy_ctx: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
        const open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 16 * 1024 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":2048,\"draft_model\":\"../test-qwen4-oq4e-real-layout-dummy-df2\"}"),
            .host = &host,
        };
        var info: qwen4.vtable.QsModelInfo = .{};
        var ov: qwen4.vtable.Verdict = .{};
        const handle = vt.open.?(&open_req, &info, &ov) orelse {
            std.debug.print("[oq4e-real-layout] open with draft_model failed: {s}\n", .{ov.whySlice()});
            return error.TestUnexpectedResult;
        };
        defer vt.close.?(handle);
        try std.testing.expect(ov.isOk());
        try std.testing.expectEqual(@as(u32, 0), info.max_draft_tokens);
        try std.testing.expectEqual(@as(u32, 4), qwen4.vtable.internalMaxDraftTokens(handle));
        try std.testing.expect(std.mem.indexOf(u8, info.startupSlice(), "drafter=mtp (dflash2: ") != null);

        const li = 2;
        const len = LENS[li];
        var prompt: [len]u32 = undefined;
        for (&prompt, 0..) |*p, i| p.* = @intCast(splitmix64(i) % VOCAB);
        const toks = qwen4.vtable.Span(u32).of(&prompt);
        var slot: u64 = 99;
        var cached: u32 = 99;
        const hint: qwen4.vtable.CacheHint = .{};
        try std.testing.expect(vt.alloc_slot.?(handle, 1, toks, &hint, &slot, &cached).isOk());
        defer vt.free_slot.?(handle, slot, 0, 0);
        var got: [VOCAB]f32 = undefined;
        var got_len: usize = 0;
        try std.testing.expect(vt.prefill.?(handle, slot, toks, 0, true, &got, VOCAB, &got_len).isOk());
        try std.testing.expectEqual(@as(usize, VOCAB), got_len);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&logits[li * 3]), std.mem.asBytes(&got));
        const slots = [_]u64{slot};
        const next = [_]u32{77};
        try std.testing.expect(vt.decode_step.?(handle, qwen4.vtable.Span(u64).of(&slots), qwen4.vtable.Span(u32).of(&next), &got, VOCAB, &got_len).isOk());
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&logits[li * 3 + 1]), std.mem.asBytes(&got));
    }

    const Diff = struct {
        /// Largest logit difference over the standard deviation of `a`.
        fn of(x: *const [VOCAB]f32, y: *const [VOCAB]f32) f32 {
            var sum: f32 = 0;
            for (x) |v| sum += v;
            const mean = sum / VOCAB;
            var sq: f32 = 0;
            var top: f32 = 0;
            for (x, y) |v, u| {
                sq += (v - mean) * (v - mean);
                top = @max(top, @abs(v - u));
            }
            return top / @sqrt(sq / VOCAB);
        }
    };
    for (0..VIEWS) |i| {
        const base = &logits[i];
        for (0..RUNS) |run| for (&logits[run * VIEWS + i]) |v| try std.testing.expect(std.math.isFinite(v));
        // Bit-exact across repeats at every prompt length (`turbonax` #77 DET_I32=2 scatter, zero float atomics).
        const again = Diff.of(base, &logits[VIEWS + i]);
        const same = Diff.of(base, &logits[2 * VIEWS + i]);
        var ref: [VOCAB]f32 = undefined;
        @memcpy(std.mem.asBytes(&ref), REFERENCE[32 + (i / 3) * REF_LEN + (i % 3) * VOCAB * 4 ..][0 .. VOCAB * 4]);
        const stock = Diff.of(&ref, base);
        const other = Diff.of(base, &logits[3 * VIEWS + i]);
        std.debug.print("[oq4e-real-layout] prompt={d} {s}: stock {d:.4} sd, again {d:.4} sd, same model in BF16 {d:.4} sd, other gate {d:.4} sd\n", .{ LENS[i / 3], ([_][]const u8{ "prefill", "decode", "17th decode" })[i % 3], stock, again, same, other });
        try std.testing.expectEqual(@as(f32, 0.0), again);
        // The quantized gate and the PLE scale have the right value at every step size: BF16 rounding
        // apart, the same model gives the same logits, and one with a different gate does not.
        try std.testing.expect(@max(again, same) * 8 < other);
        // Not bit equal: most steps round differently from stock's, by one unit in the last place.
        try std.testing.expect(stock * 4 < other);
    }

    var post_ctx = try qs.Context.init(std.testing.allocator);
    defer post_ctx.deinit();
    try std.testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
    try std.testing.expectEqual(rt_before, post_ctx.dev.runtimeCompileCount());
    std.debug.print("[oq4e-real-layout] PASS (late_fc=0, rt_jit=0)\n", .{});
}

test "qwen4_model GPU 0-ULP parity & sampler bit-equality: encodeTopKFiniteF32 (M=1..12, V=248320, k=1/20/64, ties, min_p, +/-Inf & qNaN)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const vocab: usize = 248320;
    const max_m: usize = 12;
    const max_k: usize = 64;

    const logits12 = try arena.allocTensor(&.{ @intCast(max_m), @intCast(vocab) }, .float32);
    const part_val = try arena.allocTensor(&.{ @intCast(max_m), 64 * @as(i32, @intCast(max_k)) }, .float32);
    const part_idx = try arena.allocTensor(&.{ @intCast(max_m), 64 * @as(i32, @intCast(max_k)) }, .int32);
    const out_val = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_k) }, .float32);
    const out_idx = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_k) }, .int32);
    const nf_flag = try arena.allocTensor(&.{1}, .uint32);

    const Pair = struct {
        v: f32,
        i: i32,
        fn better(_: void, a: @This(), b: @This()) bool {
            if (a.v != b.v) return a.v > b.v;
            return a.i < b.i;
        }
    };

    const cpuTopK = struct {
        fn run(row: []const f32, k: usize, out_pairs: []Pair) void {
            var n_kept: usize = 0;
            for (row, 0..) |v, idx| {
                if (!std.math.isFinite(v)) continue;
                const cand: Pair = .{ .v = v, .i = @intCast(idx) };
                if (n_kept < k) {
                    out_pairs[n_kept] = cand;
                    n_kept += 1;
                    var j = n_kept - 1;
                    while (j > 0 and Pair.better({}, out_pairs[j], out_pairs[j - 1])) : (j -= 1) {
                        const tmp = out_pairs[j - 1];
                        out_pairs[j - 1] = out_pairs[j];
                        out_pairs[j] = tmp;
                    }
                } else if (Pair.better({}, cand, out_pairs[k - 1])) {
                    out_pairs[k - 1] = cand;
                    var j = k - 1;
                    while (j > 0 and Pair.better({}, out_pairs[j], out_pairs[j - 1])) : (j -= 1) {
                        const tmp = out_pairs[j - 1];
                        out_pairs[j - 1] = out_pairs[j];
                        out_pairs[j] = tmp;
                    }
                }
            }
            while (n_kept < k) : (n_kept += 1) {
                out_pairs[n_kept] = .{ .v = -std.math.inf(f32), .i = std.math.maxInt(i32) };
            }
        }
    }.run;

    // Construct realistic + adversarial logit patterns across all 12 rows:
    // - Row 0: realistic peaky LLM logits with explicit distant multi-way ties & ties across k=20/64 boundaries
    // - Row 1: all-equal 0.0 / -0.0 tie across all 248,320 tokens (must pick 0..k-1!)
    // - Row 2: strictly increasing (worst-case reverse order: must pick vocab-1 down to vocab-k!)
    // - Rows 3..11: realistic random LLM logits with distinct top clusters + injected boundary ties
    var rng = std.Random.DefaultPrng.init(0x709C_1642);
    const r = rng.random();
    const lp = logits12.hostSlice(f32).?;
    for (0..max_m) |row| {
        const rs = lp[row * vocab .. (row + 1) * vocab];
        if (row == 1) {
            for (rs, 0..) |*v, i| v.* = if ((i & 1) == 0) 0.0 else -0.0;
        } else if (row == 2) {
            for (rs, 0..) |*v, i| v.* = -10.0 + @as(f32, @floatFromInt(i)) * 1.0e-4;
        } else {
            for (rs) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * 6.0;
            // Realistic peaky top ~80 tokens around 10..15 with explicit ties.
            for (0..80) |t| {
                const pos = (t * 3083 + row * 977 + 13) % vocab;
                rs[pos] = 15.0 - @as(f32, @floatFromInt(t / 3)) * 0.125;
            }
            // Explicit ties across distant blocks at top-1 and at k=20/k=64 boundary.
            rs[17 + row] = 16.5;
            rs[200017 + row] = 16.5;
            rs[5] = 14.25;
            rs[16384] = 14.25;
            rs[16385] = 14.25;
            rs[vocab - 1] = 14.25;
        }
    }

    // 1. Negative contract tests: k_req == 0 and k_req == 65 MUST fail closed.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits12,
            .part_val = part_val,
            .part_idx = part_idx,
            .out_val = out_val,
            .out_idx = out_idx,
            .nonfinite_flag = nf_flag,
            .k_req = 0,
        }));
        try std.testing.expectError(error.InvalidShape, qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits12,
            .part_val = part_val,
            .part_idx = part_idx,
            .out_val = out_val,
            .out_idx = out_idx,
            .nonfinite_flag = nf_flag,
            .k_req = 65,
        }));
        enc.end();
        cb.release();
    }

    // 2. Exact 0-ULP GPU Top-K parity against CPU full sort for EVERY row count M=1..12 and k in {1, 20, 64}.
    var ref_pairs: [max_m * max_k]Pair = undefined;
    for (0..max_m) |row| {
        cpuTopK(lp[row * vocab .. (row + 1) * vocab], max_k, ref_pairs[row * max_k .. (row + 1) * max_k]);
    }

    const ks = [_]u32{ 1, 20, 64 };
    for (ks) |k_req| {
        const ku: usize = @intCast(k_req);
        for (1..max_m + 1) |m_rows| {
            var lm = try qs.Tensor.initContiguous(logits12.mtlBuf(), logits12.byteOffset(), logits12.hostPtr(), &.{ @intCast(m_rows), @intCast(vocab) }, .float32);
            lm.owner = logits12.owner;
            var pv = try qs.Tensor.initContiguous(part_val.mtlBuf(), part_val.byteOffset(), part_val.hostPtr(), &.{ @intCast(m_rows), @intCast(64 * ku) }, .float32);
            pv.owner = part_val.owner;
            var pi = try qs.Tensor.initContiguous(part_idx.mtlBuf(), part_idx.byteOffset(), part_idx.hostPtr(), &.{ @intCast(m_rows), @intCast(64 * ku) }, .int32);
            pi.owner = part_idx.owner;
            var ov = try qs.Tensor.initContiguous(out_val.mtlBuf(), out_val.byteOffset(), out_val.hostPtr(), &.{ @intCast(m_rows), @intCast(ku) }, .float32);
            ov.owner = out_val.owner;
            var oi = try qs.Tensor.initContiguous(out_idx.mtlBuf(), out_idx.byteOffset(), out_idx.hostPtr(), &.{ @intCast(m_rows), @intCast(ku) }, .int32);
            oi.owner = out_idx.owner;

            @memset(ov.hostSlice(f32).?, -999.0);
            @memset(oi.hostSlice(i32).?, -999);
            nf_flag.hostSlice(u32).?[0] = 0;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = lm,
                .part_val = pv,
                .part_idx = pi,
                .out_val = ov,
                .out_idx = oi,
                .nonfinite_flag = nf_flag,
                .k_req = k_req,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
            const gv = ov.hostSlice(f32).?;
            const gi = oi.hostSlice(i32).?;
            for (0..m_rows) |row| {
                for (0..ku) |j| {
                    const exp = ref_pairs[row * max_k + j];
                    try std.testing.expectEqual(exp.i, gi[row * ku + j]);
                    try std.testing.expectEqual(@as(u32, @bitCast(exp.v)), @as(u32, @bitCast(gv[row * ku + j])));
                }
            }
        }
    }

    // 3. End-to-end old CPU path vs new GPU Top-K path bit-equality for BOTH plain M=1 sampling
    //    AND speculative branching-tree verify (M=1..12), across k=1/20/64, T=0.7/1.0, top_p=0.9/1.0, min_p=0/0.05/0.25.
    const Sampling = qwen4.engine_entry.Sampling;
    const RT = qwen4.engine_entry.Qwen4EngineRuntime;
    var cpu_scratch: RT.SamplerScratch = .{};
    defer cpu_scratch.deinit(alloc);
    var gpu_scratch: RT.SamplerScratch = .{};
    defer gpu_scratch.deinit(alloc);

    const configs = [_]Sampling{
        .{ .temperature = 0.7, .top_p = 0.9, .top_k = 1, .min_p = 0.0 },
        .{ .temperature = 0.7, .top_p = 0.9, .top_k = 20, .min_p = 0.0 },
        .{ .temperature = 0.7, .top_p = 0.9, .top_k = 20, .min_p = 0.05 },
        .{ .temperature = 0.7, .top_p = 0.9, .top_k = 20, .min_p = 0.25 },
        .{ .temperature = 0.7, .top_p = 1.0, .top_k = 20, .min_p = 0.0 },
        .{ .temperature = 1.0, .top_p = 0.9, .top_k = 64, .min_p = 0.0 },
        .{ .temperature = 1.0, .top_p = 0.9, .top_k = 64, .min_p = 0.08 },
        .{ .temperature = 1.0, .top_p = 1.0, .top_k = 64, .min_p = 0.0 },
    };

    for (configs) |samp| {
        const k_req = samp.top_k;
        const ku: usize = @intCast(k_req);
        var pv = try qs.Tensor.initContiguous(part_val.mtlBuf(), part_val.byteOffset(), part_val.hostPtr(), &.{ @intCast(max_m), @intCast(64 * ku) }, .float32);
        pv.owner = part_val.owner;
        var pi = try qs.Tensor.initContiguous(part_idx.mtlBuf(), part_idx.byteOffset(), part_idx.hostPtr(), &.{ @intCast(max_m), @intCast(64 * ku) }, .int32);
        pi.owner = part_idx.owner;
        var ov = try qs.Tensor.initContiguous(out_val.mtlBuf(), out_val.byteOffset(), out_val.hostPtr(), &.{ @intCast(max_m), @intCast(ku) }, .float32);
        ov.owner = out_val.owner;
        var oi = try qs.Tensor.initContiguous(out_idx.mtlBuf(), out_idx.byteOffset(), out_idx.hostPtr(), &.{ @intCast(max_m), @intCast(ku) }, .int32);
        oi.owner = out_idx.owner;
        nf_flag.hostSlice(u32).?[0] = 0;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits12,
            .part_val = pv,
            .part_idx = pi,
            .out_val = ov,
            .out_idx = oi,
            .nonfinite_flag = nf_flag,
            .k_req = k_req,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);

        const gv = ov.hostSlice(f32).?;
        const gi = oi.hostSlice(i32).?;

        // 3a. Plain M=1 sampling across every row (0..11) and 2 seeds.
        for (0..max_m) |row| {
            const full_row = lp[row * vocab .. (row + 1) * vocab];
            const tk_v = gv[row * ku .. (row + 1) * ku];
            const tk_i = gi[row * ku .. (row + 1) * ku];
            for (0..2) |seed_i| {
                var r_cpu = std.Random.DefaultPrng.init(0x5EED_0001 + seed_i * 97 + row);
                var r_gpu = std.Random.DefaultPrng.init(0x5EED_0001 + seed_i * 97 + row);
                const tok_cpu = RT.sampleNextTokenSliceWithScratch(alloc, &cpu_scratch, full_row, samp, &r_cpu);
                const tok_gpu = RT.sampleNextTokenTopKWithScratch(alloc, &gpu_scratch, tk_v, tk_i, samp, &r_gpu);
                try std.testing.expectEqual(tok_cpu, tok_gpu);
            }
        }

        // 3b. Branching speculative tree verify (M=MAX_VERIFY_TOKENS=8) across 8 seeds using actual top-K draft children!
        const tree_m: usize = qwen4.spec_decode.MAX_VERIFY_TOKENS;
        var tree: qwen4.spec_tree.SpecTree = .{
            .len = tree_m,
            .tokens = @splat(0),
            .parents = @splat(-1),
            .depths = @splat(0),
        };
        tree.tokens[0] = @intCast(gi[0]);
        // Build a branching tree with children drawn from each parent's real top candidates:
        // node 0 -> children 1, 2; node 1 -> children 3, 4; node 2 -> child 5; node 3 -> 6, 7.
        const parents_arr = [_]i16{ -1, 0, 0, 1, 1, 2, 3, 3 };
        const child_rank = [_]usize{ 0, 0, 1, 0, 1, 0, 0, 1 };
        for (1..tree_m) |ni| {
            const p: usize = @intCast(parents_arr[ni]);
            tree.parents[ni] = parents_arr[ni];
            tree.depths[ni] = tree.depths[p] + 1;
            const rk = @min(child_rank[ni], ku - 1);
            tree.tokens[ni] = @intCast(gi[p * ku + rk]);
        }
        const qd_tree = tree.toQuickDraftTree();
        const qd_sess = try qwen4.spec_decode.QuickDraftSession.createMtp(alloc, 0, 64, tree.tokens[0], @intCast(tree_m - 1));
        defer qd_sess.destroy();
        const packed_round = try qd_sess.packTreeRound(&qd_tree);
        defer qd_sess.abortRound(packed_round.round);

        var views: [tree_m]?[]const f32 = undefined;
        for (0..tree_m) |row| {
            views[row] = lp[row * vocab .. (row + 1) * vocab];
        }
        for (0..8) |seed_i| {
            const seed: u64 = 0xD7A5_1000 + seed_i * 131;
            const v_cpu = RT.verifyTreeStochasticLazy(alloc, &cpu_scratch, &packed_round, &views, samp, seed, &.{}, 32, 0.0);
            const v_gpu = RT.verifyTreeStochasticLazyFromSource(
                alloc,
                &gpu_scratch,
                &packed_round,
                .{ .topk = .{ .k = ku, .vals = gv[0 .. tree_m * ku], .ids = gi[0 .. tree_m * ku] } },
                samp,
                seed,
                &.{},
                32,
                0.0,
            );
            try std.testing.expectEqual(v_cpu.accepted, v_gpu.accepted);
            try std.testing.expectEqual(v_cpu.k_commit, v_gpu.k_commit);
            try std.testing.expectEqual(v_cpu.bonus_token, v_gpu.bonus_token);
            try std.testing.expectEqual(v_cpu.emitted_len, v_gpu.emitted_len);
            try std.testing.expectEqualSlices(u32, v_cpu.acceptedPathSlice(), v_gpu.acceptedPathSlice());
            try std.testing.expectEqualSlices(u32, v_cpu.committed_tokens[0..v_cpu.k_commit], v_gpu.committed_tokens[0..v_gpu.k_commit]);
            try std.testing.expectEqualSlices(u32, v_cpu.emitted[0..v_cpu.emitted_len], v_gpu.emitted[0..v_gpu.emitted_len]);
        }
    }

    // 4. Small vocab (V=13 < k=20): real items 0..12 exact, tail 13..19 sentinels.
    {
        const sv: usize = 13;
        const small_l = try arena.allocTensor(&.{ 1, @intCast(sv) }, .float32);
        const sl = small_l.hostSlice(f32).?;
        for (sl, 0..) |*v, i| v.* = -50.0 + @as(f32, @floatFromInt(i % 5));
        var sref: [20]Pair = undefined;
        cpuTopK(sl, 20, &sref);

        var pv = try qs.Tensor.initContiguous(part_val.mtlBuf(), part_val.byteOffset(), part_val.hostPtr(), &.{ 1, 64 * 20 }, .float32);
        pv.owner = part_val.owner;
        var pi = try qs.Tensor.initContiguous(part_idx.mtlBuf(), part_idx.byteOffset(), part_idx.hostPtr(), &.{ 1, 64 * 20 }, .int32);
        pi.owner = part_idx.owner;
        var ov = try qs.Tensor.initContiguous(out_val.mtlBuf(), out_val.byteOffset(), out_val.hostPtr(), &.{ 1, 20 }, .float32);
        ov.owner = out_val.owner;
        var oi = try qs.Tensor.initContiguous(out_idx.mtlBuf(), out_idx.byteOffset(), out_idx.hostPtr(), &.{ 1, 20 }, .int32);
        oi.owner = out_idx.owner;
        nf_flag.hostSlice(u32).?[0] = 0;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = small_l,
            .part_val = pv,
            .part_idx = pi,
            .out_val = ov,
            .out_idx = oi,
            .nonfinite_flag = nf_flag,
            .k_req = 20,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        for (0..20) |j| {
            try std.testing.expectEqual(sref[j].i, oi.hostSlice(i32).?[j]);
            try std.testing.expectEqual(@as(u32, @bitCast(sref[j].v)), @as(u32, @bitCast(ov.hostSlice(f32).?[j])));
        }
    }

    // 5. Non-finite detection: qNaN, +Inf, -Inf at start/middle/end of rows MUST set nonfinite_flag == 1
    //    AND never corrupt finite top-K entries.
    const bad_vals = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    const bad_locs = [_]struct { row: usize, col: usize }{
        .{ .row = 0, .col = 0 },
        .{ .row = 5, .col = 123456 },
        .{ .row = 11, .col = vocab - 1 },
    };
    for (bad_vals, bad_locs) |bv, loc| {
        const flat_idx = loc.row * vocab + loc.col;
        const saved = lp[flat_idx];
        lp[flat_idx] = bv;
        defer lp[flat_idx] = saved;

        var pv = try qs.Tensor.initContiguous(part_val.mtlBuf(), part_val.byteOffset(), part_val.hostPtr(), &.{ @intCast(max_m), 64 * 20 }, .float32);
        pv.owner = part_val.owner;
        var pi = try qs.Tensor.initContiguous(part_idx.mtlBuf(), part_idx.byteOffset(), part_idx.hostPtr(), &.{ @intCast(max_m), 64 * 20 }, .int32);
        pi.owner = part_idx.owner;
        var ov = try qs.Tensor.initContiguous(out_val.mtlBuf(), out_val.byteOffset(), out_val.hostPtr(), &.{ @intCast(max_m), 20 }, .float32);
        ov.owner = out_val.owner;
        var oi = try qs.Tensor.initContiguous(out_idx.mtlBuf(), out_idx.byteOffset(), out_idx.hostPtr(), &.{ @intCast(max_m), 20 }, .int32);
        oi.owner = out_idx.owner;
        nf_flag.hostSlice(u32).?[0] = 0;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits12,
            .part_val = pv,
            .part_idx = pi,
            .out_val = ov,
            .out_idx = oi,
            .nonfinite_flag = nf_flag,
            .k_req = 20,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 1), nf_flag.hostSlice(u32).?[0]);
        // Every returned entry must still be finite (NaN/Inf never poisons the bitonic sort).
        for (ov.hostSlice(f32).?) |v| try std.testing.expect(std.math.isFinite(v));
    }

    std.debug.print("[topk-finite-f32] PASS (M=1..12, V=248320+13, k=1/20/64, ties, min_p, plain+tree bit-exact vs CPU, NaN/+Inf/-Inf fail-closed)\n", .{});
}

test "qwen4 GPU parity: persistent grid-stride Hint4lUnpackG16U64 (max_tgs in 1..160) matches full grid 0-ULP" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();
    const Cases = [_]struct { rows: u32, k: u32 }{
        .{ .rows = 37, .k = 512 },   // tail-only
        .{ .rows = 263, .k = 512 },  // fast_full + partial tail
        .{ .rows = 512, .k = 2048 }, // 8 full blocks (exercises multi-stride for max_tgs=1,3)
        .{ .rows = 769, .k = 2048 }, // 12 full blocks + partial tail
    };
    for (Cases) |tc| {
        try arena.reset();
        const w_pack = try arena.allocTensor(&.{ @intCast(tc.rows), @intCast(tc.k / 2) }, .uint8);
        const m_scales = try arena.allocTensor(&.{ @intCast(tc.rows), @intCast(tc.k / 256) }, .uint64);
        const q_ref = try arena.allocTensor(&.{ @intCast(tc.rows), @intCast(tc.k) }, .int8);
        const q_got = try arena.allocTensor(&.{ @intCast(tc.rows), @intCast(tc.k) }, .int8);

        var rng = std.Random.DefaultPrng.init(0xC100_0001 + tc.rows * 13 + tc.k);
        const r = rng.random();
        for (w_pack.hostSlice(u8).?) |*b| b.* = r.int(u8);
        for (m_scales.hostSlice(u64).?) |*m| m.* = r.int(u64);
        @memset(q_ref.hostSlice(i8).?, 0);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeHint4lUnpackG16U64(ctx.dev, &ctx.pipelines, &enc, .{
                .w_pack = w_pack,
                .m_scales = m_scales,
                .q_out = q_ref,
                .total_rows = tc.rows,
                .k_dim = tc.k,
                .max_tgs = 0,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        for ([_]u32{ 1, 3, 40, 80, 160 }) |mt| {
            @memset(q_got.hostSlice(i8).?, 0x5A);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            const res = try qwen4_model.dispatch.encodeHint4lUnpackG16U64(ctx.dev, &ctx.pipelines, &enc, .{
                .w_pack = w_pack,
                .m_scales = m_scales,
                .q_out = q_got,
                .total_rows = tc.rows,
                .k_dim = tc.k,
                .max_tgs = mt,
            });
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expect(res.grid[0] <= mt);
            try std.testing.expectEqualSlices(i8, q_ref.hostSlice(i8).?, q_got.hostSlice(i8).?);
        }
    }
    std.debug.print("[qwen4 persistent Hint4lUnpackG16U64 0-ULP GPU parity] PASS\n", .{});
}

test "qwen4 #11 regression (RED on pre-fix): oQ4e M=1 decode past 2051 tokens uses exact BF16 QSA scoring (no INT8 k_pool quantization drift)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    // Three identical oQ4e-routed (`joined_qkvi == null`) fixtures at `kv_pos = 2100` (`nb_after = 525 > 512`):
    // - `fx_clean`: `k_pool[b, 64] = 0.0`, `k_pool[b, 65] = +0.40` for `b in 13..524`, `0.0` for `b in 0..12`.
    // - `fx_outlier`: identical to `fx_clean`, except `k_pool[b, 64] = 128.0` for every block `b`.
    // - `fx_allzero`: `k_pool[b, :] = 0.0` (tie-breaks to blocks `0..511`, proving block choice moves logits).
    // Because `idx_qk` zeros dim 64 on all 4 QSA query heads and `rope_dims = 64` leaves dim >= 64 unrotated,
    // `q_rot[h, 64] == 0.0` strictly, so `k_pool[b, 64] = 128.0` is mathematically orthogonal to `q_rot`
    // (`0.0 * 128.0 == 0.0`). Exact BF16 `encodeScoreDecode` + `.f32_t512_k512_d11` MUST give 0-ULP
    // identical logits between `fx_clean` and `fx_outlier` (selecting blocks `13..524`), whereas pre-fix
    // `encodeInt8RowQuant` + `encodeScoreI8` scales `k_pool` by `128/127`, rounds `0.40 -> 0`, and
    // selects blocks `0..511` instead.
    const kv_pos: u32 = 2100;
    const nb_cached: u32 = 525; // 2100 / 4, > 512 sparse QSA budget
    const h: usize = 2048;
    const qsa_hd: usize = 128;

    var max_control_diff: f32 = 0.0;
    for ([_]f32{ 0.40, -0.40 }) |sig| {
        var fx_clean = try TinyQwen4Fixture.init(&ctx, alloc);
        defer fx_clean.deinit(alloc);
        var fx_outlier = try TinyQwen4Fixture.init(&ctx, alloc);
        defer fx_outlier.deinit(alloc);
        var fx_allzero = try TinyQwen4Fixture.init(&ctx, alloc);
        defer fx_allzero.deinit(alloc);

        const fixtures = [_]*TinyQwen4Fixture{ &fx_clean, &fx_outlier, &fx_allzero };
        for (fixtures, 0..) |fx, fi| {
            // Layer 1 is the full-attention QSA layer (`full_attention_interval = 2`) with `joined_qkvi == null`,
            // entering the exact same `did_prep_idx_q == false` M=1 sparse QSA path as oQ4e.
            const full = &fx.weights.layers[1].attn.full;
            try std.testing.expect(full.joined_qkvi == null);
            // Zero `idx_qk` weight rows for dim 64 on all 4 Q heads, and make dim 65 non-zero
            // so `q_rot[h, 64] == 0.0` strictly and `q_rot[h, 65] != 0.0`.
            const idx_w = full.idx_qk.bf16.hostSlice(u16).?;
            @memset(idx_w, 0);
            for (0..4) |qh| {
                const row65 = (qh * qsa_hd + 65) * h;
                for (0..h) |c| idx_w[row65 + c] = qs.f32ToBf16(0.25);
            }
            for (full.idx_q_norm.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
            fx.slot.kv_pos = kv_pos;
            fx.slot.qsa_nb_cached[0] = nb_cached;
            fx.slot.qsa_k_tail_lens[0] = 0;

            // Sharp V contrast between blocks `0..12` (tokens `0..51`, V=+4.0) and `13..524` (V=-1.0).
            const kv_k = fx.slot.kv_k_caches[0].hostSlice(u16).?;
            const kv_v = fx.slot.kv_v_caches[0].hostSlice(u16).?;
            @memset(kv_k, qs.f32ToBf16(0.1));
            const kv_cap: usize = @intCast(fx.slot.kv_v_caches[0].shape[2]);
            for (0..2) |kh| {
                for (0..kv_pos) |t| {
                    const v_val: u16 = if (t < 13 * 4) qs.f32ToBf16(4.0) else qs.f32ToBf16(-1.0);
                    const base = (kh * kv_cap + t) * 256;
                    @memset(kv_v[base .. base + 256], v_val);
                }
            }

            // Populate `qsa_k_pools[0]` (`[nb_cached, 128]` BF16).
            const kp = fx.slot.qsa_k_pools[0].hostSlice(u16).?;
            @memset(kp, 0);
            for (0..nb_cached) |b| {
                if (fi == 1) kp[b * qsa_hd + 64] = qs.f32ToBf16(128.0);
                if (fi != 2 and b >= 13) kp[b * qsa_hd + 65] = qs.f32ToBf16(sig);
            }
        }

        const tok = [_]u32{7};
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        for (fixtures) |fx| {
            _ = try qwen4.routes.forward_dataflow.executeForwardStep(
                qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
                &fx.scratch_arena,
                &fx.weights,
                fx.cfg,
                .hint8,
                .decode_batch,
                &tok,
                &fx.slot,
                true,
                null,
                null,
                &tel,
            );
        }

        const l_clean = fx_clean.slot.logits_f32.hostSlice(f32).?[0..512];
        const l_outlier = fx_outlier.slot.logits_f32.hostSlice(f32).?[0..512];
        const l_allzero = fx_allzero.slot.logits_f32.hostSlice(f32).?[0..512];

        var max_clean_vs_outlier: f32 = 0.0;
        var max_clean_vs_allzero: f32 = 0.0;
        for (l_clean, l_outlier, l_allzero) |a, b, c| {
            try std.testing.expect(std.math.isFinite(a));
            try std.testing.expect(std.math.isFinite(b));
            try std.testing.expect(std.math.isFinite(c));
            max_clean_vs_outlier = @max(max_clean_vs_outlier, @abs(a - b));
            max_clean_vs_allzero = @max(max_clean_vs_allzero, @abs(a - c));
        }
        max_control_diff = @max(max_control_diff, max_clean_vs_allzero);
        std.debug.print(
            "[#11 oq4e-qsa-m1-2100 sig={d:.2}] max|clean - outlier|={d:.6}, max|clean - allzero|={d:.6}\n",
            .{ sig, max_clean_vs_outlier, max_clean_vs_allzero },
        );
        // Exact BF16 invariance: orthogonal channel `k_pool[:, 64] = 128.0` MUST NOT alter scores or logits (0-ULP).
        for (l_clean, l_outlier) |a, b| {
            try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
        }
    }
    // Sanity control: at least one sign selects `13..524` vs `0..511` and visibly moves final logits.
    try std.testing.expect(max_control_diff > 1e-3);
}

test "qwen4#155: the unfused index query norm has the bits of the fused prep kernels" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const J: usize = 9856; // joined q/k/v/index row
    const IDX_OFF: usize = 9216; // index query (4 x 128), then the index key (128)
    const theta: f32 = 10_000_000.0;
    const eps: f32 = 1e-6;

    // Position 0 has no rotation, so all 128 dims show the norm. At other positions RoPE
    // leaves dims 64..127 alone.
    const Case = struct { m: i32, pos: i32, first_dim: usize };
    for ([_]Case{
        .{ .m = 1, .pos = 0, .first_dim = 0 },
        .{ .m = 32, .pos = 2100, .first_dim = 64 },
    }) |c| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const m: usize = @intCast(c.m);

        const joined = try arena.allocTensor(&.{ c.m, @intCast(J) }, .bfloat16);
        const norm_256 = try arena.allocTensor(&.{256}, .bfloat16);
        const norm_idx = try arena.allocTensor(&.{128}, .bfloat16);
        const qk = try arena.allocTensor(&.{ 1, c.m, 640 }, .bfloat16);
        const q_raw = try arena.allocTensor(&.{ c.m, 4, 128 }, .bfloat16);
        const pos = try arena.allocTensor(&.{1}, .int32);
        const angles = try arena.allocTensor(&.{ c.m, 64 }, .float32);

        var rng = std.Random.DefaultPrng.init(0x155);
        const r = rng.random();
        for (joined.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 1.2);
        for (norm_256.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
        for (norm_idx.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.8 + r.float(f32) * 0.4);
        pos.hostSlice(i32).?[0] = c.pos;
        for (0..m) |row| {
            const src = joined.hostSlice(u16).?[row * J + IDX_OFF ..][0..640];
            @memcpy(qk.hostSlice(u16).?[row * 640 ..][0..640], src);
            @memcpy(q_raw.hostSlice(u16).?[row * 512 ..][0..512], src[0..512]);
            for (0..64) |d| {
                const freq = std.math.pow(f64, theta, -@as(f64, @floatFromInt(d % 32)) / 32.0);
                const angle = @as(f64, @floatFromInt(@as(usize, @intCast(c.pos)) + row)) * freq;
                angles.hostSlice(f32).?[row * 64 + d] = @floatCast(if (d < 32) @cos(angle) else @sin(angle));
            }
        }

        const rot_shape = [_]i32{ 1, 4, c.m, 128 };
        const joined_prep = try arena.allocTensor(&rot_shape, .bfloat16);
        const index_prep = try arena.allocTensor(&rot_shape, .bfloat16);
        const unfused = try arena.allocTensor(&rot_shape, .bfloat16);
        const q_norm = try arena.allocTensor(&.{ c.m, 4, 128 }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeAttnPrepJoinedDirectKv(ctx.dev, &ctx.pipelines, &enc, .{
            .j_all = joined,
            .qw = norm_256,
            .kw = norm_256,
            .angles = angles,
            .iqw = norm_idx,
            .oq = try arena.allocTensor(&.{ 1, 16, c.m, 256 }, .bfloat16),
            .kv_k_cache = try arena.allocTensor(&.{ 1, 2, c.m, 256 }, .bfloat16),
            .kv_v_cache = try arena.allocTensor(&.{ 1, 2, c.m, 256 }, .bfloat16),
            .ok_raw = try arena.allocTensor(&.{ c.m, 128 }, .bfloat16),
            .oq_idx = joined_prep,
            .kv_write_off = 0,
            .eps = eps,
        });
        _ = try turbonax_qsa.encodePrepIdxQ(ctx.dev, &ctx.pipelines, &enc, .{
            .qk = qk,
            .q_norm = norm_idx,
            .pos = pos,
            .out = index_prep,
            .rope_dims = 64,
            .rope_theta = theta,
            .eps = eps,
            .use_offset = true,
            .offset = c.pos,
        });
        try qwen4.routes.forward_dataflow.encodeIndexQueryNormRope(ctx.dev, &ctx.pipelines, &enc, q_raw, norm_idx, q_norm, unfused, c.m, 4, 128, 64, theta, eps, c.pos);
        enc.end();
        _ = try cb.commitAndWait();

        var diff_joined: usize = 0;
        var diff_index: usize = 0;
        for (unfused.hostSlice(u16).?, joined_prep.hostSlice(u16).?, index_prep.hostSlice(u16).?, 0..) |got, a, b, i| {
            if (i % 128 < c.first_dim) continue;
            diff_joined += @intFromBool(got != a);
            diff_index += @intFromBool(got != b);
        }
        std.debug.print("[#155 m={d} pos={d}] values that differ: joined prep {d}, index prep {d}\n", .{ c.m, c.pos, diff_joined, diff_index });
        try std.testing.expectEqual(@as(usize, 0), diff_joined);
        try std.testing.expectEqual(@as(usize, 0), diff_index);
    }
}

test "qwen4-1m: tiled QSA score+select bit-exact vs untiled on NAX INT8 and BF16 fallback paths" {
    const testing = std.testing;
    const fd = qwen4.routes.forward_dataflow;
    var ctx = try qs.Context.init(testing.allocator);
    defer ctx.deinit();

    // Exercise both exact multiple-of-64 (192 = 64+64+64) and partial tail tile (150 = 64+64+22)
    // with kv_pos cutting cleanly across causal block boundaries (nb_after = 1024 -> 4096 tokens).
    const test_ms = [_]u32{ 192, 150 };
    const nb_after: u32 = 1024;
    const block_topk: u32 = 512;
    const qsa_nh: u32 = 4;
    const qsa_hd: u32 = 128;
    const qsa_blk_sz: u32 = 4;
    const kv_pos: u32 = 3800; // cuts causally inside nb_after=1024 across all 3 tiles

    for (test_ms) |m_u32| {
        const m_i: i32 = @intCast(m_u32);
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const q_rot = try arena.allocTensor(&.{ 1, @intCast(qsa_nh), m_i, @intCast(qsa_hd) }, .bfloat16);
        const q_staging = try arena.allocTensor(&.{ m_i, @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16);
        const k_pool_3d = try arena.allocTensor(&.{ 1, @intCast(nb_after), @intCast(qsa_hd) }, .bfloat16);
        var k_pool_2d = try qs.Tensor.initContiguous(k_pool_3d.mtlBuf(), k_pool_3d.byteOffset(), k_pool_3d.hostPtr(), &.{ @intCast(nb_after), @intCast(qsa_hd) }, .bfloat16);
        k_pool_2d.owner = k_pool_3d.owner;

        fillBf16(q_rot.hostSlice(u16).?, 0x1048576_1 ^ m_u32, 0.5);
        fillBf16(k_pool_3d.hostSlice(u16).?, 0x1048576_2 ^ m_u32, 0.5);

        // 1. BF16 fallback path: untiled ([m, nb] F32) vs forced 64-row tiled ([64, nb] F32)
        //    exercises per-head copyStrided staging into qsa_q_norm, advanceBytes on qsa_ids,
        //    and per-tile q_offset = kv_pos + fb_r0.
        const fb_scores_full = try arena.allocTensor(&.{ m_i, @intCast(nb_after) }, .float32);
        const fb_scores_tile = try arena.allocTensor(&.{ 64, @intCast(nb_after) }, .float32);
        const fb_ids_full = try arena.allocTensor(&.{ m_i, @intCast(block_topk) }, .int32);
        const fb_ids_tiled = try arena.allocTensor(&.{ m_i, @intCast(block_topk) }, .int32);
        @memset(fb_ids_full.hostSlice(i32).?, -777);
        @memset(fb_ids_tiled.hostSlice(i32).?, -888);

        try testing.expectEqual(m_u32, fd.computeQsaScoreRuntimeTileRows(m_u32, nb_after, fb_scores_full.elemCount()));
        try testing.expectEqual(@as(u32, 64), fd.computeQsaScoreRuntimeTileRows(m_u32, nb_after, fb_scores_tile.elemCount()));

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try fd.encodeQsaScoreSelectTiledBf16Fallback(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                &enc,
                q_rot,
                q_staging,
                k_pool_2d,
                fb_scores_full,
                fb_ids_full,
                fb_ids_full,
                qsa_nh,
                qsa_hd,
                qsa_blk_sz,
                m_u32,
                nb_after,
                block_topk,
                kv_pos,
            );
            try fd.encodeQsaScoreSelectTiledBf16Fallback(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                &enc,
                q_rot,
                q_staging,
                k_pool_2d,
                fb_scores_tile,
                fb_ids_tiled,
                fb_ids_tiled,
                qsa_nh,
                qsa_hd,
                qsa_blk_sz,
                m_u32,
                nb_after,
                block_topk,
                kv_pos,
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        try testing.expectEqualSlices(i32, fb_ids_full.hostSlice(i32).?, fb_ids_tiled.hostSlice(i32).?);
        // Verify causal bound and non-trivial selection on every row across all tiles.
        const fb_out = fb_ids_tiled.hostSlice(i32).?;
        for (0..m_u32) |r| {
            const max_valid_blk: i32 = @intCast((kv_pos + @as(u32, @intCast(r)) + 1) / qsa_blk_sz);
            var valid_cnt: usize = 0;
            for (0..block_topk) |k| {
                const bid = fb_out[r * block_topk + k];
                if (bid != 0x7fffffff) {
                    try testing.expect(bid >= 0 and bid < max_valid_blk);
                    valid_cnt += 1;
                }
            }
            try testing.expectEqual(@as(usize, block_topk), valid_cnt);
        }

        // 2. NAX INT8 path: untiled ([m, nb] FP16) vs forced 64-row tiled ([64, nb] FP16)
        //    exercises q_row_off = r0, advanceBytes on qsa_ids, causal_off = kv_pos + r0,
        //    and encodeSelectPacked q_offset = kv_pos + r0.
        if (ctx.dev.info.supportsNax()) {
            const q_q = try arena.allocTensor(&.{ 1, @intCast(qsa_nh), m_i, @intCast(qsa_hd) }, .int8);
            const q_s = try arena.allocTensor(&.{@intCast(qsa_nh * m_u32)}, .float32);
            const pool_q = try arena.allocTensor(&.{ 1, @intCast(nb_after), @intCast(qsa_hd) }, .int8);
            const pool_s = try arena.allocTensor(&.{@intCast(nb_after)}, .float32);
            const nax_scores_full = try arena.allocTensor(&.{ m_i, @intCast(nb_after) }, .float16);
            const nax_scores_tile = try arena.allocTensor(&.{ 64, @intCast(nb_after) }, .float16);
            const nax_ids_full = try arena.allocTensor(&.{ m_i, @intCast(block_topk) }, .int32);
            const nax_ids_tiled = try arena.allocTensor(&.{ m_i, @intCast(block_topk) }, .int32);
            var nax_ids_full_3d = try qs.Tensor.initContiguous(nax_ids_full.mtlBuf(), nax_ids_full.byteOffset(), nax_ids_full.hostPtr(), &.{ 1, m_i, @intCast(block_topk) }, .int32);
            nax_ids_full_3d.owner = nax_ids_full.owner;
            var nax_ids_tiled_3d = try qs.Tensor.initContiguous(nax_ids_tiled.mtlBuf(), nax_ids_tiled.byteOffset(), nax_ids_tiled.hostPtr(), &.{ 1, m_i, @intCast(block_topk) }, .int32);
            nax_ids_tiled_3d.owner = nax_ids_tiled.owner;
            @memset(nax_ids_full.hostSlice(i32).?, -777);
            @memset(nax_ids_tiled.hostSlice(i32).?, -888);

            try testing.expectEqual(m_u32, fd.computeQsaScoreRuntimeTileRows(m_u32, nb_after, nax_scores_full.elemCount()));
            try testing.expectEqual(@as(u32, 64), fd.computeQsaScoreRuntimeTileRows(m_u32, nb_after, nax_scores_tile.elemCount()));

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try turbonax_qsa.int8.encodeInt8RowQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .src = q_rot,
                .q_out = q_q,
                .s_out = q_s,
            });
            _ = try turbonax_qsa.int8.encodeInt8RowQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .src = k_pool_3d,
                .q_out = pool_q,
                .s_out = pool_s,
            });
            enc.memoryBarrierBuffers();
            try fd.encodeQsaScoreSelectTiledNax(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                &enc,
                q_q,
                q_s,
                pool_q,
                pool_s,
                nax_scores_full,
                nax_ids_full,
                nax_ids_full_3d,
                m_u32,
                nb_after,
                block_topk,
                kv_pos,
            );
            try fd.encodeQsaScoreSelectTiledNax(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                &enc,
                q_q,
                q_s,
                pool_q,
                pool_s,
                nax_scores_tile,
                nax_ids_tiled,
                nax_ids_tiled_3d,
                m_u32,
                nb_after,
                block_topk,
                kv_pos,
            );
            enc.end();
            _ = try cb.commitAndWait();

            try testing.expectEqualSlices(i32, nax_ids_full.hostSlice(i32).?, nax_ids_tiled.hostSlice(i32).?);
            const nax_out = nax_ids_tiled.hostSlice(i32).?;
            for (0..m_u32) |r| {
                const max_valid_blk: i32 = @intCast((kv_pos + @as(u32, @intCast(r)) + 1) / qsa_blk_sz);
                var valid_cnt: usize = 0;
                for (0..block_topk) |k| {
                    const bid = nax_out[r * block_topk + k];
                    if (bid != 0x7fffffff) {
                        try testing.expect(bid >= 0 and bid < max_valid_blk);
                        valid_cnt += 1;
                    }
                }
                try testing.expectEqual(@as(usize, block_topk), valid_cnt);
            }
        }
    }
    std.debug.print("[qsa-1m-tiled-loops] PASS (M=192 & M=150, 64-row forced tiling 0-ULP bit-exact vs untiled on NAX INT8 and BF16 fallback)\n", .{});
}

test "qwen4-1m: tiled QSA NAX score+select bit-exact across tile heights 64, 128, 192 at nb > 131072" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    const testing = std.testing;
    const fd = qwen4.routes.forward_dataflow;
    const qsa_nh: u32 = 4;
    const qsa_hd: u32 = 128;
    const qsa_blk_sz: u32 = 4;
    const block_topk: u32 = 512;
    const nb_after: u32 = 131_080;
    const m_u32: u32 = 256;
    const m_i: i32 = @intCast(m_u32);
    const kv_pos: u32 = nb_after * qsa_blk_sz - m_u32;

    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    const q_q = try arena.allocTensor(&.{ 1, @intCast(qsa_nh), m_i, @intCast(qsa_hd) }, .int8);
    const q_s = try arena.allocTensor(&.{@intCast(qsa_nh * m_u32)}, .float32);
    const pool_q = try arena.allocTensor(&.{ 1, @intCast(nb_after), @intCast(qsa_hd) }, .int8);
    const pool_s = try arena.allocTensor(&.{@intCast(nb_after)}, .float32);
    const scores_buf = try arena.allocTensor(&.{ 192, @intCast(nb_after) }, .float16);
    const ids_ref = try arena.allocTensor(&.{ m_i, @intCast(block_topk) }, .int32);
    const ids_cur = try arena.allocTensor(&.{ m_i, @intCast(block_topk) }, .int32);
    var ids_ref_3d = try qs.Tensor.initContiguous(ids_ref.mtlBuf(), ids_ref.byteOffset(), ids_ref.hostPtr(), &.{ 1, m_i, @intCast(block_topk) }, .int32);
    ids_ref_3d.owner = ids_ref.owner;
    var ids_cur_3d = try qs.Tensor.initContiguous(ids_cur.mtlBuf(), ids_cur.byteOffset(), ids_cur.hostPtr(), &.{ 1, m_i, @intCast(block_topk) }, .int32);
    ids_cur_3d.owner = ids_cur.owner;

    var rng = std.Random.DefaultPrng.init(0x5120_1310_8064);
    const rgen = rng.random();
    for (q_q.hostSlice(i8).?) |*v| v.* = rgen.intRangeAtMost(i8, -127, 127);
    for (q_s.hostSlice(f32).?) |*v| v.* = 0.005 + 0.02 * rgen.float(f32);
    for (pool_q.hostSlice(i8).?, 0..) |*v, idx| {
        const s: u32 = @truncate((idx *% 2654435761) ^ (idx >> 7));
        v.* = @as(i8, @intCast(@as(i32, @intCast(s & 0xFF)) - 128));
    }
    for (pool_s.hostSlice(f32).?, 0..) |*v, idx| {
        v.* = 0.004 + 0.015 * @as(f32, @floatFromInt(idx & 63)) / 63.0;
    }

    const tile_heights = [_]u32{ 64, 128, 192 };
    for (tile_heights, 0..) |th, ti| {
        const scores_view = try qs.Tensor.initContiguous(
            scores_buf.mtlBuf(),
            scores_buf.byteOffset(),
            scores_buf.hostPtr(),
            &.{ @intCast(th), @intCast(nb_after) },
            .float16,
        );
        var sv = scores_view;
        sv.owner = scores_buf.owner;
        try testing.expectEqual(th, fd.computeQsaScoreRuntimeTileRows(m_u32, nb_after, sv.elemCount()));

        const dst = if (ti == 0) ids_ref else ids_cur;
        const dst_3d = if (ti == 0) ids_ref_3d else ids_cur_3d;
        @memset(dst.hostSlice(i32).?, -999);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try fd.encodeQsaScoreSelectTiledNax(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            q_q,
            q_s,
            pool_q,
            pool_s,
            sv,
            dst,
            dst_3d,
            m_u32,
            nb_after,
            block_topk,
            kv_pos,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const out_ids = dst.hostSlice(i32).?;
        for (0..m_u32) |r| {
            const max_valid_blk: i32 = @intCast((kv_pos + @as(u32, @intCast(r)) + 1) / qsa_blk_sz);
            var valid_cnt: usize = 0;
            for (0..block_topk) |k| {
                const bid = out_ids[r * block_topk + k];
                if (bid != 0x7fffffff) {
                    try testing.expect(bid >= 0 and bid < max_valid_blk);
                    valid_cnt += 1;
                }
            }
            try testing.expectEqual(@as(usize, block_topk), valid_cnt);
        }
        if (ti > 0) {
            try testing.expectEqualSlices(i32, ids_ref.hostSlice(i32).?, out_ids);
        }
    }
    std.debug.print("[qsa-1m-tile-heights] PASS (nb=131080 > 131072, M=256: tile heights 64 == 128 == 192 0-ULP bit-exact)\n", .{});
}

test "qwen4 #19 GPU red-first suppress mask: Q2 greedy, Q2 Top-K, full-vocab Argmax/TopK, padding tail TGs, and host mask union" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    const q2m = @import("turbonax_nax_int8").q2_lm_head;
    const suppress = qwen4.suppress;

    // Small invented vocabulary: V = 2048, K = 2048.
    //   defined_vocab = 1900 -> padding rows [1900..2047] (148 rows -> tail TGs 100% masked for BOTH BN=64 & BN=128!).
    //   reserved special = 513, media placeholder = 1024, host constrained-out = 777, jointly allowed = 88 & 17.
    const vocab: u32 = 2048;
    const k_dim: u32 = 2048;
    const defined_vocab: usize = 1900;
    const tok_reserved: u32 = 513;
    const tok_media: u32 = 1024;
    const tok_pad: u32 = 2040;
    const tok_host_forbid: u32 = 777;
    const tok_valid_1: u32 = 88;
    const tok_valid_2: u32 = 17;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const wq = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(k_dim / 256), @intCast(vocab) }, .float32);
    const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
    const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 64) }, .float16);
    const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 64) }, .float16);
    const mask_gpu = try arena.allocTensor(&.{@intCast(vocab)}, .uint8);
    const n_tgs_gemv = q2m.numTgsForGemv(vocab);
    const n_tgs_nax = q2m.numTgsForNaxSmallM(vocab);
    const ov_mask_gemv = try arena.allocTensor(&.{@intCast(n_tgs_gemv * 4)}, .uint8);
    const ov_mask_nax = try arena.allocTensor(&.{@intCast(n_tgs_nax * 4)}, .uint8);

    const x_all = try arena.allocTensor(&.{ 4, @intCast(k_dim) }, .bfloat16);
    const x_rot_f32 = try arena.allocTensor(&.{ 4, @intCast(k_dim) }, .float32);
    const x_rot_f16 = try arena.allocTensor(&.{ 4, @intCast(k_dim) }, .float16);
    const out_v = try arena.allocTensor(&.{ 4, @intCast(n_tgs_nax), 4 }, .float32);
    const out_i = try arena.allocTensor(&.{ 4, @intCast(n_tgs_nax), 4 }, .int32);
    const out_max = try arena.allocTensor(&.{ 4, @intCast(n_tgs_nax) }, .float32);
    const out_sum = try arena.allocTensor(&.{ 4, @intCast(n_tgs_nax) }, .float32);
    const top_lps = try arena.allocTensor(&.{ 4, 8 }, .float32);
    const dst_ids = try arena.allocTensor(&.{ 4, 8 }, .int32);
    const am_part_val = try arena.allocTensor(&.{ 4, 64 }, .float32);
    const am_part_idx = try arena.allocTensor(&.{ 4, 64 }, .int32);
    const part_val = try arena.allocTensor(&.{ 4, 64 * 8 }, .float32);
    const part_idx = try arena.allocTensor(&.{ 4, 64 * 8 }, .int32);
    const nf_flag = try arena.allocTensor(&.{1}, .uint32);

    // Deterministic weights + rotated activations.
    var prng = std.Random.DefaultPrng.init(0x19_f17e_0019);
    const rnd = prng.random();
    for (wq.hostSlice(i8).?) |*v| v.* = @intCast(rnd.intRangeAtMost(i32, -8, 8));
    for (ws.hostSlice(f32).?) |*v| v.* = 0.01;
    for (x_all.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((rnd.float(f32) - 0.5) * 0.5);

    {
        var cb0 = try ctx.beginCommandBuffer(false);
        var enc0 = try cb0.beginCompute();
        _ = try @import("turbonax_quant").encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc0, .{
            .x = x_all,
            .x_rot = x_rot_f32,
        });
        enc0.end();
        _ = try cb0.commitAndWait();

        // Plant strict descending scores along rotated direction of row 0..3:
        //   row 0,2: reserved (513) > padding (2040) > host_forbid (777) > valid_1 (88) > valid_2 (17)
        //   row 1,3: padding (2040) > media (1024) > host_forbid (777) > valid_2 (17) > valid_1 (88)
        const xr = x_rot_f32.hostSlice(f32).?;
        const wqs = wq.hostSlice(i8).?;
        // Make all 4 rows share row 0's sign pattern so every row ranks cleanly.
        for (1..4) |r| {
            @memcpy(x_all.hostSlice(u16).?[r * k_dim .. (r + 1) * k_dim], x_all.hostSlice(u16).?[0..k_dim]);
        }
        const plantRow = struct {
            fn set(w: []i8, dir: []const f32, tok: u32, mag: i8, kd: usize) void {
                for (0..kd) |k| {
                    w[@as(usize, tok) * kd + k] = if (dir[k] >= 0.0) mag else -mag;
                }
            }
        }.set;
        const dir0 = xr[0..k_dim];
        plantRow(wqs, dir0, tok_reserved, 120, k_dim);
        plantRow(wqs, dir0, tok_pad, 108, k_dim);
        plantRow(wqs, dir0, tok_media, 96, k_dim);
        plantRow(wqs, dir0, tok_host_forbid, 84, k_dim);
        plantRow(wqs, dir0, tok_valid_1, 64, k_dim);
        plantRow(wqs, dir0, tok_valid_2, 48, k_dim);
    }

    // Quantize HINT8 -> Q2-G64 once on GPU.
    {
        const pso_q = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2m.hint8_to_q2_bundle);
        var cbq = try ctx.beginCommandBuffer(false);
        var encq = try cbq.beginCompute();
        try q2m.encodeHint8ToQ2WithPso(&encq, pso_q, .{ .n_rows = vocab, .k_dim = k_dim }, wq, ws, wq_q2, ws_q2, wb_q2);
        encq.end();
        _ = try cbq.commitAndWait();
    }

    // Build model mask (reserved + media + padding rows 1900..2047) AND host constrained-output mask (forbids 777).
    var model_mask_bool: [vocab]bool = undefined;
    const reserved = [_]u32{ tok_reserved, tok_media };
    suppress.fillSuppressMask(&model_mask_bool, &reserved, defined_vocab);
    var host_mask_u8: [vocab]u8 = @splat(0);
    host_mask_u8[tok_host_forbid] = 1;

    const h8_lm = @FieldType(qwen4.model_weights.LinearTensor, "hint8"){ .w_q = wq, .w_s = ws };

    // ── A. Q2 LM-Head Greedy (M=1 GEMV & M=4 NAX) + Q2 LM-Head Top-K (DFlash2 selector) ──
    const q2_unmasked: qwen4.model_weights.LmHeadQ2 = .{
        .wq_q2 = wq_q2,
        .ws_q2 = ws_q2,
        .wb_q2 = wb_q2,
        .suppress_mask = mask_gpu,
        .has_suppress_mask = false,
        .out_v_mask_gemv = ov_mask_gemv,
        .out_v_mask_nax = ov_mask_nax,
        .vocab = vocab,
        .k_dim = k_dim,
    };

    // Helper to populate combined GPU mask + Q2 out_v masks.
    const stageMask = struct {
        fn run(m_gpu: qs.Tensor, ovg: qs.Tensor, ovn: qs.Tensor, mm: ?[]const bool, hm: ?[]const u8) void {
            const ms = m_gpu.hostSlice(u8).?;
            suppress.combineMasksU8(ms, mm, hm);
            suppress.fillQ2OutVMask(ovg.hostSlice(u8).?, ms, vocab, 128);
            suppress.fillQ2OutVMask(ovn.hostSlice(u8).?, ms, vocab, 64);
        }
    }.run;

    for ([_]u32{ 1, 4 }) |m| {
        const mi: i32 = @intCast(m);
        var xv = try qs.Tensor.initContiguous(x_all.mtlBuf(), x_all.byteOffset(), x_all.hostPtr(), &.{ mi, @intCast(k_dim) }, .bfloat16);
        xv.owner = x_all.owner;
        var dst_greedy = try qs.Tensor.initContiguous(dst_ids.mtlBuf(), dst_ids.byteOffset(), dst_ids.hostPtr(), &.{mi}, .int32);
        dst_greedy.owner = dst_ids.owner;
        var dst_topk_i = try qs.Tensor.initContiguous(dst_ids.mtlBuf(), dst_ids.byteOffset(), dst_ids.hostPtr(), &.{ mi, 8 }, .int32);
        dst_topk_i.owner = dst_ids.owner;
        var dst_topk_lp = try qs.Tensor.initContiguous(top_lps.mtlBuf(), top_lps.byteOffset(), top_lps.hostPtr(), &.{ mi, 8 }, .float32);
        dst_topk_lp.owner = top_lps.owner;
        const q2_sc: qwen4.routes.forward_dataflow.Q2LmHeadScratch = .{
            .x_rot_f16 = x_rot_f16,
            .out_v = out_v,
            .out_i = out_i,
            .out_max = out_max,
            .out_sum = out_sum,
            .top_lps = top_lps,
            .part_val = am_part_val,
            .part_idx = am_part_idx,
        };

        // 1. Red-first unmasked: reserved token 513 wins greedy & appears first in top-K.
        @memset(mask_gpu.hostSlice(u8).?, 0);
        nf_flag.hostSlice(u32).?[0] = 0;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmax(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, xv, h8_lm, q2_unmasked, dst_greedy, nf_flag, q2_sc);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        for (0..m) |r| try std.testing.expectEqual(@as(i32, @intCast(tok_reserved)), dst_ids.hostSlice(i32).?[r]);

        // 2. Model mask ONLY: reserved (513), padding (2040), media (1024) blocked -> host_forbid (777) wins!
        //    Tail TGs are 100% masked padding rows -> nonfinite_flag MUST stay 0!
        stageMask(mask_gpu, ov_mask_gemv, ov_mask_nax, &model_mask_bool, null);
        var q2_masked = q2_unmasked;
        q2_masked.has_suppress_mask = true;
        nf_flag.hostSlice(u32).?[0] = 0;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmax(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, xv, h8_lm, q2_masked, dst_greedy, nf_flag, q2_sc);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        for (0..m) |r| try std.testing.expectEqual(@as(i32, @intCast(tok_host_forbid)), dst_ids.hostSlice(i32).?[r]);

        // 3. Combined (model || host): reserved, padding, media, AND host-forbid (777) ALL blocked -> valid_1 (88) wins!
        stageMask(mask_gpu, ov_mask_gemv, ov_mask_nax, &model_mask_bool, &host_mask_u8);
        nf_flag.hostSlice(u32).?[0] = 0;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmax(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, xv, h8_lm, q2_masked, dst_greedy, nf_flag, q2_sc);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        for (0..m) |r| try std.testing.expectEqual(@as(i32, @intCast(tok_valid_1)), dst_ids.hostSlice(i32).?[r]);

        // 4. Q2 LM-Head Top-K (DFlash2 selector path): top-8 candidates MUST contain valid_1 (88), valid_2 (17),
        //    and ZERO masked tokens (neither model-masked nor host-masked)!
        nf_flag.hostSlice(u32).?[0] = 0;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            try qwen4.routes.forward_dataflow.encodeQ2LmHeadTopK(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, xv, h8_lm, q2_masked, 8, dst_topk_i, dst_topk_lp, nf_flag, q2_sc);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        const ms_u8 = mask_gpu.hostSlice(u8).?;
        for (0..m) |r| {
            const row_ids = dst_ids.hostSlice(i32).?[r * 8 .. (r + 1) * 8];
            try std.testing.expectEqual(@as(i32, @intCast(tok_valid_1)), row_ids[0]);
            try std.testing.expectEqual(@as(i32, @intCast(tok_valid_2)), row_ids[1]);
            for (row_ids) |cid| {
                try std.testing.expect(cid >= 0 and cid < @as(i32, @intCast(vocab)));
                try std.testing.expectEqual(@as(u8, 0), ms_u8[@intCast(cid)]);
            }
        }

        // 5. NaN injection under active mask MUST still trip nonfinite_flag == 1!
        const xs = x_all.hostSlice(u16).?;
        const saved_x = xs[(m - 1) * k_dim + 3];
        xs[(m - 1) * k_dim + 3] = 0x7FC0;
        defer xs[(m - 1) * k_dim + 3] = saved_x;
        nf_flag.hostSlice(u32).?[0] = 0;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmax(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, xv, h8_lm, q2_masked, dst_greedy, nf_flag, q2_sc);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(u32, 1), nf_flag.hostSlice(u32).?[0]);
    }

    // ── B. Full-Vocabulary GPU Fallback: encodeArgmaxFiniteF32 & encodeTopKFiniteF32 ──
    const f32_logits = try arena.allocTensor(&.{ 2, @intCast(vocab) }, .float32);
    const f32_out_ids = try arena.allocTensor(&.{2}, .int32);
    const tk_out_val = try arena.allocTensor(&.{ 2, 8 }, .float32);
    const tk_out_idx = try arena.allocTensor(&.{ 2, 8 }, .int32);
    const lp = f32_logits.hostSlice(f32).?;
    @memset(lp, -10.0);
    for (0..2) |r| {
        const row = lp[r * vocab .. (r + 1) * vocab];
        row[tok_reserved] = 100.0;
        row[tok_pad] = 99.0;
        row[tok_media] = 98.0;
        row[tok_host_forbid] = 97.0;
        row[tok_valid_1] = 12.0;
        row[tok_valid_2] = 11.0;
    }

    // Red-first unmasked full-vocab GPU argmax & top-K select reserved token 513.
    nf_flag.hostSlice(u32).?[0] = 0;
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = f32_logits,
            .part_val = am_part_val,
            .part_idx = am_part_idx,
            .out_ids = f32_out_ids,
            .nonfinite_flag = nf_flag,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(i32, @intCast(tok_reserved)), f32_out_ids.hostSlice(i32).?[0]);

    // Combined (model || host) masked full-vocab GPU argmax & top-K select valid_1 (88) & valid_2 (17)
    // and ZERO masked tokens appear anywhere in top-8; raw `f32_logits` stays untouched!
    stageMask(mask_gpu, ov_mask_gemv, ov_mask_nax, &model_mask_bool, &host_mask_u8);
    nf_flag.hostSlice(u32).?[0] = 0;
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = f32_logits,
            .part_val = am_part_val,
            .part_idx = am_part_idx,
            .out_ids = f32_out_ids,
            .nonfinite_flag = nf_flag,
            .suppress_mask = mask_gpu,
        });
        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = f32_logits,
            .part_val = part_val,
            .part_idx = part_idx,
            .out_val = tk_out_val,
            .out_idx = tk_out_idx,
            .nonfinite_flag = nf_flag,
            .k_req = 8,
            .suppress_mask = mask_gpu,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
    const ms_u8 = mask_gpu.hostSlice(u8).?;
    for (0..2) |r| {
        try std.testing.expectEqual(@as(i32, @intCast(tok_valid_1)), f32_out_ids.hostSlice(i32).?[r]);
        const row_tk = tk_out_idx.hostSlice(i32).?[r * 8 .. (r + 1) * 8];
        try std.testing.expectEqual(@as(i32, @intCast(tok_valid_1)), row_tk[0]);
        try std.testing.expectEqual(@as(i32, @intCast(tok_valid_2)), row_tk[1]);
        for (row_tk) |cid| try std.testing.expectEqual(@as(u8, 0), ms_u8[@intCast(cid)]);
        // Raw logits buffer MUST NOT be mutated!
        try std.testing.expectEqual(@as(f32, 100.0), lp[r * vocab + tok_reserved]);
    }
    std.debug.print("[qwen4 #19 GPU suppress mask] PASS: Q2 greedy (M=1,4) + Q2 TopK + full-vocab Argmax/TopK + padding TGs + host union + NaN guard\n", .{});
}

test "qwen4 #19 GPU E2E wiring: vtable/qs_engine_v1/MetalExecutor.initWithSuppressMask suppress reserved & padding tokens on every served path" {
    try checkSuppressWiring("tokenizer.json", "/tmp/qwen4_test_suppress_wiring_e2e");
}

test "qwen4 #334 GPU E2E wiring: a pack with tiktoken.model and without tokenizer.json suppresses them too" {
    try checkSuppressWiring("tiktoken.model", "/tmp/qwen4_test_suppress_wiring_tiktoken");
}

/// `tokenizer` is the file that the pack in `dir` has. The other one is missing.
fn checkSuppressWiring(tokenizer: []const u8, dir: []const u8) !void {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    var prev_depth_buf: [64:0]u8 = @splat(0);
    const has_prev_depth = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEPTH")) |p| blk_d: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_depth_buf.len);
        @memcpy(prev_depth_buf[0..n], s[0..n]);
        prev_depth_buf[n] = 0;
        break :blk_d true;
    } else false;
    defer {
        if (has_prev_depth) {
            _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", &prev_depth_buf, 1);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        }
    }
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1);

    defer cwd.deleteTree(io, dir) catch {};

    const VOCAB: usize = 2048;
    const DEFINED_VOCAB: usize = 1900; // 148 padding rows [1900..2047] (100% masked tail TGs)
    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, VOCAB, true, 0x8000);
    defer alloc.free(cfg_json);
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);

    const prompt = [_]u32{ 13, 110, 207, 401 };
    const safe_root: u32 = 42;
    const tree_toks = [_]u32{ safe_root, 55, 66 };
    const tree_parents = [_]i16{ -1, 0, 1 };
    const verify_tree = try qwen4.spec_tree.SpecTree.fromNodes(&tree_toks, &tree_parents);

    // 1. Red-first unmasked baseline: record the exact raw winners produced by EVERY served path
    //    when no suppression mask is present.
    var raw_winners: [16]u32 = @splat(0);
    var n_raw: usize = 0;
    const addWinner = struct {
        fn add(arr: *[16]u32, cnt: *usize, tok: u32) void {
            if (tok >= VOCAB) return;
            for (arr[0..cnt.*]) |x| if (x == tok) return;
            if (cnt.* < arr.len) {
                arr[cnt.*] = tok;
                cnt.* += 1;
            }
        }
    }.add;

    var raw_pf: u32 = 0;
    {
        var exec_raw = try qwen4.metal_executor.MetalExecutor.init(
            alloc,
            dir,
            cfg,
            .hint8,
            256,
            64,
            1,
            2 * 1024 * 1024 * 1024,
            null,
            null,
        );
        defer exec_raw.deinit();
        try std.testing.expect(!exec_raw.weights.has_suppress_mask);

        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        exec_raw.resetSlotState(0);
        _ = try exec_raw.runForwardStep(0, &prompt, .prefill, true, null, &tel);
        raw_pf = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec_raw.logitsRowPtr(0, 0).?)))[0..VOCAB]);
        addWinner(&raw_winners, &n_raw, raw_pf);

        // Unmasked verifySpeculativeTree (Q2 ON + Q2 OFF) and verifySpeculativeTreeTopK.
        var am_q2: [3]u32 = @splat(0);
        _ = try exec_raw.verifySpeculativeTree(0, &verify_tree, &am_q2, null, &tel);
        addWinner(&raw_winners, &n_raw, am_q2[0]);

        var tk_v: [3 * 8]f32 = undefined;
        var tk_i: [3 * 8]i32 = undefined;
        _ = try exec_raw.verifySpeculativeTreeTopK(0, &verify_tree, 8, &tk_v, &tk_i, null, &tel);
        addWinner(&raw_winners, &n_raw, @intCast(tk_i[0]));

        // Unmasked runGreedySpeculativeRound (Q2 ON + Q2 OFF).
        var dr_q2: [2]u32 = @splat(0);
        var vr_q2: [3]u32 = @splat(0);
        _ = try exec_raw.runGreedySpeculativeRound(0, safe_root, 2, &dr_q2, &vr_q2, null, &tel);
        addWinner(&raw_winners, &n_raw, dr_q2[0]);
        addWinner(&raw_winners, &n_raw, vr_q2[0]);

        const saved_q2 = exec_raw.weights.lm_head_q2;
        exec_raw.weights.lm_head_q2 = null;
        var am_full: [3]u32 = @splat(0);
        _ = try exec_raw.verifySpeculativeTree(0, &verify_tree, &am_full, null, &tel);
        addWinner(&raw_winners, &n_raw, am_full[0]);
        var dr_full: [2]u32 = @splat(0);
        var vr_full: [3]u32 = @splat(0);
        _ = try exec_raw.runGreedySpeculativeRound(0, safe_root, 2, &dr_full, &vr_full, null, &tel);
        addWinner(&raw_winners, &n_raw, dr_full[0]);
        addWinner(&raw_winners, &n_raw, vr_full[0]);
        exec_raw.weights.lm_head_q2 = saved_q2;

        // Unmasked runDecodeStepTopK.
        var dtk_v: [8]f32 = undefined;
        var dtk_i: [8]i32 = undefined;
        _ = try exec_raw.runDecodeStepTopK(0, safe_root, 8, &dtk_v, &dtk_i, null, &tel);
        addWinner(&raw_winners, &n_raw, @intCast(dtk_i[0]));
    }
    try std.testing.expect(n_raw > 0);

    // 2. Write an invented tokenizer + chat_template.jinja into `dir` marking every recorded
    //    raw winner (< DEFINED_VOCAB) as an unused `"special": true` token and [DEFINED_VOCAB..VOCAB)
    //    as padding rows. Pick exempt EOS/template IDs disjoint from `raw_winners`.
    var eos_id: u32 = 10;
    while (std.mem.indexOfScalar(u32, raw_winners[0..n_raw], eos_id) != null) eos_id += 1;
    var tpl_id: u32 = eos_id + 1;
    while (std.mem.indexOfScalar(u32, raw_winners[0..n_raw], tpl_id) != null) tpl_id += 1;

    // tokenizer.json lists the added tokens itself. Beside a tiktoken.model they are in tokenizer_config.json.
    const tiktoken = std.mem.eql(u8, tokenizer, "tiktoken.model");
    const last = DEFINED_VOCAB - 1;
    var tok_buf: std.Io.Writer.Allocating = .init(alloc);
    defer tok_buf.deinit();
    var tc_buf: std.Io.Writer.Allocating = .init(alloc);
    defer tc_buf.deinit();
    try tc_buf.writer.writeAll("{\"eos_token\":\"<|stop|>\"");
    if (tiktoken) {
        // Two bytes for each token, so that no token is there twice.
        for (0..DEFINED_VOCAB) |rank| try tok_buf.writer.print("{b64} {d}\n", .{ &[_]u8{ @intCast(rank >> 8), @truncate(rank) }, rank });
        try tc_buf.writer.print(",\"pretokenize_regex\":\"x\",\"added_tokens_decoder\":{{\"{d}\":{{\"content\":\"<|stop|>\",\"special\":true}},\"{d}\":{{\"content\":\"<|turn|>\",\"special\":true}}", .{ eos_id, tpl_id });
    } else {
        try tok_buf.writer.print("{{\"model\":{{\"vocab\":{{\"base_0\":0,\"last_def\":{d}}}}},\"added_tokens\":[{{\"id\":{d},\"content\":\"<|stop|>\",\"special\":true}},{{\"id\":{d},\"content\":\"<|turn|>\",\"special\":true}}", .{ last, eos_id, tpl_id });
    }
    for (raw_winners[0..n_raw], 0..) |wid, wi| {
        if (wid >= DEFINED_VOCAB) continue;
        if (tiktoken) {
            try tc_buf.writer.print(",\"{d}\":{{\"content\":\"<|unused_{d}|>\",\"special\":true}}", .{ wid, wi });
        } else {
            try tok_buf.writer.print(",{{\"id\":{d},\"content\":\"<|unused_{d}|>\",\"special\":true}}", .{ wid, wi });
        }
    }
    try tc_buf.writer.writeAll(if (tiktoken) "}}" else "}");
    if (!tiktoken) try tok_buf.writer.writeAll("]}");

    const tok_path = try std.fs.path.join(alloc, &.{ dir, tokenizer });
    defer alloc.free(tok_path);
    const tpl_path = try std.fs.path.join(alloc, &.{ dir, "chat_template.jinja" });
    defer alloc.free(tpl_path);
    const tc_path = try std.fs.path.join(alloc, &.{ dir, "tokenizer_config.json" });
    defer alloc.free(tc_path);
    try cwd.writeFile(io, .{ .sub_path = tok_path, .data = tok_buf.written() });
    try cwd.writeFile(io, .{ .sub_path = tpl_path, .data = "<|turn|>hello<|stop|>" });
    try cwd.writeFile(io, .{ .sub_path = tc_path, .data = tc_buf.written() });

    // 3. Open through `loadVtableV3().open` -> proves `Engine.openFromDir` -> `vtable.modelSuppressMask`
    //    -> `MetalExecutor.initWithSuppressMask` wiring.
    const vt = qwen4.vtable.loadVtableV3();
    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 256,
        .max_concurrent = 1,
        .memory_budget = 2 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };
    var minfo: qwen4.vtable.QsModelInfo = .{};
    var mv: qwen4.vtable.Verdict = .{};
    const mh = vt.open.?(&open_req, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh);
    try std.testing.expect(mv.isOk());
    const v_mask = qwen4.vtable.modelSuppressMask(mh) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(VOCAB, v_mask.len);
    try std.testing.expect(!v_mask[eos_id]);
    try std.testing.expect(!v_mask[tpl_id]);
    for (raw_winners[0..n_raw]) |wid| try std.testing.expect(v_mask[wid]);
    for (DEFINED_VOCAB..VOCAB) |pi| try std.testing.expect(v_mask[pi]);

    // 4. Open through `MetalExecutor.initWithSuppressMask` directly and verify EVERY GPU output path!
    {
        var eng_dir = try qwen4.engine.Engine.openFromDir(alloc, .{
            .model_dir = dir,
            .options_json = "{\"route\":\"hint8\"}",
            .context_window = 256,
            .max_concurrent = 1,
        });
        defer eng_dir.close();
        const host_mask = eng_dir.suppress_mask orelse return error.TestUnexpectedResult;

        var exec = try qwen4.metal_executor.MetalExecutor.initWithSuppressMask(
            alloc,
            dir,
            eng_dir.cfg,
            .hint8,
            256,
            64,
            1,
            2 * 1024 * 1024 * 1024,
            null,
            host_mask,
            null,
            null,
        );
        defer exec.deinit();

        // Exact GPU mask + Q2 mask wiring assertions.
        try std.testing.expect(exec.weights.has_suppress_mask);
        try std.testing.expect(exec.weights.suppressMaskGpuOpt() != null);
        try std.testing.expect(exec.weights.lm_head_q2 != null);
        try std.testing.expect(exec.weights.lm_head_q2.?.has_suppress_mask);
        const gpu_mask_s = exec.weights.suppress_mask_gpu.?.hostSlice(u8).?;
        for (0..VOCAB) |i| {
            try std.testing.expectEqual(@as(u8, if (host_mask[i]) 1 else 0), gpu_mask_s[i]);
        }

        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        exec.resetSlotState(0);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, null, &tel);
        // Raw logits MUST still have the suppressed raw_pf at the top (red-first proof!).
        const raw_top_after = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
        try std.testing.expectEqual(raw_pf, raw_top_after);
        try std.testing.expect(host_mask[raw_top_after]);

        // 4a. Q2 greedy verifySpeculativeTree -> zero suppressed tokens.
        var am_q2: [3]u32 = @splat(0);
        _ = try exec.verifySpeculativeTree(0, &verify_tree, &am_q2, null, &tel);
        for (am_q2) |tid| try std.testing.expect(!host_mask[tid]);

        // 4b. verifySpeculativeTreeTopK (`metal_executor.zig:2896`) -> zero suppressed tokens across all 3*8 slots.
        var tk_v: [3 * 8]f32 = undefined;
        var tk_i: [3 * 8]i32 = undefined;
        _ = try exec.verifySpeculativeTreeTopK(0, &verify_tree, 8, &tk_v, &tk_i, null, &tel);
        for (tk_i) |tid| {
            try std.testing.expect(tid >= 0 and tid < @as(i32, @intCast(VOCAB)));
            try std.testing.expect(!host_mask[@intCast(tid)]);
        }

        // 4c. Q2 runGreedySpeculativeRound (MTP draft + verify) -> zero suppressed draft or verify tokens.
        var dr_q2: [2]u32 = @splat(0);
        var vr_q2: [3]u32 = @splat(0);
        _ = try exec.runGreedySpeculativeRound(0, safe_root, 2, &dr_q2, &vr_q2, null, &tel);
        for (dr_q2) |tid| try std.testing.expect(!host_mask[tid]);
        for (vr_q2) |tid| try std.testing.expect(!host_mask[tid]);

        // 4d. Non-Q2 full-vocab fallback for verifySpeculativeTree (`metal_executor.zig:2906`) AND
        //     runGreedySpeculativeRound (`drafter_mtp.zig:1185` + `metal_executor.zig:2501`).
        const saved_q2 = exec.weights.lm_head_q2;
        exec.weights.lm_head_q2 = null;
        var am_full: [3]u32 = @splat(0);
        _ = try exec.verifySpeculativeTree(0, &verify_tree, &am_full, null, &tel);
        for (am_full) |tid| try std.testing.expect(!host_mask[tid]);

        var dr_full: [2]u32 = @splat(0);
        var vr_full: [3]u32 = @splat(0);
        _ = try exec.runGreedySpeculativeRound(0, safe_root, 2, &dr_full, &vr_full, null, &tel);
        for (dr_full) |tid| try std.testing.expect(!host_mask[tid]);
        for (vr_full) |tid| try std.testing.expect(!host_mask[tid]);
        exec.weights.lm_head_q2 = saved_q2;

        // 4e. runDecodeStepTopK (`forward_dataflow.zig:7129`) -> zero suppressed top-K tokens.
        var dtk_v: [8]f32 = undefined;
        var dtk_i: [8]i32 = undefined;
        _ = try exec.runDecodeStepTopK(0, safe_root, 8, &dtk_v, &dtk_i, null, &tel);
        for (dtk_i) |tid| {
            try std.testing.expect(tid >= 0 and tid < @as(i32, @intCast(VOCAB)));
            try std.testing.expect(!host_mask[@intCast(tid)]);
        }
    }

    // 5. Full `qs_engine_plugin_init_v2` E2E serving wiring (`engine_entry.zig` + `vtable.zig`):
    //    plain greedy, plain GPU Top-K sampled, AND speculative greedy MUST NEVER emit suppressed tokens!
    {
        const eng_vt = qwen4.engine_entry.loadEngineV2();
        var e_info: qwen4.engine_entry.Info = .{};
        var e_v: qwen4.engine_entry.Verdict = .{};
        const eh = eng_vt.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
        defer eng_vt.close.?(eh);
        try std.testing.expect(e_v.isOk());
        // So the engine refuses a request with logit_bias, and none can bring back a blocked token (#334).
        try std.testing.expect(!e_info.caps.logit_bias);

        const SyncCol = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            done: bool = false,
            reason: qwen4.engine_entry.Reason = .failed,
            toks: [16]u32 = @splat(0),
            len: usize = 0,
            fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
                const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
                const t_io = std.Io.Threaded.global_single_threaded.io();
                st.mu.lockUncancelable(t_io);
                defer st.mu.unlock(t_io);
                switch (ev.kind) {
                    .tokens => {
                        for (ev.tokensSlice()) |tk| {
                            if (st.len < st.toks.len) {
                                st.toks[st.len] = tk;
                                st.len += 1;
                            }
                        }
                    },
                    .finished => {
                        st.done = true;
                        st.reason = ev.reason;
                        st.cond.broadcast(t_io);
                    },
                    else => {},
                }
                return .go;
            }
        };

        // 5a. Plain greedy (`sampleNextToken` wiring).
        var c_greedy: SyncCol = .{};
        const r_greedy: qwen4.engine_entry.Request = .{
            .prompt = qwen4.vtable.Span(u32).of(&prompt),
            .max_tokens = 4,
            .no_drafts = true,
            .sampling = .{ .temperature = 0.0, .seed = 7, .seeded = true },
        };
        try std.testing.expect(eng_vt.submit.?(eh, 1, &r_greedy, .{ .ctx = @ptrCast(&c_greedy), .event = SyncCol.onEvent }).isOk());
        c_greedy.mu.lockUncancelable(io);
        while (!c_greedy.done) c_greedy.cond.waitUncancelable(io, &c_greedy.mu);
        c_greedy.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_greedy.reason);
        try std.testing.expectEqual(@as(usize, 4), c_greedy.len);
        try std.testing.expect(c_greedy.toks[0] != raw_pf);
        for (c_greedy.toks[0..c_greedy.len]) |tk| try std.testing.expect(!v_mask[tk]);

        // 5b. Plain GPU Top-K sampled (`decodeStepTopK` + `sampleNextTokenTopKWithMasks` wiring).
        var c_topk: SyncCol = .{};
        const r_topk: qwen4.engine_entry.Request = .{
            .prompt = qwen4.vtable.Span(u32).of(&prompt),
            .max_tokens = 4,
            .no_drafts = true,
            .sampling = .{ .temperature = 1.0, .top_k = 8, .seed = 42, .seeded = true },
        };
        try std.testing.expect(eng_vt.submit.?(eh, 2, &r_topk, .{ .ctx = @ptrCast(&c_topk), .event = SyncCol.onEvent }).isOk());
        c_topk.mu.lockUncancelable(io);
        while (!c_topk.done) c_topk.cond.waitUncancelable(io, &c_topk.mu);
        c_topk.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_topk.reason);
        try std.testing.expectEqual(@as(usize, 4), c_topk.len);
        for (c_topk.toks[0..c_topk.len]) |tk| try std.testing.expect(!v_mask[tk]);

        // 5c. Speculative greedy (`runGreedySpeculativeRound` Q2 MTP draft+verify): exact match vs plain greedy & 0 suppressed!
        var c_spec: SyncCol = .{};
        const r_spec: qwen4.engine_entry.Request = .{
            .prompt = qwen4.vtable.Span(u32).of(&prompt),
            .max_tokens = 4,
            .no_drafts = false,
            .sampling = .{ .temperature = 0.0, .seed = 7, .seeded = true },
        };
        try std.testing.expect(eng_vt.submit.?(eh, 3, &r_spec, .{ .ctx = @ptrCast(&c_spec), .event = SyncCol.onEvent }).isOk());
        c_spec.mu.lockUncancelable(io);
        while (!c_spec.done) c_spec.cond.waitUncancelable(io, &c_spec.mu);
        c_spec.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_spec.reason);
        try std.testing.expectEqualSlices(u32, c_greedy.toks[0..4], c_spec.toks[0..4]);
    }

    std.debug.print("[qwen4 #19 E2E wiring, {s}] PASS: vtable v3 + engine v2 + MetalExecutor.initWithSuppressMask (Q2/full/TopK/MTP) all suppress {d} planted raw winners + 148 padding rows\n", .{ tokenizer, n_raw });
}

test "qwen4 #33 GPU E2E: context_window boundary, subnormal temperature, and submit refusals" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    var prev_depth_buf: [64:0]u8 = @splat(0);
    const has_prev_depth = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEPTH")) |p| blk_d: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_depth_buf.len);
        @memcpy(prev_depth_buf[0..n], s[0..n]);
        prev_depth_buf[n] = 0;
        break :blk_d true;
    } else false;
    defer {
        if (has_prev_depth) {
            _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", &prev_depth_buf, 1);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        }
    }
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1);

    const dir = "/tmp/qwen4_test_issue33_ctx_boundary";
    defer cwd.deleteTree(io, dir) catch {};

    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, 512, true, 0x3300);
    defer alloc.free(cfg_json);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 16,
        .max_concurrent = 1,
        .memory_budget = 512 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\",\"prompt_reuse\":false}"),
        .host = &host,
    };

    const eng = qwen4.engine_entry.loadEngineV2();
    var e_info: qwen4.engine_entry.Info = .{};
    var e_v: qwen4.engine_entry.Verdict = .{};
    const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(eh);
    try std.testing.expect(e_v.isOk());
    try std.testing.expectEqual(@as(u32, 16), e_info.context_window);
    try std.testing.expect(e_info.caps.drafts);

    const SyncCol = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: qwen4.engine_entry.Reason = .failed,
        toks: [16]u32 = @splat(0),
        len: usize = 0,
        fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
            const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const t_io = std.Io.Threaded.global_single_threaded.io();
            st.mu.lockUncancelable(t_io);
            defer st.mu.unlock(t_io);
            switch (ev.kind) {
                .tokens => {
                    for (ev.tokensSlice()) |tk| {
                        if (st.len < st.toks.len) {
                            st.toks[st.len] = tk;
                            st.len += 1;
                        }
                    }
                },
                .finished => {
                    st.done = true;
                    st.reason = ev.reason;
                    st.cond.broadcast(t_io);
                },
                else => {},
            }
            return .go;
        }
    };

    const p16: [16]u32 = @splat(7);
    const p15: [15]u32 = @splat(7);
    const p12 = [_]u32{ 3, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 91 };

    // 1. Over-context & invalid submit refusals.
    var c_unused: SyncCol = .{};
    const unused_sink: qwen4.engine_entry.Sink = .{ .ctx = @ptrCast(&c_unused), .event = SyncCol.onEvent };
    try std.testing.expectEqual(
        qwen4.engine_entry.Verdict.Code.too_large,
        eng.submit.?(eh, 1, &.{ .prompt = qwen4.vtable.Span(u32).of(&p16), .max_tokens = 1 }, unused_sink).code,
    );
    try std.testing.expectEqual(
        qwen4.engine_entry.Verdict.Code.too_large,
        eng.submit.?(eh, 2, &.{ .prompt = qwen4.vtable.Span(u32).of(&p12), .max_tokens = 5 }, unused_sink).code,
    );
    try std.testing.expectEqual(
        qwen4.engine_entry.Verdict.Code.unsupported,
        eng.submit.?(eh, 3, &.{ .prompt = qwen4.vtable.Span(u32).of(&p12), .max_tokens = 2, .sampling = .{ .repeat_penalty = 1.1 } }, unused_sink).code,
    );
    try std.testing.expectEqual(
        qwen4.engine_entry.Verdict.Code.unsupported,
        eng.submit.?(eh, 4, &.{ .prompt = qwen4.vtable.Span(u32).of(&p12), .max_tokens = 2, .options_json = qwen4.vtable.Str.of("{\"x\":1}") }, unused_sink).code,
    );

    // 2. Exact context_window boundary (prompt=12 + max_tokens=4 == 16): plain greedy, speculative greedy, and subnormal-T Top-K.
    var c_plain: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh, 10, &.{
        .prompt = qwen4.vtable.Span(u32).of(&p12),
        .max_tokens = 4,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_plain), .event = SyncCol.onEvent }).isOk());
    c_plain.mu.lockUncancelable(io);
    while (!c_plain.done) c_plain.cond.waitUncancelable(io, &c_plain.mu);
    c_plain.mu.unlock(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_plain.reason);
    try std.testing.expectEqual(@as(usize, 4), c_plain.len);

    var c_spec: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh, 11, &.{
        .prompt = qwen4.vtable.Span(u32).of(&p12),
        .max_tokens = 4,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_spec), .event = SyncCol.onEvent }).isOk());
    c_spec.mu.lockUncancelable(io);
    while (!c_spec.done) c_spec.cond.waitUncancelable(io, &c_spec.mu);
    c_spec.mu.unlock(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_spec.reason);
    try std.testing.expectEqual(@as(usize, 4), c_spec.len);
    try std.testing.expectEqualSlices(u32, c_plain.toks[0..4], c_spec.toks[0..4]);

    var c_sub: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh, 12, &.{
        .prompt = qwen4.vtable.Span(u32).of(&p12),
        .max_tokens = 4,
        .no_drafts = true,
        .sampling = .{ .temperature = 1e-40, .top_k = 4, .top_p = 0.9, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_sub), .event = SyncCol.onEvent }).isOk());
    c_sub.mu.lockUncancelable(io);
    while (!c_sub.done) c_sub.cond.waitUncancelable(io, &c_sub.mu);
    c_sub.mu.unlock(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_sub.reason);
    try std.testing.expectEqual(@as(usize, 4), c_sub.len);
    try std.testing.expectEqualSlices(u32, c_plain.toks[0..4], c_sub.toks[0..4]);

    // 3. Exact prompt == context_window - 1 (15 + 1 == 16): clean .length on both plain and speculative.
    for ([_]bool{ true, false }, 0..) |nd, i| {
        var c_edge: SyncCol = .{};
        try std.testing.expect(eng.submit.?(eh, @intCast(20 + i), &.{
            .prompt = qwen4.vtable.Span(u32).of(&p15),
            .max_tokens = 1,
            .no_drafts = nd,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&c_edge), .event = SyncCol.onEvent }).isOk());
        c_edge.mu.lockUncancelable(io);
        while (!c_edge.done) c_edge.cond.waitUncancelable(io, &c_edge.mu);
        c_edge.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_edge.reason);
        try std.testing.expectEqual(@as(usize, 1), c_edge.len);
    }

    std.debug.print("[qwen4 #33 GPU E2E] PASS: context_window=16 boundary (plain+spec 12+4 & 15+1), subnormal T=1e-40 TopK==greedy, submit refusals\n", .{});
}

test "qwen4 #34 GPU E2E: single-stream clamp + startup log, unbounded queue, immediate queued cancel, and mid-verify-commit cancel replay" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    var prev_depth_buf: [64:0]u8 = @splat(0);
    const has_prev_depth = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEPTH")) |p| blk_d: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_depth_buf.len);
        @memcpy(prev_depth_buf[0..n], s[0..n]);
        prev_depth_buf[n] = 0;
        break :blk_d true;
    } else false;
    defer {
        if (has_prev_depth) {
            _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", &prev_depth_buf, 1);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        }
    }
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1);
    const costs = CheapDrafts.set();
    defer costs.restore();

    const dir = "/tmp/qwen4_test_issue34_queue_cancel";
    defer cwd.deleteTree(io, dir) catch {};

    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, 512, true, 0x3400);
    defer alloc.free(cfg_json);

    const LogCapture = struct {
        saw_fit_warn: bool = false,
        fn onLog(ctx_ptr: *anyopaque, msg: *const qwen4.vtable.LogMsg) callconv(.c) void {
            const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const s = msg.textSlice();
            if (std.mem.indexOf(u8, s, "max_concurrent=500") != null and
                std.mem.indexOf(u8, s, "fitted to") != null)
            {
                st.saw_fit_warn = true;
            }
        }
    };
    var log_cap: LogCapture = .{};
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&log_cap), .log = LogCapture.onLog, .wake = noopWake };

    const open_req_1: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 32,
        .max_concurrent = 1,
        .memory_budget = 512 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };
    var open_req_16 = open_req_1;
    open_req_16.max_concurrent = 16;
    var open_req_20 = open_req_1;
    open_req_20.max_concurrent = 20;

    const eng = qwen4.engine_entry.loadEngineV2();

    // 1. load_bytes has the first place and the memory of one step. A step has at most 32 rows by default, so
    //    more than 32 requests need no more than 32.
    var bytes_1: u64 = 0;
    var bytes_16: u64 = 0;
    var bytes_20: u64 = 0;
    var bytes_32: u64 = 0;
    var bytes_40: u64 = 0;
    var open_req_32 = open_req_1;
    open_req_32.max_concurrent = 32;
    var open_req_40 = open_req_1;
    open_req_40.max_concurrent = 40;
    try std.testing.expect(eng.load_bytes.?(&open_req_32, &bytes_32).isOk());
    try std.testing.expect(eng.load_bytes.?(&open_req_40, &bytes_40).isOk());
    try std.testing.expect(eng.load_bytes.?(&open_req_1, &bytes_1).isOk());
    try std.testing.expect(eng.load_bytes.?(&open_req_16, &bytes_16).isOk());
    try std.testing.expect(eng.load_bytes.?(&open_req_20, &bytes_20).isOk());
    try std.testing.expect(bytes_16 >= bytes_1);
    try std.testing.expect(bytes_20 >= bytes_16);
    try std.testing.expect(bytes_32 >= bytes_20);
    try std.testing.expectEqual(bytes_32, bytes_40);

    // 2. open with max_concurrent=20 accepts 20 when memory fits (no fixed 16 cap), and a request
    // exceeding the memory budget fits below requested and logs the fitted count clearly.
    {
        var open_info: qwen4.engine_entry.Info = .{};
        var open_v: qwen4.engine_entry.Verdict = .{};
        const open_eh = eng.open.?(&open_req_20, &open_info, &open_v) orelse return error.TestUnexpectedResult;
        defer eng.close.?(open_eh);
        try std.testing.expect(open_v.isOk());
        try std.testing.expectEqual(@as(u32, 20), open_info.max_concurrent);
        try std.testing.expect(open_info.caps.batches);
        try std.testing.expect(open_info.caps.drafts);
    }
    {
        var fit_req = open_req_1;
        fit_req.max_concurrent = 500;
        fit_req.memory_budget = bytes_20 + 128 * 1024 * 1024;
        var fit_info: qwen4.engine_entry.Info = .{};
        var fit_v: qwen4.engine_entry.Verdict = .{};
        const fit_eh = eng.open.?(&fit_req, &fit_info, &fit_v) orelse return error.TestUnexpectedResult;
        defer eng.close.?(fit_eh);
        try std.testing.expect(fit_v.isOk());
        try std.testing.expect(fit_info.max_concurrent >= 2 and fit_info.max_concurrent < 500);
        try std.testing.expect(fit_info.caps.batches);
        try std.testing.expect(fit_info.caps.drafts);
        try std.testing.expect(log_cap.saw_fit_warn);
        const startup_s = fit_info.startupSlice();
        try std.testing.expect(std.mem.indexOf(u8, startup_s, "max_concurrent=500") != null);
        try std.testing.expect(std.mem.indexOf(u8, startup_s, "fitted to") != null);
    }

    // Open single-stream (max_concurrent=1) to verify unbounded waiting queue, immediate queued
    // cancel, mid-verify-commit cancel replay, and zero runtime shader compiles on the first request.
    const rt_before_single: u64 = if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) blk: {
        var pre_ctx = try qs.Context.init(alloc);
        defer pre_ctx.deinit();
        break :blk pre_ctx.dev.runtimeCompileCount();
    } else 0;
    var e_info: qwen4.engine_entry.Info = .{};
    var e_v: qwen4.engine_entry.Verdict = .{};
    const eh = eng.open.?(&open_req_1, &e_info, &e_v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(eh);
    try std.testing.expect(e_v.isOk());
    try std.testing.expectEqual(@as(u32, 1), e_info.max_concurrent);
    try std.testing.expect(!e_info.caps.batches);
    try std.testing.expect(e_info.caps.drafts);

    const SyncCol = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        finish_count: u32 = 0,
        reason: qwen4.engine_entry.Reason = .failed,
        stats: qwen4.engine_entry.Stats = .{},
        toks: [32]u32 = @splat(0),
        len: usize = 0,
        block_on_prefill: bool = false,
        in_prefill_wait: bool = false,
        release_prefill: bool = false,

        fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
            const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const t_io = std.Io.Threaded.global_single_threaded.io();
            st.mu.lockUncancelable(t_io);
            defer st.mu.unlock(t_io);
            switch (ev.kind) {
                .prefilled => {
                    if (st.block_on_prefill) {
                        st.in_prefill_wait = true;
                        st.cond.broadcast(t_io);
                        while (!st.release_prefill) {
                            st.cond.waitUncancelable(t_io, &st.mu);
                        }
                    }
                },
                .tokens => {
                    for (ev.tokensSlice()) |tk| {
                        if (st.len < st.toks.len) {
                            st.toks[st.len] = tk;
                            st.len += 1;
                        }
                    }
                },
                .finished => {
                    st.done = true;
                    st.finish_count += 1;
                    st.reason = ev.reason;
                    if (ev.has_stats != 0) st.stats = ev.stats;
                    st.cond.broadcast(t_io);
                },
                else => {},
            }
            return .go;
        }
    };

    const prompt = [_]u32{ 5, 13, 21, 29, 37, 45, 53, 61 };

    // 3. Unbounded waiting queue (>16 waiting accepted), duplicate-id refusal, and immediate
    //    queued cancel while req 100 runs. Always release `c_run` on unwind before `eng.close`.
    var c_run: SyncCol = .{ .block_on_prefill = true };
    defer {
        c_run.mu.lockUncancelable(io);
        c_run.release_prefill = true;
        c_run.cond.broadcast(io);
        c_run.mu.unlock(io);
    }
    try std.testing.expect(eng.submit.?(eh, 100, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 2,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_run), .event = SyncCol.onEvent }).isOk());

    // Wait until req 100 is actively holding the worker thread inside .prefilled (or fails).
    c_run.mu.lockUncancelable(io);
    while (!c_run.in_prefill_wait and !c_run.done) c_run.cond.waitUncancelable(io, &c_run.mu);
    const entered_prefill_wait = c_run.in_prefill_wait;
    c_run.mu.unlock(io);
    try std.testing.expect(entered_prefill_wait);

    var queued_cols: [18]SyncCol = @splat(.{});
    for (0..17) |i| {
        const qv = eng.submit.?(eh, @intCast(101 + i), &.{
            .prompt = qwen4.vtable.Span(u32).of(&prompt),
            .max_tokens = 2,
            .no_drafts = true,
        }, .{ .ctx = @ptrCast(&queued_cols[i]), .event = SyncCol.onEvent });
        try std.testing.expect(qv.isOk());
    }

    var st_full: qwen4.engine_entry.Status = .{};
    eng.status.?(eh, &st_full);
    try std.testing.expectEqual(@as(u32, 1), st_full.running);
    try std.testing.expectEqual(@as(u32, 17), st_full.waiting);

    // Duplicate active ids (running or queued) are still refused with .unsupported.
    try std.testing.expectEqual(
        qwen4.engine_entry.Verdict.Code.unsupported,
        eng.submit.?(eh, 100, &.{ .prompt = qwen4.vtable.Span(u32).of(&prompt), .max_tokens = 2 }, .{ .ctx = @ptrCast(&queued_cols[17]), .event = SyncCol.onEvent }).code,
    );
    try std.testing.expectEqual(
        qwen4.engine_entry.Verdict.Code.unsupported,
        eng.submit.?(eh, 105, &.{ .prompt = qwen4.vtable.Span(u32).of(&prompt), .max_tokens = 2 }, .{ .ctx = @ptrCast(&queued_cols[17]), .event = SyncCol.onEvent }).code,
    );

    // Cancel queued req 105 while req 100 is STILL blocked: must deliver .finished(.cancelled) immediately.
    eng.cancel.?(eh, 105);
    try std.testing.expect(queued_cols[4].done);
    try std.testing.expectEqual(@as(u32, 1), queued_cols[4].finish_count);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.cancelled, queued_cols[4].reason);
    eng.cancel.?(eh, 105);
    try std.testing.expectEqual(@as(u32, 1), queued_cols[4].finish_count);

    // Additional waiting request 118 is accepted; cancelling all remaining queued requests finishes immediately.
    try std.testing.expect(eng.submit.?(eh, 118, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 2,
        .no_drafts = true,
    }, .{ .ctx = @ptrCast(&queued_cols[17]), .event = SyncCol.onEvent }).isOk());
    for (0..17) |i| {
        if (i == 4) continue;
        eng.cancel.?(eh, @intCast(101 + i));
        try std.testing.expect(queued_cols[i].done);
        try std.testing.expectEqual(@as(u32, 1), queued_cols[i].finish_count);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.cancelled, queued_cols[i].reason);
    }
    eng.cancel.?(eh, 118);
    try std.testing.expect(queued_cols[17].done);
    try std.testing.expectEqual(@as(u32, 1), queued_cols[17].finish_count);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.cancelled, queued_cols[17].reason);

    var st_after_cancel: qwen4.engine_entry.Status = .{};
    eng.status.?(eh, &st_after_cancel);
    try std.testing.expectEqual(@as(u32, 0), st_after_cancel.waiting);

    // Release req 100 and wait for clean completion.
    c_run.mu.lockUncancelable(io);
    c_run.release_prefill = true;
    c_run.cond.broadcast(io);
    while (!c_run.done) c_run.cond.waitUncancelable(io, &c_run.mu);
    c_run.mu.unlock(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_run.reason);
    if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
        var post_ctx = try qs.Context.init(alloc);
        defer post_ctx.deinit();
        try std.testing.expectEqual(rt_before_single, post_ctx.dev.runtimeCompileCount());
    }

    // 4. Cancel between verify and commit in a real drafted speculative round, then replay the
    //    exact same chat prompt on the same engine and assert bit-exact parity with a fresh session.
    const HookCtx = struct {
        eng: qwen4.engine_entry.Engine,
        eh: *anyopaque,
        fired: std.atomic.Value(u32) = .init(0),
        fn beforeCommit(ctx_ptr: ?*anyopaque, req_id: u64) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            _ = self.fired.fetchAdd(1, .acq_rel);
            self.eng.cancel.?(self.eh, req_id);
        }
    };
    var hook_ctx: HookCtx = .{ .eng = eng, .eh = eh };
    qwen4.engine_entry.setTestBeforeCommitHook(eh, HookCtx.beforeCommit, @ptrCast(&hook_ctx));
    defer qwen4.engine_entry.setTestBeforeCommitHook(eh, null, null);

    var c_cancel: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh, 200, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 10,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_cancel), .event = SyncCol.onEvent }).isOk());
    c_cancel.mu.lockUncancelable(io);
    while (!c_cancel.done) c_cancel.cond.waitUncancelable(io, &c_cancel.mu);
    c_cancel.mu.unlock(io);
    try std.testing.expectEqual(@as(u32, 1), hook_ctx.fired.load(.acquire));
    try std.testing.expectEqual(qwen4.engine_entry.Reason.cancelled, c_cancel.reason);
    try std.testing.expectEqual(@as(u32, 0), c_cancel.stats.rounds);
    try std.testing.expectEqual(@as(u32, 0), c_cancel.stats.drafted);
    try std.testing.expectEqual(@as(u32, 0), c_cancel.stats.accepted);
    try std.testing.expectEqual(@as(usize, 1), c_cancel.len);

    // Clear hook and replay the exact same prompt on the same engine handle.
    qwen4.engine_entry.setTestBeforeCommitHook(eh, null, null);
    var c_replay: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh, 201, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 10,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_replay), .event = SyncCol.onEvent }).isOk());
    c_replay.mu.lockUncancelable(io);
    while (!c_replay.done) c_replay.cond.waitUncancelable(io, &c_replay.mu);
    c_replay.mu.unlock(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_replay.reason);
    try std.testing.expectEqual(@as(usize, 10), c_replay.len);
    try std.testing.expect(c_replay.stats.drafted > 0);

    // Fresh session reference on the same model must produce identical tokens bit-for-bit.
    // A process runs one model at a time; the deferred close of `eh` is then a no-op.
    eng.close.?(eh);
    var fresh_info: qwen4.engine_entry.Info = .{};
    var fresh_v: qwen4.engine_entry.Verdict = .{};
    const eh_fresh = eng.open.?(&open_req_1, &fresh_info, &fresh_v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(eh_fresh);
    try std.testing.expect(fresh_v.isOk());

    var c_fresh: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh_fresh, 301, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 10,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_fresh), .event = SyncCol.onEvent }).isOk());
    c_fresh.mu.lockUncancelable(io);
    while (!c_fresh.done) c_fresh.cond.waitUncancelable(io, &c_fresh.mu);
    c_fresh.mu.unlock(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_fresh.reason);
    try std.testing.expectEqual(@as(usize, 10), c_fresh.len);
    try std.testing.expect(c_fresh.stats.drafted > 0);
    try std.testing.expectEqualSlices(u32, c_fresh.toks[0..10], c_replay.toks[0..10]);

    std.debug.print("[qwen4 #34 GPU E2E] PASS: single-stream clamp+log, unbounded queue, immediate queued cancel, mid-verify-commit cancel + fresh-session parity\n", .{});
}

test "qwen4 #37/#50 GPU E2E: oQ4e engine_entry n_draft==0 and cap-crossing plain fallback parity" {
    try expectDraftsMatchPlainToWindow(2053);
}

test "qwen4 #168 GPU E2E: drafts match plain decode up to context_window=2052, where sparse attention starts" {
    try expectDraftsMatchPlainToWindow(2052);
}

fn expectDraftsMatchPlainToWindow(context_window: u32) !void {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    // RoundSession plans `.draft(4)` on round 1,
    // forcing `runGreedySpeculativeRound` at `kv_pos=2046, d_lim=4` (`2046+5=2051 > 2048`) to return
    // `n_draft == 0` and exercise `runSpecPlainFallback` (both `n_draft==0` and post-cap `mtp_capped`).
    const costs = CheapDrafts.set();
    defer costs.restore();

    const dir = ".zig-cache/test-qwen4-oq4e-ndraft0-fallback";
    defer cwd.deleteTree(io, dir) catch {};
    const cfg_json = try buildOq4ePack(dir, .quantized);
    defer alloc.free(cfg_json);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = context_window,
        .max_concurrent = 1,
        .memory_budget = 16 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":2048,\"prompt_reuse\":false}"),
        .host = &host,
    };

    const eng = qwen4.engine_entry.loadEngineV2();
    var e_info: qwen4.engine_entry.Info = .{};
    var e_v: qwen4.engine_entry.Verdict = .{};
    const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(eh);
    try std.testing.expect(e_v.isOk());
    try std.testing.expectEqual(context_window, e_info.context_window);
    try std.testing.expect(e_info.caps.drafts);

    const SyncCol = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: qwen4.engine_entry.Reason = .failed,
        drafted: u64 = 0,
        toks: [16]u32 = @splat(0),
        len: usize = 0,
        fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
            const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const t_io = std.Io.Threaded.global_single_threaded.io();
            st.mu.lockUncancelable(t_io);
            defer st.mu.unlock(t_io);
            switch (ev.kind) {
                .tokens => {
                    for (ev.tokensSlice()) |tk| {
                        if (st.len < st.toks.len) {
                            st.toks[st.len] = tk;
                            st.len += 1;
                        }
                    }
                },
                .finished => {
                    st.done = true;
                    st.reason = ev.reason;
                    st.drafted = if (ev.has_stats != 0) ev.stats.drafted else 0;
                    st.cond.broadcast(t_io);
                },
                else => {},
            }
            return .go;
        }
    };

    var prompt_buf: [2050]u32 = undefined;
    for (0..prompt_buf.len) |i| prompt_buf[i] = @intCast((i * 13 + 7) % 512);

    // Every case fills the context window exactly.
    const Case = struct { plen: u32, max_toks: u32, expect_drafted: bool };
    const cases = [_]Case{
        // At `kv_pos=2050` `step_kernels.maxDraft(2051, 2050) == 0` forces `n_draft == 0` and the plain
        // fallback; the round after it has one token left.
        .{ .plen = 2050, .max_toks = context_window - 2050, .expect_drafted = false },
        // Drafts across 2048 up to the dense->sparse boundary.
        .{ .plen = 2046, .max_toks = context_window - 2046, .expect_drafted = true },
        // Drafts below and across 2048, then crosses the 2051 boundary.
        .{ .plen = 2040, .max_toks = context_window - 2040, .expect_drafted = true },
    };

    for (cases, 0..) |tc, ci| {
        var c_plain: SyncCol = .{};
        try std.testing.expect(eng.submit.?(eh, @intCast(100 + ci * 2), &.{
            .prompt = qwen4.vtable.Span(u32).of(prompt_buf[0..tc.plen]),
            .max_tokens = tc.max_toks,
            .no_drafts = true,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&c_plain), .event = SyncCol.onEvent }).isOk());
        c_plain.mu.lockUncancelable(io);
        while (!c_plain.done) c_plain.cond.waitUncancelable(io, &c_plain.mu);
        c_plain.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_plain.reason);
        try std.testing.expectEqual(@as(usize, tc.max_toks), c_plain.len);

        var c_spec: SyncCol = .{};
        try std.testing.expect(eng.submit.?(eh, @intCast(101 + ci * 2), &.{
            .prompt = qwen4.vtable.Span(u32).of(prompt_buf[0..tc.plen]),
            .max_tokens = tc.max_toks,
            .no_drafts = false,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&c_spec), .event = SyncCol.onEvent }).isOk());
        c_spec.mu.lockUncancelable(io);
        while (!c_spec.done) c_spec.cond.waitUncancelable(io, &c_spec.mu);
        c_spec.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_spec.reason);
        try std.testing.expectEqual(@as(usize, tc.max_toks), c_spec.len);
        if (tc.expect_drafted) {
            try std.testing.expect(c_spec.drafted > 0);
        } else {
            try std.testing.expectEqual(@as(u64, 0), c_spec.drafted);
        }
        try std.testing.expectEqualSlices(u32, c_plain.toks[0..tc.max_toks], c_spec.toks[0..tc.max_toks]);
        std.debug.print("[qwen4 #37/#50 GPU E2E] PASS plen={d} max_tokens={d} drafted={d} (plain == spec exact through boundary, cap, and context_window={d})\n", .{ tc.plen, tc.max_toks, c_spec.drafted, context_window });
    }
}

test "qwen4 #84 GPU E2E: draft_end_2052, drafts stop where plain decode changes to sparse attention" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    const env_name = "MLX_SERVE_QWEN4_MTP_DEPTH";
    var prev_buf: [64:0]u8 = @splat(0);
    const has_prev = if (std.c.getenv(env_name)) |p| blk: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_buf.len);
        @memcpy(prev_buf[0..n], s[0..n]);
        prev_buf[n] = 0;
        break :blk true;
    } else false;
    defer _ = if (has_prev) setenv(env_name, &prev_buf, 1) else unsetenv(env_name);
    _ = setenv(env_name, "4", 1);
    const costs = CheapDrafts.set();
    defer costs.restore();

    const dir = ".zig-cache/test-qwen4-draft-end-2052";
    defer cwd.deleteTree(io, dir) catch {};
    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, 512, true, 0x8400);
    defer alloc.free(cfg_json);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 2100,
        .max_concurrent = 1,
        .memory_budget = 16 * 1024 * 1024 * 1024,
        .settings_json = .{},
        // Small chunks: the MTP head's pass over a chunk of 512 rows does not fit its scratch (ArenaOutOfMemory).
        .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":64,\"prompt_reuse\":false}"),
        .host = &host,
    };
    const eng = qwen4.engine_entry.loadEngineV2();
    var e_info: qwen4.engine_entry.Info = .{};
    var e_v: qwen4.engine_entry.Verdict = .{};
    const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(eh);
    try std.testing.expect(e_v.isOk());
    try std.testing.expect(e_info.caps.drafts);

    const N = 16;
    const Col = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: qwen4.engine_entry.Reason = .failed,
        drafted: u64 = 0,
        toks: [N]u32 = @splat(0),
        len: usize = 0,
        fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
            const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const t_io = std.Io.Threaded.global_single_threaded.io();
            st.mu.lockUncancelable(t_io);
            defer st.mu.unlock(t_io);
            switch (ev.kind) {
                .tokens => for (ev.tokensSlice()) |tk| {
                    if (st.len < N) {
                        st.toks[st.len] = tk;
                        st.len += 1;
                    }
                },
                .finished => {
                    st.done = true;
                    st.reason = ev.reason;
                    st.drafted = if (ev.has_stats != 0) ev.stats.drafted else 0;
                    st.cond.broadcast(t_io);
                },
                else => {},
            }
            return .go;
        }
    };

    var prompt: [2050]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % 512);

    // Every start position from which a draft of 4 can reach 2052 tokens, 2050 (plain decode only) included.
    for (2044..2051) |plen| {
        var cols: [2]Col = .{ .{}, .{} };
        for (&cols, 0..) |*c, i| {
            try std.testing.expect(eng.submit.?(eh, @intCast(plen * 2 + i), &.{
                .prompt = qwen4.vtable.Span(u32).of(prompt[0..plen]),
                .max_tokens = N,
                .no_drafts = i == 0,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, .{ .ctx = @ptrCast(c), .event = Col.onEvent }).isOk());
            c.mu.lockUncancelable(io);
            while (!c.done) c.cond.waitUncancelable(io, &c.mu);
            c.mu.unlock(io);
            try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c.reason);
            try std.testing.expectEqual(@as(usize, N), c.len);
        }
        try std.testing.expectEqual(@as(u64, 0), cols[0].drafted);
        try std.testing.expect(cols[1].drafted > 0);
        try std.testing.expectEqualSlices(u32, &cols[0].toks, &cols[1].toks);
    }
}

test "qwen4 quicksilver#1627 GPU E2E: a model opened after another one was closed behaves as if opened first" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    const dir = ".zig-cache/test-qwen4-issue1627-reopen";
    defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};
    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, 512, true, 0x1627);
    defer alloc.free(cfg_json);
    // Other weights, so that a weight or buffer left from the closed model changes the tokens.
    const small_dir = ".zig-cache/test-qwen4-issue1627-reopen-small";
    defer std.Io.Dir.cwd().deleteTree(io, small_dir) catch {};
    alloc.free(try writeVerifyReady2LayerMtpPack(alloc, io, small_dir, 512, true, 0x1628));

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const large: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 256,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };
    // The limit of the small model is exactly its own need, so the large one cannot open under it.
    var small = large;
    small.context = 32;
    small.model_dir = qwen4.vtable.Str.of(small_dir);
    var small_bytes: u64 = 0;
    var large_bytes: u64 = 0;
    try std.testing.expect(qwen4.vtable.vtable.load_bytes.?(&small, &small_bytes).isOk());
    try std.testing.expect(qwen4.vtable.vtable.load_bytes.?(&large, &large_bytes).isOk());
    try std.testing.expect(small_bytes < large_bytes);
    small.memory_budget = small_bytes;

    const N = 8;
    const Run = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: qwen4.engine_entry.Reason = .failed,
        toks: [N]u32 = @splat(0),
        len: usize = 0,
        mem: qwen4.engine_entry.Memory = .{},

        fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
            const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const t_io = std.Io.Threaded.global_single_threaded.io();
            st.mu.lockUncancelable(t_io);
            defer st.mu.unlock(t_io);
            switch (ev.kind) {
                .tokens => for (ev.tokensSlice()) |tk| {
                    if (st.len < N) {
                        st.toks[st.len] = tk;
                        st.len += 1;
                    }
                },
                .finished => {
                    st.done = true;
                    st.reason = ev.reason;
                    st.cond.broadcast(t_io);
                },
                else => {},
            }
            return .go;
        }
    };

    const prompt = [_]u32{ 5, 19, 43, 87, 131, 211 };
    const eng = qwen4.engine_entry.loadEngineV2();
    var runs: [4]Run = @splat(.{});
    for (&runs, 0..) |*run, i| {
        const req = if (i % 2 == 0) &large else &small;
        var info: qwen4.engine_entry.Info = .{};
        var v: qwen4.engine_entry.Verdict = .{};
        const h = eng.open.?(req, &info, &v) orelse {
            std.debug.print("open {d} (context {d}) refused: {s}\n", .{ i, req.context, v.whySlice() });
            return error.TestUnexpectedResult;
        };
        defer eng.close.?(h);
        try std.testing.expectEqual(req.context, info.context_window);
        try std.testing.expect(eng.submit.?(h, 1, &.{
            .prompt = qwen4.vtable.Span(u32).of(&prompt),
            .max_tokens = N,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(run), .event = Run.onEvent }).isOk());
        run.mu.lockUncancelable(io);
        while (!run.done) run.cond.waitUncancelable(io, &run.mu);
        run.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, run.reason);
        try std.testing.expectEqual(@as(usize, N), run.len);
        // The slot is freed after the finish event, and until then it counts as active memory.
        var status: qwen4.engine_entry.Status = .{};
        while (true) {
            eng.status.?(h, &status);
            if (status.running == 0) break;
            try std.Thread.yield();
        }
        eng.memory.?(h, &run.mem);
        try std.testing.expect(run.mem.active > 0);
    }
    for (runs[0..2], runs[2..4]) |*first, *again| {
        try std.testing.expectEqualSlices(u32, &first.toks, &again.toks);
        try std.testing.expectEqual(first.mem, again.mem);
    }
    // The checks above say something only if the two models differ.
    try std.testing.expect(!std.mem.eql(u32, &runs[0].toks, &runs[1].toks));
    try std.testing.expect(runs[1].mem.peak < runs[0].mem.peak);
}

test "qwen4 #18 step 5 GPU: verify early async CB flush is 0-ULP bit-exact and zero-drain" {
    var probe_ctx = try qs.Context.init(std.testing.allocator);
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    var prev_depth_buf: [64:0]u8 = @splat(0);
    const has_prev_depth = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEPTH")) |p| blk_d: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_depth_buf.len);
        @memcpy(prev_depth_buf[0..n], s[0..n]);
        prev_depth_buf[n] = 0;
        break :blk_d true;
    } else false;
    defer {
        if (has_prev_depth) {
            _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", &prev_depth_buf, 1);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        }
    }
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1);

    const dir = "/tmp/qwen4_test_issue18_verify_flush_8l";
    defer cwd.deleteTree(io, dir) catch {};

    const VOCAB: usize = 512;
    const cfg_json = try writeVerifyReadyNLayerMtpPack(alloc, io, dir, VOCAB, 8, true, 0x1805, null);
    defer alloc.free(cfg_json);
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);

    var exec = try qwen4.metal_executor.MetalExecutor.init(
        alloc,
        dir,
        cfg,
        .hint8,
        256,
        64,
        1,
        2 * 1024 * 1024 * 1024,
        null,
        null,
    );
    defer exec.deinit();

    const prompt = [_]u32{ 5, 17, 29, 41 };
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    exec.resetSlotState(0);
    _ = try exec.runForwardStep(0, &prompt, .prefill, true, null, &tel);

    // 1. Direct multi-CB async flush (prof_lm_split=false) vs single-CB reference (step_opt=null):
    //    both linear (M=4) and branching tree (M=4) verify must be 0-ULP bit-exact across ALL M*VOCAB
    //    logits, emit 4 CBs on an 8-layer model (flushes at L0, L3, L6), and NEVER trigger blocking
    //    LM-split profiling drains (`prof_split_active == false`, `host_sync_drains == 0`).
    const lin_tree = try qwen4.spec_tree.SpecTree.fromLinearChain(11, &.{ 23, 37, 53 });
    var branch_tree: qwen4.spec_tree.SpecTree = .{
        .len = 4,
        .tokens = @splat(0),
        .parents = @splat(-1),
        .depths = @splat(0),
    };
    branch_tree.tokens[0] = 11;
    branch_tree.tokens[1] = 23;
    branch_tree.tokens[2] = 37;
    branch_tree.tokens[3] = 53;
    branch_tree.parents[1] = 0;
    branch_tree.parents[2] = 0;
    branch_tree.parents[3] = 1;
    branch_tree.depths[1] = 1;
    branch_tree.depths[2] = 1;
    branch_tree.depths[3] = 2;

    const sl = &exec.slot_states[0];
    const ref_logits = try alloc.alloc(f32, 4 * VOCAB);
    defer alloc.free(ref_logits);

    for ([_]qwen4.spec_tree.SpecTree{ lin_tree, branch_tree }) |tree| {
        // 1a. Single-CB reference (`ctx_opt = null, step_opt = null, prof_lm_split = false`).
        try exec.scratch_arena.reset();
        const prep_ref = try qwen4.routes.forward_dataflow.prepareForwardStepTree(
            exec.ctx.dev,
            &exec.scratch_arena,
            &exec.weights,
            exec.cfg,
            exec.active_route,
            .tree_verify,
            tree.tokens[0..tree.len],
            null,
            &tree,
            sl,
            true,
            null,
            null,
        );
        var step_ref = try qwen4.routes.gpu_step.StepScope.begin(&exec.ctx, &exec.scratch_arena);
        errdefer step_ref.abort();
        var tel_ref: qwen4.call_telemetry.CallTelemetry = .{};
        const meta_ref = try qwen4.routes.forward_dataflow.encodeForwardStepIntoEncoder(
            exec.ctx.dev,
            exec.fcCache(),
            &step_ref.enc,
            null,
            null,
            false,
            &exec.scratch_arena,
            &prep_ref,
            &exec.weights,
            exec.cfg,
            exec.active_route,
            .tree_verify,
            tree.tokens[0..tree.len],
            sl,
            .f32_host,
            &tel_ref,
        );
        _ = try step_ref.commitAndWait();
        try std.testing.expectEqual(@as(u32, 1), step_ref.total_cbs);
        try std.testing.expect(!meta_ref.prof_split_active);
        @memcpy(ref_logits, sl.logits_f32.hostSlice(f32).?[0 .. 4 * VOCAB]);

        // 1b. Multi-CB async flush across default (L0+mid) and explicit strides {0, 2, 4} (`prof_lm_split = false`).
        for ([_]struct { stride: ?u32, want_cbs: u32 }{
            .{ .stride = null, .want_cbs = 3 }, // default L0 + mid (L3 on 8L)
            .{ .stride = 0, .want_cbs = 1 }, // disabled
            .{ .stride = 2, .want_cbs = 5 }, // L0, L2, L4, L6
            .{ .stride = 4, .want_cbs = 3 }, // L0, L4
        }) |sc_tc| {
            try exec.scratch_arena.reset();
            const prep_fl = try qwen4.routes.forward_dataflow.prepareForwardStepTree(
                exec.ctx.dev,
                &exec.scratch_arena,
                &exec.weights,
                exec.cfg,
                exec.active_route,
                .tree_verify,
                tree.tokens[0..tree.len],
                null,
                &tree,
                sl,
                true,
                null,
                null,
            );
            var step_fl = try qwen4.routes.gpu_step.StepScope.begin(&exec.ctx, &exec.scratch_arena);
            errdefer step_fl.abort();
            step_fl.verify_flush_stride = sc_tc.stride;
            var tel_fl: qwen4.call_telemetry.CallTelemetry = .{};
            const meta_fl = try qwen4.routes.forward_dataflow.encodeForwardStepIntoEncoder(
                exec.ctx.dev,
                exec.fcCache(),
                &step_fl.enc,
                &exec.ctx,
                &step_fl,
                false,
                &exec.scratch_arena,
                &prep_fl,
                &exec.weights,
                exec.cfg,
                exec.active_route,
                .tree_verify,
                tree.tokens[0..tree.len],
                sl,
                .f32_host,
                &tel_fl,
            );
            _ = try step_fl.commitAndWait();
            try std.testing.expectEqual(sc_tc.want_cbs, step_fl.total_cbs);
            try std.testing.expect(!meta_fl.prof_split_active);
            try std.testing.expectEqual(@as(f64, 0.0), meta_fl.prof_trunk_gpu_ms);
            try std.testing.expectEqual(@as(f64, 0.0), meta_fl.prof_lm_gpu_ms);

            const fl_logits = sl.logits_f32.hostSlice(f32).?[0 .. 4 * VOCAB];
            for (ref_logits, fl_logits) |rv, fv| {
                try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(fv)));
            }
        }

        // 1c. Executor `verifySpeculativeTree` path exercises multi-CB async flush with zero drains
        //     and matches ref argmax across all 4 rows.
        var am_out: [4]u32 = @splat(0);
        const rcpt = try exec.verifySpeculativeTree(0, &tree, &am_out, null, &tel);
        try std.testing.expectEqual(@as(u32, 3), rcpt.command_buffers);
        try std.testing.expectEqual(@as(u32, 0), rcpt.host_sync_drains);
        for (0..4) |r| {
            const want_am = argmaxF32Slice(ref_logits[r * VOCAB .. (r + 1) * VOCAB]);
            try std.testing.expectEqual(want_am, am_out[r]);
        }
    }

    // 2. Executor `runGreedySpeculativeRound` (M=3) also uses async CB flush (`command_buffers == 3`,
    //    `host_sync_drains == 0`) with zero stale-encoder errors.
    var draft_out: [2]u32 = @splat(0);
    var verify_out: [3]u32 = @splat(0);
    const gr = try exec.runGreedySpeculativeRound(0, 11, 2, &draft_out, &verify_out, null, &tel);
    try std.testing.expectEqual(@as(u32, 3), gr.receipt.?.command_buffers);
    try std.testing.expectEqual(@as(u32, 0), gr.receipt.?.host_sync_drains);

    // 3. Negative contract: passing a non-aliasing `enc != &step.enc` alongside `step_opt != null`
    //    must fail closed with `error.InvalidShape`.
    try exec.scratch_arena.reset();
    const prep_neg = try qwen4.routes.forward_dataflow.prepareForwardStepTree(
        exec.ctx.dev,
        &exec.scratch_arena,
        &exec.weights,
        exec.cfg,
        exec.active_route,
        .tree_verify,
        lin_tree.tokens[0..lin_tree.len],
        null,
        &lin_tree,
        sl,
        true,
        null,
        null,
    );
    var step_neg = try qwen4.routes.gpu_step.StepScope.begin(&exec.ctx, &exec.scratch_arena);
    defer step_neg.abort();
    var copy_enc = step_neg.enc;
    var tel_neg: qwen4.call_telemetry.CallTelemetry = .{};
    try std.testing.expectError(error.InvalidShape, qwen4.routes.forward_dataflow.encodeForwardStepIntoEncoder(
        exec.ctx.dev,
        exec.fcCache(),
        &copy_enc,
        &exec.ctx,
        &step_neg,
        false,
        &exec.scratch_arena,
        &prep_neg,
        &exec.weights,
        exec.cfg,
        exec.active_route,
        .tree_verify,
        lin_tree.tokens[0..lin_tree.len],
        sl,
        .f32_host,
        &tel_neg,
    ));

    std.debug.print("[qwen4 #18 step 5 GPU] PASS: 8L linear+branching tree_verify (M=4) & greedy spec round (M=3) 0-ULP bit-exact, 3 CBs, 0 drains, prof_split=false\n", .{});
}

test "qwen4 HINT8 small-M trunk MoE: M=1 matches encodeMoeM1 & M=2..8,12,13,16 match M=1 at 0 ULP" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const cfg = qwen4.served_model.withServedSizes(.{ .num_hidden_layers = 40, .vocab_size = 248320 });

    // 1. Shared predicate boundary + Note 4c (`sh_gu` gated on `joined_shared_gu`).
    try std.testing.expect(!qwen4.routes.forward_dataflow.isHint8SmallMMoeShape(.hint8, 0, cfg));
    for (1..17) |m_i| {
        try std.testing.expect(qwen4.routes.forward_dataflow.isHint8SmallMMoeShape(.hint8, @intCast(m_i), cfg));
        try std.testing.expect(!qwen4.routes.forward_dataflow.isHint8SmallMMoeShape(.oq4e, @intCast(m_i), cfg));
    }
    try std.testing.expect(!qwen4.routes.forward_dataflow.isHint8SmallMMoeShape(.hint8, 17, cfg));
    {
        const base_spec: qwen4.routes.forward_dataflow.StepScratchSpec = .{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = .decode_batch,
            .tokens_in_step = 8,
            .qsa_nb = 64,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 0,
            .ple_k_size = 0,
            .has_ple = false,
            .ple_n_heads = 0,
            .ple_ngram_size = 0,
            .emit_logits = false,
            .fast_caps = .{ .joined_shared_gu = true },
        };
        const plan_joined = qwen4.routes.forward_dataflow.buildScratchBufferPlan(base_spec);
        var no_joined = base_spec;
        no_joined.fast_caps.joined_shared_gu = false;
        const plan_split = qwen4.routes.forward_dataflow.buildScratchBufferPlan(no_joined);
        try std.testing.expect(plan_joined.plan.slots[plan_joined.sh_gu].enabled);
        try std.testing.expect(!plan_split.plan.slots[plan_split.sh_gu].enabled);
    }

    // 2. Allocate 1 full 35B-geometry HINT8 MoE layer (`H=2048, I=512, E=256, topk=8`) on GPU.
    var w_arena = try ctx.createArena(1024 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try ctx.createArena(64 * 1024 * 1024);
    defer s_arena.deinit();

    const H: usize = 2048;
    const INTER: usize = 512;
    const E: usize = 256;
    const TOPK: usize = 8;
    const MAX_M: usize = 16;

    const gu_w = try w_arena.allocTensor(&.{ E, INTER * 2, H }, .int8);
    const gu_s = try w_arena.allocTensor(&.{ E, H / 256, INTER * 2 }, .float32);
    const dn_w = try w_arena.allocTensor(&.{ E, H, INTER }, .int8);
    const dn_s = try w_arena.allocTensor(&.{ E, INTER / 256, H }, .float32);
    const sgu_w = try w_arena.allocTensor(&.{ INTER * 2, H }, .int8);
    const sgu_s = try w_arena.allocTensor(&.{ H / 256, INTER * 2 }, .float32);
    const sdn_w = try w_arena.allocTensor(&.{ H, INTER }, .int8);
    const sdn_s = try w_arena.allocTensor(&.{ INTER / 256, H }, .float32);
    const sg_w = try w_arena.allocTensor(&.{ INTER, H }, .int8);
    const sg_s = try w_arena.allocTensor(&.{ H / 256, INTER }, .float32);
    const su_w = try w_arena.allocTensor(&.{ INTER, H }, .int8);
    const su_s = try w_arena.allocTensor(&.{ H / 256, INTER }, .float32);
    const router_values = try w_arena.allocTensor(&.{ H, E }, .bfloat16);
    const wsg = try w_arena.allocTensor(&.{H}, .bfloat16);

    // Fast deterministic word-wise fill for large INT8 weight buffers (keeps test runtime <2s).
    const fillI8Fast = struct {
        fn run(t: qs.Tensor, seed: u64) void {
            const bytes = t.hostSlice(u8).?;
            const words: []u64 = @alignCast(std.mem.bytesAsSlice(u64, bytes));
            var st: u64 = seed;
            for (words) |*w| {
                st = st *% 6364136223846793005 +% 1442695040888963407;
                // Keep signed bytes centered in [-64, +63] via bit-6 sign extension.
                const raw = st & 0x7f7f7f7f7f7f7f7f;
                const neg = (raw & 0x4040404040404040) << 1;
                w.* = raw | neg;
            }
        }
    }.run;
    const fillF32Scales = struct {
        fn run(t: qs.Tensor, seed: u64, scale: f32) void {
            var prng = std.Random.DefaultPrng.init(seed);
            for (t.hostSlice(f32).?) |*v| v.* = (prng.random().float(f32) * 0.5 + 0.5) * scale;
        }
    }.run;
    const fillBf16Tensor = struct {
        fn run(t: qs.Tensor, seed: u64, amp: f32) void {
            var prng = std.Random.DefaultPrng.init(seed);
            for (t.hostSlice(u16).?) |*v| {
                const fv: f32 = (prng.random().float(f32) - 0.5) * 2.0 * amp;
                v.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
            }
        }
    }.run;

    fillI8Fast(gu_w, 0x3801_0001);
    fillI8Fast(dn_w, 0x3801_0002);
    fillI8Fast(sgu_w, 0x3801_0003);
    fillI8Fast(sdn_w, 0x3801_0004);
    fillI8Fast(sg_w, 0x3801_0005);
    fillI8Fast(su_w, 0x3801_0006);
    fillF32Scales(gu_s, 0x3802_0001, 0.004);
    fillF32Scales(dn_s, 0x3802_0002, 0.004);
    fillF32Scales(sgu_s, 0x3802_0003, 0.004);
    fillF32Scales(sdn_s, 0x3802_0004, 0.004);
    fillF32Scales(sg_s, 0x3802_0005, 0.004);
    fillF32Scales(su_s, 0x3802_0006, 0.004);
    fillBf16Tensor(router_values, 0x3803_0001, 0.15);
    fillBf16Tensor(wsg, 0x3803_0002, 0.15);
    const router = try storedRouter(&w_arena, E, H, router_values.hostSlice(u16).?);
    const wr = router.bf16;

    const moe_block: qwen4.model_weights.MoeTensorBlock = .{
        .router = router,
        .experts = .{ .hint8 = .{
            .gu_w = gu_w,
            .gu_s = gu_s,
            .dn_w = dn_w,
            .dn_s = dn_s,
        } },
        .shared_gate = .{ .hint8 = .{ .w_q = sg_w, .w_s = sg_s } },
        .shared_up = .{ .hint8 = .{ .w_q = su_w, .w_s = su_s } },
        .shared_gate_up = .{ .hint8 = .{ .w_q = sgu_w, .w_s = sgu_s } },
        .shared_down = .{ .hint8 = .{ .w_q = sdn_w, .w_s = sdn_s } },
        .shared_expert_gate = .{ .bf16 = wsg },
    };

    const x_all = try w_arena.allocTensor(&.{ MAX_M, H }, .bfloat16);
    fillBf16Tensor(x_all, 0x3804_cafe, 0.75);
    const x_all_u16 = x_all.hostSlice(u16).?;

    // Strict fallback mode: prove ZERO slow fallbacks anywhere across M=1..16!
    qwen4.routes.forward_dataflow.setFallbackDebugModeForTest(.strict);
    defer qwen4.routes.forward_dataflow.setFallbackDebugModeForTest(null);

    const runSmallM = struct {
        fn call(
            c: *qs.Context,
            arena: *qs.Arena,
            moe: *const qwen4.model_weights.MoeTensorBlock,
            wr_t: qs.Tensor,
            wsg_t: qs.Tensor,
            x_src_u16: []const u16,
            m: usize,
            out_host: []u16,
        ) !void {
            try arena.reset();
            const m_i32: i32 = @intCast(m);
            const ta_i32: i32 = @intCast(m * TOPK);
            const x_in = try arena.allocTensor(&.{ m_i32, H }, .bfloat16);
            @memcpy(x_in.hostSlice(u16).?, x_src_u16[0 .. m * H]);
            const br_out = try arena.allocTensor(&.{ m_i32, H }, .bfloat16);
            const sc: qwen4.routes.forward_dataflow.Hint8SmallMMoeScratch = .{
                .x_rot_m = try arena.allocTensor(&.{ m_i32, H }, .bfloat16),
                .r_logits_bf16 = try arena.allocTensor(&.{ m_i32, E }, .bfloat16),
                .r_inds = try arena.allocTensor(&.{ta_i32}, .uint32),
                .r_scores = try arena.allocTensor(&.{ta_i32}, .bfloat16),
                .r_sg = try arena.allocTensor(&.{m_i32}, .bfloat16),
                .moe_y1 = try arena.allocTensor(&.{ ta_i32, INTER * 2 }, .bfloat16),
                .moe_mid = try arena.allocTensor(&.{ ta_i32, INTER }, .bfloat16),
                .sh_gu = try arena.allocTensor(&.{ m_i32, INTER * 2 }, .bfloat16),
                .sh_g = try arena.allocTensor(&.{ m_i32, INTER }, .bfloat16),
                .sh_u = try arena.allocTensor(&.{ m_i32, INTER }, .bfloat16),
                .sh_act = try arena.allocTensor(&.{ m_i32, INTER }, .bfloat16),
                .sh_down = try arena.allocTensor(&.{ m_i32, H }, .bfloat16),
                .lin_sc_h = .{
                    .rot_bf16 = try arena.allocTensor(&.{ m_i32, H }, .bfloat16),
                    .quant_i8 = try arena.allocTensor(&.{ m_i32, H }, .int8),
                    .quant_s = try arena.allocTensor(&.{ H / 256, m_i32 }, .float32),
                },
                .lin_sc_sh = .{
                    .rot_bf16 = try arena.allocTensor(&.{ m_i32, INTER }, .bfloat16),
                    .quant_i8 = try arena.allocTensor(&.{ m_i32, INTER }, .int8),
                    .quant_s = try arena.allocTensor(&.{ INTER / 256, m_i32 }, .float32),
                },
            };
            var moe_cache: qwen4.linear_dispatch.ActCache = .{};
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            var cb = try c.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try qwen4.routes.forward_dataflow.encodeHint8SmallMMoe(
                c.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&c.pipelines),
                &enc,
                moe,
                wr_t,
                wsg_t,
                x_in,
                br_out,
                sc,
                &moe_cache,
                &tel,
            );
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expectEqual(@as(u64, 1), tel.get(.moe_router));
            try std.testing.expectEqual(@as(u64, 1), tel.get(.moe_stage1));
            try std.testing.expectEqual(@as(u64, 1), tel.get(.moe_stage2));
            @memcpy(out_host[0 .. m * H], br_out.hostSlice(u16).?);
        }
    }.call;

    // 3. Collect M=1 baseline for every row `0..MAX_M-1` AND prove row 0 matches `encodeMoeM1` at 0 ULP!
    const ref_m1_rows = try alloc.alloc(u16, MAX_M * H);
    defer alloc.free(ref_m1_rows);
    for (0..MAX_M) |r| {
        try runSmallM(&ctx, &s_arena, &moe_block, wr, wsg, x_all_u16[r * H .. (r + 1) * H], 1, ref_m1_rows[r * H .. (r + 1) * H]);
    }
    // Sanity: M=1 outputs are finite & non-zero.
    var any_nz = false;
    for (ref_m1_rows[0..H]) |bits| {
        const fv = bf16ToF32(bits);
        try std.testing.expect(std.math.isFinite(fv));
        if (@abs(fv) > 1e-4) any_nz = true;
    }
    try std.testing.expect(any_nz);

    // Compare `encodeHint8SmallMMoe(M=1)` against `encodeMoeM1(M=1)` (existing W8A16 decode reference): 0 ULP!
    {
        try s_arena.reset();
        const x1 = try s_arena.allocTensor(&.{ 1, H }, .bfloat16);
        @memcpy(x1.hostSlice(u16).?, x_all_u16[0..H]);
        const out_m1 = try s_arena.allocTensor(&.{ 1, H }, .bfloat16);
        const lin_sc_m1: qwen4.linear_dispatch.LinearScratch = .{
            .rot_bf16 = try s_arena.allocTensor(&.{ 1, H }, .bfloat16),
            .quant_i8 = try s_arena.allocTensor(&.{ 1, H }, .int8),
            .quant_s = try s_arena.allocTensor(&.{ H / 256, 1 }, .float32),
        };
        var dummy_weights: qwen4.model_weights.LoadedQwen4Weights = .forTest(.hint8);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeMoeM1(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            &s_arena,
            &dummy_weights,
            &moe_block,
            cfg,
            .hint8,
            x1,
            out_m1,
            lin_sc_m1,
        );
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqualSlices(u16, out_m1.hostSlice(u16).?, ref_m1_rows[0..H]);
    }

    // 4. Block-level M=2..8, 12, 13, 16 vs M=1 0-ULP proof across the ENTIRE 5-wave chain
    // (including 12 + (M-12) chunked W8A16 shared GEMV at M=13, 16 matching plugin max_m=16)!
    const got_buf = try alloc.alloc(u16, MAX_M * H);
    defer alloc.free(got_buf);
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 12, 13, 16 }) |m| {
        try runSmallM(&ctx, &s_arena, &moe_block, wr, wsg, x_all_u16[0 .. m * H], m, got_buf[0 .. m * H]);
        for (0..m) |r| {
            try std.testing.expectEqualSlices(
                u16,
                ref_m1_rows[r * H .. (r + 1) * H],
                got_buf[r * H .. (r + 1) * H],
            );
        }
    }
    std.debug.print("[qwen4 HINT8 small-M MoE] PASS: M=1 == encodeMoeM1 (0 ULP), M=2..8,12,13,16 == M=1 (0 ULP across all rows)\n", .{});
}

test "qwen4 #53 GPU 0-ULP parity: PleDiskTable (.cached) matches encodePleGatherHost (.resident) across all 5 formats" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    const eos: u32 = 151645;
    const NGRAM_SZ: usize = 3;
    const HPN: usize = 4;
    const N_HEADS: usize = (NGRAM_SZ - 1) * HPN;
    const DIM: usize = 128;
    const M: usize = 24;
    const nh = try qwen4.ple_hash.NgramHash.init(248320, NGRAM_SZ, HPN, 64, 16, 1234, 0, eos);
    const total_rows: usize = @intCast(nh.total_rows);

    var prev_ctx: [qwen4.ple_hash.MAX_NGRAM_SIZE]u32 = @splat(eos);
    prev_ctx[0] = 42;
    prev_ctx[1] = 99;
    var tokens: [M]u32 = undefined;
    for (0..M) |i| tokens[i] = if (i == 9) eos else @intCast(1000 + i * 37);

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const toks_t = try arena.allocTensor(&.{ @intCast(M), @intCast(NGRAM_SZ) }, .uint32);
    const toks_s = toks_t.hostSlice(u32).?;
    for (0..M) |ti| {
        toks_s[ti * NGRAM_SZ + 0] = tokens[ti];
        toks_s[ti * NGRAM_SZ + 1] = if (ti >= 1) tokens[ti - 1] else prev_ctx[1];
        toks_s[ti * NGRAM_SZ + 2] = if (ti >= 2) tokens[ti - 2] else if (ti == 1) prev_ctx[1] else prev_ctx[0];
    }
    const params_t = try arena.allocTensor(&.{81}, .int64);
    const out_gpu_t = try arena.allocTensor(&.{ @intCast(M), @intCast(N_HEADS), @intCast(DIM) }, .bfloat16);

    const out_disk_lin = try alloc.alloc(u16, M * N_HEADS * DIM);
    defer alloc.free(out_disk_lin);
    const out_disk_win = try alloc.alloc(u16, M * N_HEADS * DIM);
    defer alloc.free(out_disk_win);
    const out_disk_async = try alloc.alloc(u16, M * N_HEADS * DIM);
    defer alloc.free(out_disk_async);

    const formats = [_]struct {
        mw_fmt: qwen4.metal_weights.WrappedPleFormat,
        gpu_fmt: qwen4_model.dispatch.PleRowFormat,
        decl: qwen4.config.PleNgramQuantFormat,
        row_bytes: usize,
    }{
        .{ .mw_fmt = .bf16, .gpu_fmt = .bf16, .decl = .unspecified, .row_bytes = DIM * 2 },
        .{ .mw_fmt = .hint4l_g16, .gpu_fmt = .hint4l_g16, .decl = .hint4l_g16, .row_bytes = 72 },
        .{ .mw_fmt = .hint4xl_g16_m8, .gpu_fmt = .hint4xl_g16_m8, .decl = .hint4xl_g16_m8, .row_bytes = 76 },
        .{ .mw_fmt = .q4_g32, .gpu_fmt = .q4_g32, .decl = .unspecified, .row_bytes = 80 },
        .{ .mw_fmt = .hint4v2_s16d16, .gpu_fmt = .hint4v2_s16d16, .decl = .hint4v2_s16d16, .row_bytes = 76 },
    };

    for (formats) |fspec| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const r0 = total_rows / 2;
        const r1 = total_rows - r0;

        var rng = std.Random.DefaultPrng.init(@as(u64, 0x53_0000) + @as(u64, @intFromEnum(fspec.mw_fmt)));
        const r = rng.random();

        const raw_bytes = try alloc.alignedAlloc(u8, .@"2", total_rows * fspec.row_bytes);
        defer alloc.free(raw_bytes);
        if (fspec.mw_fmt == .bf16) {
            fillBf16(std.mem.bytesAsSlice(u16, raw_bytes), 0x53_BF16, 1.5);
        } else {
            for (0..total_rows) |ri| {
                const row = raw_bytes[ri * fspec.row_bytes ..][0..fspec.row_bytes];
                for (row[0..64]) |*b| b.* = r.int(u8);
                switch (fspec.mw_fmt) {
                    .hint4l_g16 => {
                        std.mem.writeInt(u32, row[64..68], r.int(u32), .little);
                        const sc: f32 = 0.01 + r.float(f32) * 0.05;
                        std.mem.writeInt(u32, row[68..72], @bitCast(sc), .little);
                    },
                    .hint4xl_g16_m8, .hint4v2_s16d16 => {
                        for (row[64..72]) |*m| m.* = r.int(u8);
                        const sc: f32 = 0.01 + r.float(f32) * 0.05;
                        std.mem.writeInt(u32, row[72..76], @bitCast(sc), .little);
                    },
                    .q4_g32 => {
                        for (0..4) |g| {
                            const sc: f32 = 0.01 + r.float(f32) * 0.2;
                            const bi: f32 = (r.float(f32) - 0.5) * 0.4;
                            std.mem.writeInt(u16, row[64 + g * 2 ..][0..2], qs.f32ToBf16(sc), .little);
                            std.mem.writeInt(u16, row[72 + g * 2 ..][0..2], qs.f32ToBf16(bi), .little);
                        }
                    },
                    .bf16 => unreachable,
                }
            }
        }

        // Write a real multi-shard SafeTensors file for this format.
        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(alloc);
        var payload_all: std.ArrayList(u8) = .empty;
        defer payload_all.deinit(alloc);
        const appendEntry = struct {
            fn call(a: std.mem.Allocator, h: *std.ArrayList(u8), p: *std.ArrayList(u8), first: bool, name: []const u8, dtype: []const u8, d0: u64, d1: u64, bytes: []const u8) !void {
                if (!first) try h.append(a, ',');
                const off0 = p.items.len;
                try p.appendSlice(a, bytes);
                const off1 = p.items.len;
                const entry = try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ name, dtype, d0, d1, off0, off1 });
                defer a.free(entry);
                try h.appendSlice(a, entry);
            }
        }.call;

        try hdr.append(alloc, '{');
        if (fspec.mw_fmt == .q4_g32) {
            const w0 = try alloc.alloc(u8, r0 * 64);
            defer alloc.free(w0);
            const s0 = try alloc.alloc(u8, r0 * 8);
            defer alloc.free(s0);
            const b0 = try alloc.alloc(u8, r0 * 8);
            defer alloc.free(b0);
            const w1 = try alloc.alloc(u8, r1 * 64);
            defer alloc.free(w1);
            const s1 = try alloc.alloc(u8, r1 * 8);
            defer alloc.free(s1);
            const b1 = try alloc.alloc(u8, r1 * 8);
            defer alloc.free(b1);
            for (0..r0) |ri| {
                const row = raw_bytes[ri * 80 ..][0..80];
                @memcpy(w0[ri * 64 ..][0..64], row[0..64]);
                @memcpy(s0[ri * 8 ..][0..8], row[64..72]);
                @memcpy(b0[ri * 8 ..][0..8], row[72..80]);
            }
            for (0..r1) |ri| {
                const row = raw_bytes[(r0 + ri) * 80 ..][0..80];
                @memcpy(w1[ri * 64 ..][0..64], row[0..64]);
                @memcpy(s1[ri * 8 ..][0..8], row[64..72]);
                @memcpy(b1[ri * 8 ..][0..8], row[72..80]);
            }
            try appendEntry(alloc, &hdr, &payload_all, true, "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight", "U32", r0, 16, w0);
            try appendEntry(alloc, &hdr, &payload_all, false, "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales", "BF16", r0, 4, s0);
            try appendEntry(alloc, &hdr, &payload_all, false, "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases", "BF16", r0, 4, b0);
            try appendEntry(alloc, &hdr, &payload_all, false, "model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.weight", "U32", r1, 16, w1);
            try appendEntry(alloc, &hdr, &payload_all, false, "model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.scales", "BF16", r1, 4, s1);
            try appendEntry(alloc, &hdr, &payload_all, false, "model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.biases", "BF16", r1, 4, b1);
        } else {
            const dt_s: []const u8 = if (fspec.mw_fmt == .bf16) "BF16" else "U8";
            const d1: u64 = if (fspec.mw_fmt == .bf16) DIM else fspec.row_bytes;
            try appendEntry(alloc, &hdr, &payload_all, true, "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", dt_s, r0, d1, raw_bytes[0 .. r0 * fspec.row_bytes]);
            try appendEntry(alloc, &hdr, &payload_all, false, "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", dt_s, r1, d1, raw_bytes[r0 * fspec.row_bytes ..]);
        }
        try hdr.append(alloc, '}');
        while ((hdr.items.len % 8) != 0) try hdr.append(alloc, ' ');

        var st_file: std.ArrayList(u8) = .empty;
        defer st_file.deinit(alloc);
        var hlen: [8]u8 = undefined;
        std.mem.writeInt(u64, &hlen, hdr.items.len, .little);
        try st_file.appendSlice(alloc, &hlen);
        try st_file.appendSlice(alloc, hdr.items);
        try st_file.appendSlice(alloc, payload_all.items);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st_file.items });

        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);
        var idx = try qwen4.checkpoint_loader.indexCheckpointDir(alloc, dir_path);
        defer idx.deinit();

        // 1. Resident GPU load + encodePleGatherHost
        var tbl_arena = try ctx.createArena(4 * 1024 * 1024);
        defer tbl_arena.deinit();
        const loaded = (try qwen4.metal_weights.loadWrappedPleTableAnyWithFormat(&tbl_arena, &idx, "model.layers.1", fspec.decl, null)).?;
        try std.testing.expectEqual(fspec.mw_fmt, loaded.format);

        const ps = params_t.hostSlice(i64).?;
        @memset(ps, 0);
        ps[0] = M;
        ps[1] = N_HEADS;
        ps[2] = HPN;
        ps[3] = NGRAM_SZ;
        ps[4] = eos;
        ps[5] = DIM;
        ps[6] = @intCast(loaded.row_bytes);
        ps[7] = @intFromEnum(fspec.gpu_fmt);
        for (0..NGRAM_SZ) |k| ps[8 + k] = nh.multipliers[k];
        for (0..N_HEADS) |h| {
            ps[16 + h] = nh.vocab[h];
            ps[48 + h] = nh.offsets[h];
        }
        @memset(out_gpu_t.hostSlice(u16).?, 0xDEAD);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
            .table = loaded.table,
            .toks = toks_t,
            .params_i64 = params_t,
            .out = out_gpu_t,
        }, .{ .total_tokens = M, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .format = fspec.gpu_fmt });
        enc.end();
        _ = try cb.commitAndWait();

        // 2. Cached OS-page-cache PleDiskTable (sync linear + sync windows + async lookahead)
        const pd = try qwen4.ple_storage.PleDiskTable.createForFormat(alloc, &idx, "model.layers.1", 4, fspec.decl);
        defer pd.destroy();

        try pd.gatherLinear(&nh, prev_ctx, &tokens, DIM, out_disk_lin);
        try pd.gatherWindows(&nh, toks_s[0 .. M * NGRAM_SZ], M, DIM, out_disk_win);
        pd.submitGatherLinearAsync(&nh, prev_ctx, &tokens, DIM, out_disk_async);
        try pd.waitGatherAsync();

        const gpu_s = out_gpu_t.hostSlice(u16).?;
        const diff_lin = countDiffU16(gpu_s, out_disk_lin);
        const diff_win = countDiffU16(gpu_s, out_disk_win);
        const diff_async = countDiffU16(gpu_s, out_disk_async);
        std.debug.print("[qwen4 #53 0-ULP] PleDiskTable vs GPU encodePleGatherHost ({s}): diff_lin={d} diff_win={d} diff_async={d}\n", .{
            @tagName(fspec.mw_fmt), diff_lin, diff_win, diff_async,
        });
        try std.testing.expectEqual(@as(usize, 0), diff_lin);
        try std.testing.expectEqual(@as(usize, 0), diff_win);
        try std.testing.expectEqual(@as(usize, 0), diff_async);
    }
}

fn pleE2eNgramHash(cfg: qwen4.config.Config) !qwen4.ple_hash.NgramHash {
    return qwen4.ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );
}

test "qwen4 #61 GPU E2E: cached PLE rows survive the layers before the PLE layer (1 row to several 18432-row chunks, cache smaller than the prompt's rows)" {
    var probe_ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    // The served geometry: the sparse attention of a long prompt refuses a smaller one.
    const CHUNK: u32 = 18432;
    const CONTEXT: u32 = 2 * CHUNK + 4096;
    const VOCAB: usize = 512;
    const NGRAM_BASE: u32 = 4000;
    const n_rows = (try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, NGRAM_BASE, 512, 10007, 0, 248044)).total_rows;
    const cfg_json = try writeVerifyReadyNLayerMtpPack(alloc, io, dir_path, VOCAB, 2, true, 0x61, .{
        .ngram_vocab_size_base = NGRAM_BASE,
        .table_rows = @intCast(n_rows),
    });
    defer alloc.free(cfg_json);
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
    var nh = try pleE2eNgramHash(cfg);
    try std.testing.expectEqual(n_rows, nh.total_rows);

    const prompt = try alloc.alloc(u32, 2 * CHUNK + 1);
    defer alloc.free(prompt);
    for (prompt, 0..) |*tk, i| tk.* = @intCast(splitmix64(0x61 +% @as(u64, i)) % 500);

    // The last token of a prompt runs alone, so these are 1, 64, 600, 18432 and 2 x 18432 rows + 1.
    const LENS = [_]usize{ 2, 65, 601, CHUNK + 1, 2 * CHUNK + 1 };
    const Exec = qwen4.metal_executor.MetalExecutor;
    const Logits = [VOCAB]u32;
    const run = struct {
        fn logits(exec: *const Exec) Logits {
            return @as(*const Logits, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?))).*;
        }

        /// Logits after the prefill and after one decode token.
        fn promptLogits(exec: *Exec, tokens: []const u32, hash: *const qwen4.ple_hash.NgramHash) ![2]Logits {
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            exec.resetSlotState(0);
            _ = try exec.runForwardStep(0, tokens, .prefill, true, hash, &tel);
            const first = logits(exec);
            _ = try exec.runForwardStep(0, &.{42}, .decode_batch, true, hash, &tel);
            return .{ first, logits(exec) };
        }

        /// One full chunk with the rows of `chunk_hash`, then one token with the right rows.
        fn chunkThenToken(exec: *Exec, tokens: []const u32, chunk_hash: *const qwen4.ple_hash.NgramHash, hash: *const qwen4.ple_hash.NgramHash) !Logits {
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            exec.resetSlotState(0);
            _ = try exec.runForwardStep(0, tokens, .prefill, true, chunk_hash, &tel);
            _ = try exec.runForwardStep(0, &.{42}, .decode_batch, true, hash, &tel);
            return logits(exec);
        }

        /// Logits of every row of a prompt, as `prompt_logits_dump` writes them.
        fn allRows(exec: *Exec, tokens: []const u32, hash: *const qwen4.ple_hash.NgramHash, out: []Logits) !void {
            const Sink = struct {
                fn onRows(raw: *anyopaque, first: usize, n: usize, rows: []const f32) anyerror!void {
                    const dst: *[]Logits = @ptrCast(@alignCast(raw));
                    for (dst.*[first..][0..n], 0..) |*d, i| {
                        for (d, rows[i * VOCAB ..][0..VOCAB]) |*bits, v| bits.* = @bitCast(v);
                    }
                }
            };
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            var dst = out;
            exec.resetSlotState(0);
            _ = try exec.runPrefillAllLogits(0, tokens, hash, &tel, .{ .ctx = @ptrCast(&dst), .on_rows = Sink.onRows });
        }

        fn differing(a: *const Logits, b: *const Logits) usize {
            var n: usize = 0;
            for (a, b) |x, y| n += @intFromBool(x != y);
            return n;
        }
    };

    // One executor at a time: the scratch of a full chunk is several GiB.
    var want: [LENS.len][2]Logits = undefined;
    var want_rows: [65]Logits = undefined;
    {
        var exec = try Exec.initWithOptions(alloc, dir_path, cfg, .hint8, .resident, null, CONTEXT, CHUNK, .bf16, true, 1, 0, &nh, null, null, null);
        defer exec.deinit();
        try std.testing.expect(!exec.usesCachedPle());
        for (LENS, &want) |len, *w| {
            w.* = try run.promptLogits(&exec, prompt[0..len], &nh);
            for (w) |*row| {
                for (row) |bits| try std.testing.expect(std.math.isFinite(@as(f32, @bitCast(bits))));
            }
        }

        try run.allRows(&exec, prompt[0..want_rows.len], &nh, &want_rows);

        // Control: wrong rows in the chunk alone must change the logits, or this test sees nothing.
        const wrong_rows = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, NGRAM_BASE, 512, 4242, 0, nh.eos);
        const right = try run.chunkThenToken(&exec, prompt[0..CHUNK], &nh, &nh);
        const bad = try run.chunkThenToken(&exec, prompt[0..CHUNK], &wrong_rows, &nh);
        const seen = run.differing(&right, &bad);
        std.debug.print("[qwen4 #61] control, wrong rows in one chunk: {d} of {d} logits differ\n", .{ seen, VOCAB });
        try std.testing.expect(seen > 0);
    }

    var exec = try Exec.initWithOptions(alloc, dir_path, cfg, .hint8, .cached, 1, CONTEXT, CHUNK, .bf16, true, 1, 0, &nh, null, null, null);
    defer exec.deinit();
    try std.testing.expect(exec.usesCachedPle());
    var wrong: usize = 0;
    for (LENS, &want) |len, *w| {
        const evictions_before = exec.pleCacheStats().evictions;
        // Keep going after a wrong length, so that one run shows all of them.
        const got = run.promptLogits(&exec, prompt[0..len], &nh) catch |err| {
            std.debug.print("[qwen4 #61] prompt={d}: cached failed: {s}\n", .{ len, @errorName(err) });
            wrong += 1;
            continue;
        };
        for ([_][]const u8{ "prefill", "decode" }, w, &got) |what, *r, *c| {
            const n = run.differing(r, c);
            var nonfinite: usize = 0;
            for (c) |bits| nonfinite += @intFromBool(!std.math.isFinite(@as(f32, @bitCast(bits))));
            if (n != 0) wrong += 1;
            std.debug.print("[qwen4 #61] prompt={d} {s}: {d} of {d} logits differ, {d} not finite\n", .{ len, what, n, VOCAB, nonfinite });
        }
        // A full chunk needs more rows than the 1 MiB cache holds.
        if (len > CHUNK) try std.testing.expect(exec.pleCacheStats().evictions > evictions_before);
    }

    var got_rows: [want_rows.len]Logits = undefined;
    try run.allRows(&exec, prompt[0..got_rows.len], &nh, &got_rows);
    var bad_rows: usize = 0;
    for (&want_rows, &got_rows) |*r, *c| bad_rows += @intFromBool(run.differing(r, c) != 0);
    std.debug.print("[qwen4 #61] all-rows prefill (prompt_logits_dump): {d} of {d} rows differ\n", .{ bad_rows, got_rows.len });
    try std.testing.expectEqual(@as(usize, 0), bad_rows);
    try std.testing.expectEqual(@as(usize, 0), wrong);

    // A caller that brings no rows is refused. Without that, the step would silently skip the PLE.
    exec.resetSlotState(0);
    try exec.scratch_arena.reset();
    try std.testing.expectError(error.PleRowsMissing, qwen4.routes.forward_dataflow.prepareForwardStep(
        exec.ctx.dev,
        &exec.scratch_arena,
        &exec.weights,
        exec.cfg,
        .hint8,
        .prefill,
        prompt[0..2],
        null,
        &exec.slot_states[0],
        true,
        null,
        &nh,
    ));
}

test "qwen4 prefill chunk GPU E2E: open takes the chunk of the load plan, and 512 against one large chunk on a prompt over 2051 tokens" {
    var probe_ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const route = qwen4.route;
    const vt_mod = qwen4.vtable;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const CONTEXT: u32 = 8192;
    const VOCAB: usize = 512;
    const NGRAM_BASE: u32 = 4000;
    const n_rows = (try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, NGRAM_BASE, 512, 10007, 0, 248044)).total_rows;
    const cfg_json = try writeVerifyReadyNLayerMtpPack(alloc, io, dir_path, VOCAB, 2, true, 0x62, .{
        .ngram_vocab_size_base = NGRAM_BASE,
        .table_rows = @intCast(n_rows),
    });
    defer alloc.free(cfg_json);

    // 1. `open` runs with the chunk that `load_bytes` counted: at the limit of 4096, and one byte below.
    {
        const NoopHost = struct {
            fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
            fn wake(_: *anyopaque) callconv(.c) void {}
        };
        var host_ctx: u8 = 0;
        const host: vt_mod.Host = .{ .ctx = @ptrCast(&host_ctx), .log = NoopHost.log, .wake = NoopHost.wake };
        const vt = vt_mod.loadVtableV3();
        var o: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(dir_path),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = CONTEXT,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"ple_mode\":\"resident\",\"prefill_chunk\":4096}"),
            .host = &host,
        };
        var set_bytes: u64 = 0;
        try std.testing.expect(vt.load_bytes.?(&o, &set_bytes).isOk());
        const limit = set_bytes + route.PREFILL_CHUNK_RESERVE_BYTES;
        for ([_]struct { budget: u64, chunk: u32 }{
            .{ .budget = limit, .chunk = 4096 },
            .{ .budget = limit - 1, .chunk = 2048 },
        }) |tc| {
            o.memory_budget = tc.budget;
            o.options_json = vt_mod.Str.of("{\"ple_mode\":\"resident\",\"prefill_chunk\":0}");
            var info: vt_mod.QsModelInfo = .{};
            var verdict: vt_mod.Verdict = .{};
            const h = vt.open.?(&o, &info, &verdict) orelse return error.TestUnexpectedResult;
            defer vt.close.?(h);
            try std.testing.expectEqual(tc.chunk, info.prefill_chunk_size);
            var picked_bytes: u64 = 0;
            try std.testing.expect(vt.load_bytes.?(&o, &picked_bytes).isOk());
            if (tc.chunk == 4096) try std.testing.expectEqual(set_bytes, picked_bytes) else try std.testing.expect(picked_bytes < set_bytes);
        }
    }

    // 2. The same prompt in chunks of 512 and in one chunk:
    //    - Up to 2051 tokens every chunk uses dense attention (and PLE runs `PleGateNormConvAddV2` on
    //      both chunk 0 and continuation chunks >= 64 rows, #423). Above 2051 tokens, the first four
    //      chunks of 512 are dense, while the one large chunk is sparse.
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
    var nh = try pleE2eNgramHash(cfg);
    var prompt: [6001]u32 = undefined;
    for (&prompt, 0..) |*tk, i| tk.* = @intCast(splitmix64(0x62 +% @as(u64, i)) % 500);

    const Exec = qwen4.metal_executor.MetalExecutor;
    const Logits = [VOCAB]f32;
    var exec = try Exec.initWithOptions(alloc, dir_path, cfg, .hint8, .resident, null, CONTEXT, CONTEXT, .bf16, true, 1, 0, &nh, null, null, null);
    defer exec.deinit();
    const run = struct {
        fn promptLogits(ex: *Exec, chunk: u32, tokens: []const u32, hash: *const qwen4.ple_hash.NgramHash) !Logits {
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            ex.prefill_chunk = chunk;
            ex.resetSlotState(0);
            _ = try ex.runForwardStep(0, tokens, .prefill, true, hash, &tel);
            const out = @as(*const Logits, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?))).*;
            for (out) |v| try std.testing.expect(std.math.isFinite(v));
            return out;
        }
    };
    for ([_]usize{ 2001, 2101, 6001 }) |len| {
        const small = try run.promptLogits(&exec, route.DEFAULT_PREFILL_CHUNK, prompt[0..len], &nh);
        const large = try run.promptLogits(&exec, CONTEXT, prompt[0..len], &nh);
        // The same chunk gives the same bits, also after a prompt with another chunk.
        const small_again = try run.promptLogits(&exec, route.DEFAULT_PREFILL_CHUNK, prompt[0..len], &nh);
        const large_again = try run.promptLogits(&exec, CONTEXT, prompt[0..len], &nh);
        try std.testing.expectEqualSlices(u32, @ptrCast(&small), @ptrCast(&small_again));
        try std.testing.expectEqualSlices(u32, @ptrCast(&large), @ptrCast(&large_again));

        var differ: usize = 0;
        var max_diff: f32 = 0;
        var max_abs: f32 = 0;
        for (small, large) |s, l| {
            differ += @intFromBool(s != l);
            max_diff = @max(max_diff, @abs(s - l));
            max_abs = @max(max_abs, @abs(s));
        }
        std.debug.print("[qwen4 prefill chunk] prompt={d}, 512 against {d}: {d} of {d} logits differ, max difference {d:.4} (largest logit {d:.4}), top token {d} and {d}\n", .{
            len, CONTEXT, differ, VOCAB, max_diff, max_abs, argmaxF32Slice(&small), argmaxF32Slice(&large),
        });
    }
}

test "qwen4 #53 GPU E2E: MetalExecutor cached default vs resident is 0-ULP bit-exact across multi-chunk lookahead prefill + decode and fails closed on read error" {
    var probe_ctx = try qs.Context.init(std.testing.allocator);
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);
    const NGRAM_BASE: u32 = 64;
    const n_rows = (try qwen4.ple_hash.NgramHash.init(512, 3, 8, NGRAM_BASE, 512, 10007, 0, 248044)).total_rows;
    const cfg_json = try writeVerifyReadyNLayerMtpPack(alloc, io, dir_path, 512, 2, true, 0x53, .{
        .ngram_vocab_size_base = NGRAM_BASE,
        .table_rows = @intCast(n_rows),
    });
    defer alloc.free(cfg_json);
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
    var nh_cached = try pleE2eNgramHash(cfg);
    try std.testing.expectEqual(n_rows, nh_cached.total_rows);
    var nh_res = nh_cached;

    // `.cached` with the default hot-row cache, against `.cached` with `ple_cache_mb = 0` and `.resident`.
    var nh_nocache = nh_res;
    var exec_cached = try qwen4.metal_executor.MetalExecutor.initWithOptions(
        alloc, dir_path, cfg, .hint8, .cached, null, 256, 8, .bf16, true, 1, 0, &nh_cached, null, null, null,
    );
    defer exec_cached.deinit();
    var exec_nocache = try qwen4.metal_executor.MetalExecutor.initWithOptions(
        alloc, dir_path, cfg, .hint8, .cached, 0, 256, 8, .bf16, true, 1, 0, &nh_nocache, null, null, null,
    );
    defer exec_nocache.deinit();
    var exec_res = try qwen4.metal_executor.MetalExecutor.initWithOptions(
        alloc, dir_path, cfg, .hint8, .resident, null, 256, 8, .bf16, true, 1, 0, &nh_res, null, null, null,
    );
    defer exec_res.deinit();

    try std.testing.expectEqual(qwen4.ple_storage.PleMode.cached, exec_cached.ple_mode);
    try std.testing.expectEqual(qwen4.ple_storage.PleMode.cached, exec_nocache.ple_mode);
    try std.testing.expectEqual(qwen4.ple_storage.PleMode.resident, exec_res.ple_mode);
    try std.testing.expect(exec_cached.usesCachedPle());
    try std.testing.expect(exec_nocache.usesCachedPle());
    try std.testing.expect(!exec_res.usesCachedPle());
    try std.testing.expect(exec_cached.pleCacheBytes() > 0);
    try std.testing.expect(exec_cached.pleCacheBytes() <= exec_cached.ple_table_bytes);
    try std.testing.expectEqual(@as(u64, 0), exec_nocache.pleCacheBytes());
    try std.testing.expectEqual(@as(u64, 0), exec_res.pleCacheBytes());
    try std.testing.expect(exec_cached.weights.ple_table == null);
    try std.testing.expect(exec_res.weights.ple_table != null);
    try std.testing.expect(exec_cached.allocatedGpuArenaBytes() < exec_res.allocatedGpuArenaBytes());

    // A hash that reaches one row past the table is refused at open in both modes. The table is
    // padded to whole pages, and a padding row does not count.
    var nh_past = nh_res;
    const last_head = nh_past.n_heads - 1;
    nh_past.offsets[last_head] = @as(i64, @intCast(nh_res.total_rows)) - nh_past.vocab[last_head] + 1;
    for ([_]qwen4.ple_storage.PleModeOption{ .cached, .resident }) |mode| {
        try std.testing.expectError(error.InvalidPleHashOverride, qwen4.metal_executor.MetalExecutor.initWithOptions(
            alloc, dir_path, cfg, .hint8, mode, null, 256, 8, .bf16, true, 1, 0, &nh_past, null, null, null,
        ));
    }

    // 1. Phase 1A/1B split prefill (25 tokens with chunk=8 -> 3 Phase 1A chunks + Phase 1B tail token
    //    = 3 lookahead prefetches) followed by 3 decode steps -> 0-ULP bit-exact across cached, nocache, and resident!
    var prompt: [25]u32 = undefined;
    for (&prompt, 0..) |*tk, i| tk.* = @intCast((i * 19 + 7) % 500);
    var tel_c: qwen4.call_telemetry.CallTelemetry = .{};
    var tel_nc: qwen4.call_telemetry.CallTelemetry = .{};
    var tel_r: qwen4.call_telemetry.CallTelemetry = .{};
    exec_cached.resetSlotState(0);
    exec_nocache.resetSlotState(0);
    exec_res.resetSlotState(0);
    const hits_before_split = exec_cached.ple_prefetch_hits;
    _ = try exec_cached.runForwardStep(0, &prompt, .prefill, true, &nh_cached, &tel_c);
    _ = try exec_nocache.runForwardStep(0, &prompt, .prefill, true, &nh_nocache, &tel_nc);
    _ = try exec_res.runForwardStep(0, &prompt, .prefill, true, &nh_res, &tel_r);
    try std.testing.expectEqual(hits_before_split + 3, exec_cached.ple_prefetch_hits);

    const vocab: usize = cfg.vocab_size;
    const lc0 = @as([*]const u32, @ptrCast(@alignCast(exec_cached.logitsRowPtr(0, 0).?)))[0..vocab];
    const lnc0 = @as([*]const u32, @ptrCast(@alignCast(exec_nocache.logitsRowPtr(0, 0).?)))[0..vocab];
    const lr0 = @as([*]const u32, @ptrCast(@alignCast(exec_res.logitsRowPtr(0, 0).?)))[0..vocab];
    try std.testing.expectEqualSlices(u32, lr0, lc0);
    try std.testing.expectEqualSlices(u32, lr0, lnc0);

    for ([_]u32{ 42, 137, 299 }) |dtok| {
        const one = [_]u32{dtok};
        _ = try exec_cached.runForwardStep(0, &one, .decode_batch, true, &nh_cached, &tel_c);
        _ = try exec_nocache.runForwardStep(0, &one, .decode_batch, true, &nh_nocache, &tel_nc);
        _ = try exec_res.runForwardStep(0, &one, .decode_batch, true, &nh_res, &tel_r);
        const lcd = @as([*]const u32, @ptrCast(@alignCast(exec_cached.logitsRowPtr(0, 0).?)))[0..vocab];
        const lncd = @as([*]const u32, @ptrCast(@alignCast(exec_nocache.logitsRowPtr(0, 0).?)))[0..vocab];
        const lrd = @as([*]const u32, @ptrCast(@alignCast(exec_res.logitsRowPtr(0, 0).?)))[0..vocab];
        try std.testing.expectEqualSlices(u32, lrd, lcd);
        try std.testing.expectEqualSlices(u32, lrd, lncd);
    }

    // 2. B1 fail-closed & clean recovery: closing shard fd MUST return error.PleDiskReadFailed on uncached
    //    reads, and restoring the fd MUST recover cleanly on the very next decode step (0-ULP vs resident).
    {
        const pd_nc = exec_nocache.ple_disk.?;
        const saved_fd = pd_nc.store.shards[0].file.fd;
        pd_nc.store.shards[0].file.fd = -1;
        const fail_tok = [_]u32{77};
        try std.testing.expectError(
            error.PleDiskReadFailed,
            exec_nocache.runForwardStep(0, &fail_tok, .decode_batch, true, &nh_nocache, &tel_nc),
        );
        pd_nc.store.shards[0].file.fd = saved_fd;
        _ = try exec_nocache.runForwardStep(0, &fail_tok, .decode_batch, true, &nh_nocache, &tel_nc);
        _ = try exec_cached.runForwardStep(0, &fail_tok, .decode_batch, true, &nh_cached, &tel_c);
        _ = try exec_res.runForwardStep(0, &fail_tok, .decode_batch, true, &nh_res, &tel_r);
        const lcr = @as([*]const u32, @ptrCast(@alignCast(exec_cached.logitsRowPtr(0, 0).?)))[0..vocab];
        const lncr = @as([*]const u32, @ptrCast(@alignCast(exec_nocache.logitsRowPtr(0, 0).?)))[0..vocab];
        const lrr = @as([*]const u32, @ptrCast(@alignCast(exec_res.logitsRowPtr(0, 0).?)))[0..vocab];
        try std.testing.expectEqualSlices(u32, lrr, lcr);
        try std.testing.expectEqualSlices(u32, lrr, lncr);
    }

    // 3. T2 non-split multi-chunk `.prefill` loop (`emit_logits = false`, 24 tokens with chunk=8
    //    -> 3 chunks = 2 lookahead prefetches), followed by decode (`emit_logits = true`) -> 0-ULP + cache hits > 0!
    {
        const cache_hits_before = exec_cached.pleCacheStats().hits;
        exec_cached.resetSlotState(0);
        exec_nocache.resetSlotState(0);
        exec_res.resetSlotState(0);
        const hits_before_nonsplit = exec_cached.ple_prefetch_hits;
        _ = try exec_cached.runForwardStep(0, prompt[0..24], .prefill, false, &nh_cached, &tel_c);
        _ = try exec_nocache.runForwardStep(0, prompt[0..24], .prefill, false, &nh_nocache, &tel_nc);
        _ = try exec_res.runForwardStep(0, prompt[0..24], .prefill, false, &nh_res, &tel_r);
        try std.testing.expectEqual(hits_before_nonsplit + 2, exec_cached.ple_prefetch_hits);
        try std.testing.expect(exec_cached.pleCacheStats().hits > cache_hits_before);

        const tail_one = [_]u32{prompt[24]};
        _ = try exec_cached.runForwardStep(0, &tail_one, .decode_batch, true, &nh_cached, &tel_c);
        _ = try exec_nocache.runForwardStep(0, &tail_one, .decode_batch, true, &nh_nocache, &tel_nc);
        _ = try exec_res.runForwardStep(0, &tail_one, .decode_batch, true, &nh_res, &tel_r);
        const lcn = @as([*]const u32, @ptrCast(@alignCast(exec_cached.logitsRowPtr(0, 0).?)))[0..vocab];
        const lncn = @as([*]const u32, @ptrCast(@alignCast(exec_nocache.logitsRowPtr(0, 0).?)))[0..vocab];
        const lrn = @as([*]const u32, @ptrCast(@alignCast(exec_res.logitsRowPtr(0, 0).?)))[0..vocab];
        try std.testing.expectEqualSlices(u32, lrn, lcn);
        try std.testing.expectEqualSlices(u32, lrn, lncn);
    }

    // 4. Vtable startup banner + memory_stats + report_json expose `ple_cache_mb`, `ple_cache_bytes`, hits/misses.
    //    `ple_mode` auto gives resident without a budget, and cached with a budget one byte too small.
    {
        const DummyHost = struct {
            fn log(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
            fn wake(_: *anyopaque) callconv(.c) void {}
        };
        var dummy: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy), .log = DummyHost.log, .wake = DummyHost.wake };
        const vt = qwen4.vtable.loadVtableV3();
        var open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(dir_path),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 256,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":8,\"ple_cache_mb\":0}"),
            .host = &host,
        };
        var full_bytes: u64 = 0;
        try std.testing.expect(vt.load_bytes.?(&open_req, &full_bytes).isOk());
        for ([_]struct { budget: u64, text: []const u8 }{
            .{ .budget = 0, .text = " ple_mode=resident " },
            .{ .budget = full_bytes, .text = " ple_mode=resident " },
            .{ .budget = full_bytes - 1, .text = " ple_mode=cached " },
        }) |c| {
            open_req.memory_budget = c.budget;
            var info: qwen4.vtable.QsModelInfo = .{};
            var ov: qwen4.vtable.Verdict = .{};
            var lb: u64 = 0;
            try std.testing.expect(vt.load_bytes.?(&open_req, &lb).isOk());
            const h = vt.open.?(&open_req, &info, &ov) orelse return error.TestUnexpectedResult;
            defer vt.close.?(h);
            try std.testing.expect(std.mem.indexOf(u8, info.startupSlice(), c.text) != null);
            try std.testing.expectEqual(lb, qwen4.vtable.allocatedLoadBytesForTest(h).?);
        }
        open_req.memory_budget = 0;
        open_req.options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"cached\"}");
        var info_c: qwen4.vtable.QsModelInfo = .{};
        var ov_c: qwen4.vtable.Verdict = .{};
        var lb_c: u64 = 0;
        try std.testing.expect(vt.load_bytes.?(&open_req, &lb_c).isOk());
        const h_c = vt.open.?(&open_req, &info_c, &ov_c) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h_c);
        try std.testing.expect(ov_c.isOk());
        try std.testing.expectEqual(lb_c, qwen4.vtable.allocatedLoadBytesForTest(h_c).?);
        try std.testing.expect(std.mem.indexOf(u8, info_c.startupSlice(), "ple_cache_mb=") != null);

        open_req.options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"cached\",\"ple_cache_mb\":0}");
        var lb_0: u64 = 0;
        try std.testing.expect(vt.load_bytes.?(&open_req, &lb_0).isOk());
        var info_0: qwen4.vtable.QsModelInfo = .{};
        var ov_0: qwen4.vtable.Verdict = .{};
        const h_0 = vt.open.?(&open_req, &info_0, &ov_0) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h_0);
        try std.testing.expect(ov_0.isOk());
        try std.testing.expectEqual(lb_0, qwen4.vtable.allocatedLoadBytesForTest(h_0).?);
        try std.testing.expect(std.mem.indexOf(u8, info_0.startupSlice(), "ple_cache_mb=0.0") != null);

        var mem_c: qwen4.vtable.Memory = .{};
        var mem_0: qwen4.vtable.Memory = .{};
        vt.memory_stats.?(h_c, &mem_c);
        vt.memory_stats.?(h_0, &mem_0);
        const ple_c_bytes = qwen4.vtable.pleCacheStats(h_c).allocated_bytes;
        try std.testing.expect(ple_c_bytes > 0);
        try std.testing.expectEqual(@as(u64, 0), qwen4.vtable.pleCacheStats(h_0).allocated_bytes);
        try std.testing.expectEqual(mem_0.active + ple_c_bytes, mem_c.active);
        try std.testing.expectEqual(mem_0.peak + ple_c_bytes, mem_c.peak);
        // `load_bytes`, `memory_stats` and the memory that is really reserved are one number (#176).
        try std.testing.expectEqual(lb_c, mem_c.active + mem_c.cache);
        try std.testing.expectEqual(lb_0, mem_0.active + mem_0.cache);

        var jbuf: [1024]u8 = undefined;
        const pn = vt.report_json.?(h_c, .props, &jbuf, jbuf.len);
        try std.testing.expect(std.mem.indexOf(u8, jbuf[0..pn], "\"ple_cache_bytes\":") != null);
        const mn = vt.report_json.?(h_c, .metrics, &jbuf, jbuf.len);
        try std.testing.expect(std.mem.indexOf(u8, jbuf[0..mn], "\"ple_cache_hits\":") != null);
        try std.testing.expect(std.mem.indexOf(u8, jbuf[0..mn], "\"ple_cache_misses\":") != null);
    }
    std.debug.print("[qwen4 #53 GPU E2E] PASS: cached(CLOCK) vs cached(0MB) vs resident 0-ULP bit-exact (split+non-split lookahead prefill, decode, fail-closed + B1 recovery, vtable memory/report)\n", .{});
}

test "gpu parity: gdn_prep_ple_nan — GDN DecayBetaLinear apd>88.7 stays finite and preserves GDN state" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const M: u32 = 16; // 13 <= M <= 63 served HINT8 prefill linear-decay regime
    const HK: u32 = 16;
    const HV: u32 = 32;
    const DK: u32 = 128;

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const ab = try arena.allocTensor(&.{ M, 64 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{HV}, .float32);
    const dt_bias = try arena.allocTensor(&.{HV}, .bfloat16);
    const g_out = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const beta_out = try arena.allocTensor(&.{ 1, M, HV }, .float32);

    // Real-range model weights: a_log in [-4, 1], dt_bias in [-2, 5].
    const a_log_s = a_log.hostSlice(f32).?;
    const dt_s = dt_bias.hostSlice(u16).?;
    for (0..HV) |h| {
        a_log_s[h] = if (h < 16) -4.0 else -1.0 + 0.1 * @as(f32, @floatFromInt(h - 16));
        dt_s[h] = qs.f32ToBf16(if (h < 16) 5.0 else -2.0 + 0.4 * @as(f32, @floatFromInt(h - 16)));
    }

    const ab_s = ab.hostSlice(u16).?;
    var prng = std.Random.DefaultPrng.init(0x0066_6d01);
    const rnd = prng.random();
    for (0..M) |m| {
        for (0..HV) |h| {
            // Normal range rows 0..11: a in [-4, 4] -> apd in [-6, 9]
            ab_s[m * 64 + h] = qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 4.0);
            ab_s[m * 64 + 32 + h] = qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 3.0);
        }
    }
    // Row 12: moderate-high apd in (20, 88) — valid finite softplus regime.
    for (0..HV) |h| {
        ab_s[12 * 64 + h] = qs.f32ToBf16(25.0 + @as(f32, @floatFromInt(h)) * 1.5);
    }
    // Row 13: overflow-triggering finite BF16 inputs where a + dt_bias > 88.723f (including exact apd = 95.0f).
    // With a_log[0..15] = -4.0 (exp(-4) ~= 0.018316), exp(-exp(-4) * 95) ~= 0.1755 (strictly finite in (0, 1)).
    const high_a = [_]f32{ 90.0, 84.5, 95.0, 120.0, 200.0, 500.0, 1000.0, 10000.0 };
    for (0..HV) |h| {
        ab_s[13 * 64 + h] = qs.f32ToBf16(high_a[h % high_a.len]);
    }
    // Row 14: explicit NaN in `a` on head 0 must propagate as NaN (not swallowed).
    ab_s[14 * 64 + 0] = 0x7FC0;

    @memset(g_out.hostSlice(u32).?, 0x7FC0_DEAD);
    @memset(beta_out.hostSlice(u32).?, 0x7FC0_DEAD);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    _ = try qwen4_model.dispatch.encodeGdnDecayBetaLinear(ctx.dev, &ctx.pipelines, &enc, .{
        .a_in = ab,
        .b_in = ab,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .g_out = g_out,
        .beta_out = beta_out,
        .m_rows = M,
        .hv = HV,
        .a_stride = 64,
        .b_stride = 64,
        .b_off = 32,
    });
    enc.end();
    _ = try cb.commitAndWait();

    const g_s = g_out.hostSlice(f32).?;
    // Row 12 (20 < apd < 88) & Row 13 (apd > 88.723, incl. apd == 95.0f): every decay must be finite in [0, 1].
    for ([_]usize{ 12, 13 }) |m| {
        for (0..HV) |h| {
            const g_val = g_s[m * HV + h];
            try std.testing.expect(std.math.isFinite(g_val));
            try std.testing.expect(g_val >= 0.0 and g_val <= 1.0);
        }
    }
    // Exact check for head 0, row 13: a = 90.0, dt_bias = 5.0 -> apd = 95.0, a_log = -4.0.
    const ref_g_95: f32 = @exp(-(@exp(@as(f32, -4.0)) * 95.0));
    const got_g_95: f32 = g_s[13 * HV + 0];
    try std.testing.expect(@abs(got_g_95 - ref_g_95) <= 1e-6);

    // Row 14, head 0: NaN input propagates as NaN.
    try std.testing.expect(std.math.isNan(g_s[14 * HV + 0]));

    // End-to-end GDN recurrence (`encodeGdnStock`) across rows 0..13 (M=14, includes row 13 apd=95.0f):
    // state and outputs must stay completely finite (no NaN poisoning of the 32 recurrent state tiles).
    const m_run: u32 = 14;
    const q_t = try arena.allocTensor(&.{ 1, m_run, HK, DK }, .bfloat16);
    const k_t = try arena.allocTensor(&.{ 1, m_run, HK, DK }, .bfloat16);
    const v_t = try arena.allocTensor(&.{ 1, m_run, HV, DK }, .bfloat16);
    const y_t = try arena.allocTensor(&.{ 1, m_run, HV, DK }, .bfloat16);
    const st_t = try arena.allocTensor(&.{ 1, HV, DK, DK }, .float32);
    const g_14 = try arena.allocTensor(&.{ 1, m_run, HV }, .float32);
    const beta_14 = try arena.allocTensor(&.{ 1, m_run, HV }, .float32);
    for (q_t.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 0.1);
    for (k_t.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 0.1);
    for (v_t.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 0.5);
    for (st_t.hostSlice(f32).?) |*x| x.* = (rnd.float(f32) * 2.0 - 1.0) * 0.25;
    @memcpy(g_14.hostSlice(f32).?, g_s[0 .. m_run * HV]);
    @memcpy(beta_14.hostSlice(f32).?, beta_out.hostSlice(f32).?[0 .. m_run * HV]);

    var cb2 = try ctx.beginCommandBuffer(false);
    defer cb2.release();
    var enc2 = try cb2.beginComputeConcurrent();
    _ = try qwen4_model.dispatch.encodeGdnStock(ctx.dev, &ctx.pipelines, &enc2, .{
        .q_in = q_t,
        .k_in = k_t,
        .v_in = v_t,
        .g_in = g_14,
        .beta_in = beta_14,
        .state_io = st_t,
        .y_out = y_t,
        .m_rows = m_run,
        .hk = HK,
        .hv = HV,
    });
    enc2.end();
    _ = try cb2.commitAndWait();

    for (y_t.hostSlice(u16).?) |bits| {
        try std.testing.expect(std.math.isFinite(qs.bf16ToF32(bits)));
    }
    for (st_t.hostSlice(f32).?) |v| {
        try std.testing.expect(std.math.isFinite(v));
    }
    std.debug.print("[qwen4 issue66 GDN DecayBetaLinear apd>88.7] PASS: g(apd=95)={d:.6} (ref={d:.6}), 0 NaNs across 32x128x128 state\n", .{ got_g_95, ref_g_95 });
}

test "gpu parity: gdn_prep_ple_nan — PleGateSigCore propagates NaN and stays 0-ULP on finite inputs" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    const n: usize = 260;
    const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, 2048.0));
    const gate_sum = try arena.allocTensor(&.{@intCast(n)}, .bfloat16);
    const g_sig_out = try arena.allocTensor(&.{@intCast(n)}, .bfloat16);

    const in_u16 = gate_sum.hostSlice(u16).?;
    for (0..254) |i| {
        const v: f32 = if (i == 0)
            0.0
        else if (i == 1)
            -0.0
        else if (i == 2)
            -1e-7
        else if (i == 3)
            1e-7
        else
            (@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 128)) * 4.25);
        in_u16[i] = qs.f32ToBf16(v);
    }
    in_u16[254] = 0x7F80; // +INF
    in_u16[255] = 0xFF80; // -INF
    in_u16[256] = 0x7FC0; // +qNaN
    in_u16[257] = 0xFFC0; // -qNaN
    in_u16[258] = 0x7F81; // +sNaN
    in_u16[259] = 0x7FFF; // +qNaN max payload
    @memset(g_sig_out.hostSlice(u16).?, 0xDEAD);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginCompute();
    _ = try qwen4_model.dispatch.encodePleGateSig(ctx.dev, &ctx.pipelines, &enc, .{
        .gate_sum = gate_sum,
        .g_sig_out = g_sig_out,
        .inv_sqrt_h = inv_sqrt_h,
    });
    enc.end();
    _ = try cb.commitAndWait();

    const out_u16 = g_sig_out.hostSlice(u16).?;
    const g_floor = qs.bf16ToF32(qs.f32ToBf16(1e-6));
    for (0..254) |i| {
        const g_sc = qs.bf16ToF32(qs.f32ToBf16(qs.bf16ToF32(in_u16[i]) * inv_sqrt_h));
        const g_max = @max(@abs(g_sc), g_floor);
        const g_sqrt = qs.bf16ToF32(qs.f32ToBf16(@sqrt(g_max)));
        const g_sign: f32 = if (g_sc > 0.0) 1.0 else if (g_sc < 0.0) -1.0 else 0.0;
        const g_signed = qs.bf16ToF32(qs.f32ToBf16(g_sqrt * g_sign));
        // Exact MLX Metal `Sigmoid<bfloat>` step-by-step BF16 rounding (Rule F8).
        const ex_bf = qs.bf16ToF32(qs.f32ToBf16(@exp(@abs(g_signed))));
        const den_bf = qs.bf16ToF32(qs.f32ToBf16(1.0 + ex_bf));
        const y_u16 = qs.f32ToBf16(1.0 / den_bf);
        const expected = if (g_signed < 0.0) y_u16 else qs.f32ToBf16(1.0 - qs.bf16ToF32(y_u16));
        try std.testing.expectEqual(expected, out_u16[i]);
    }
    try std.testing.expectEqual(qs.f32ToBf16(1.0), out_u16[254]);
    try std.testing.expectEqual(qs.f32ToBf16(0.0), out_u16[255]);
    for (256..260) |i| {
        try std.testing.expect(std.math.isNan(qs.bf16ToF32(out_u16[i])));
    }

    // Also check NaN inv_sqrt_h on finite gate_sum propagates NaN (never swallowed to 0.5).
    const gate_one = try arena.allocTensor(&.{1}, .bfloat16);
    const out_one = try arena.allocTensor(&.{1}, .bfloat16);
    gate_one.hostSlice(u16).?[0] = qs.f32ToBf16(1.5);
    out_one.hostSlice(u16).?[0] = 0x3F00;
    var cb2 = try ctx.beginCommandBuffer(false);
    defer cb2.release();
    var enc2 = try cb2.beginCompute();
    _ = try qwen4_model.dispatch.encodePleGateSig(ctx.dev, &ctx.pipelines, &enc2, .{
        .gate_sum = gate_one,
        .g_sig_out = out_one,
        .inv_sqrt_h = std.math.nan(f32),
    });
    enc2.end();
    _ = try cb2.commitAndWait();
    try std.testing.expect(std.math.isNan(qs.bf16ToF32(out_one.hostSlice(u16).?[0])));
    std.debug.print("[qwen4 issue66 PleGateSigCore NaN propagation] PASS: 254/254 finite 0-ULP, +/-INF exact, 5/5 NaN propagated\n", .{});
}

test "gpu parity: #72 encodeGpuWriteTouchPages touches 1 word per 16 KiB page with zero interior overwrite" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const num_pages: usize = 5;
    var arena = try ctx.createArena(num_pages * 16384 + 65536);
    defer arena.deinit();

    const buf = try arena.allocTensor(&.{@intCast(num_pages * 4096)}, .uint32);
    const words = buf.hostSlice(u32).?;
    const SENTINEL: u32 = 0xDEAD_BEEF;
    @memset(words, SENTINEL);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginCompute();
    _ = try qwen4_model.dispatch.encodeGpuWriteTouchPages(ctx.dev, &ctx.pipelines, &enc, .{
        .dst_u32 = buf,
        .num_pages = @intCast(num_pages),
    });
    enc.end();
    _ = try cb.commitAndWait();

    for (0..num_pages) |p| {
        const base = p * 4096;
        try std.testing.expectEqual(@as(u32, 0), words[base]);
        try std.testing.expectEqual(SENTINEL, words[base + 1]);
        try std.testing.expectEqual(SENTINEL, words[base + 2048]);
        try std.testing.expectEqual(SENTINEL, words[base + 4095]);
    }
    std.debug.print("[qwen4 #72 GpuWriteTouchPages] PASS: {d} 16KiB pages write-touched at stride 4096 u32, interior untouched\n", .{num_pages});
}

test "gpu parity: #72 writeTouchTensorPages unaligned non-page-multiple view touches only view head + aligned page heads" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const total_words: usize = 6 * 4096; // 6 x 16 KiB pages (98,304 bytes)
    var arena = try ctx.createArena(total_words * 4 + 65536);
    defer arena.deinit();

    const backing = try arena.allocTensor(&.{@intCast(total_words)}, .uint32);
    try std.testing.expectEqual(@as(u64, 0), backing.byteOffset());
    const words = backing.hostSlice(u32).?;
    const SENTINEL: u32 = 0xDEAD_BEEF;
    @memset(words, SENTINEL);

    // Start at a 256-byte-aligned, non-16KiB-aligned offset (word 64) with a non-page-multiple
    // length spanning partial page 0, full pages 1 & 2, and partial page 3:
    //   byte range [256 .. 50432), words [64 .. 12608).
    // Expected zeroed words: view head (64) and aligned 16 KiB page heads inside view (4096, 8192, 12288).
    const view_start_bytes: usize = 256;
    const view_len_bytes: usize = 3 * 16384 + 1024;
    const view_start_word: usize = view_start_bytes / 4;
    const view_len_words: usize = view_len_bytes / 4;
    const adv = try backing.advanceBytes(view_start_bytes);
    var view = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{@intCast(view_len_words)}, .uint32);
    view.owner = backing.owner;

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginComputeConcurrent();
    try qwen4.metal_executor.writeTouchTensorPages(ctx.dev, &ctx.pipelines, &enc, view);
    enc.end();
    _ = try cb.commitAndWait();

    for (0..total_words) |i| {
        const expect_zero = (i == view_start_word) or (i == 4096) or (i == 8192) or (i == 12288);
        const want: u32 = if (expect_zero) 0 else SENTINEL;
        try std.testing.expectEqual(want, words[i]);
    }
    std.debug.print("[qwen4 #72 writeTouchTensorPages] PASS: unaligned 256B view touched exact 4 words (64, 4096, 8192, 12288), all other {d} words untouched\n", .{total_words - 4});
}

test "qwen4 #18 GPU parity: TopKFiniteF32 k=1 (V=248320 ties, suppress, suppressed-NaN/Inf) & plain greedy E2E vs logprobs CPU path" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // Part A: Direct TopKFiniteF32(k=1) at served vocab V=248,320 against CPU buildFilteredRowDistWithMasks.
    {
        const vocab: usize = 248320;
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();

        const logits = try arena.allocTensor(&.{ 1, @as(i32, @intCast(vocab)) }, .float32);
        const part_val = try arena.allocTensor(&.{ 1, 64 }, .float32);
        const part_idx = try arena.allocTensor(&.{ 1, 64 }, .int32);
        const out_val = try arena.allocTensor(&.{ 1, 1 }, .float32);
        const out_idx = try arena.allocTensor(&.{ 1, 1 }, .int32);
        const nf_flag = try arena.allocTensor(&.{1}, .uint32);
        const mask_gpu = try arena.allocTensor(&.{@as(i32, @intCast(vocab))}, .uint8);

        const lp = logits.hostSlice(f32).?;
        const mp = mask_gpu.hostSlice(u8).?;
        const mask_bool = try alloc.alloc(bool, vocab);
        defer alloc.free(mask_bool);

        var scratch: qwen4.engine_entry.Qwen4EngineRuntime.SamplerScratch = .{};
        defer scratch.deinit(alloc);
        const greedy_cfg: qwen4.engine_entry.Sampling = .{ .temperature = 0.0 };

        const runOne = struct {
            fn call(
                c: *qs.Context,
                lt: qs.Tensor,
                pv: qs.Tensor,
                pi: qs.Tensor,
                ov: qs.Tensor,
                oi: qs.Tensor,
                nf: qs.Tensor,
                mg: ?qs.Tensor,
            ) !void {
                nf.hostSlice(u32).?[0] = 0;
                ov.hostSlice(f32).?[0] = -999.0;
                oi.hostSlice(i32).?[0] = -777;
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginComputeConcurrent();
                _ = try qwen4_model.dispatch.encodeTopKFiniteF32(c.dev, &c.pipelines, &enc, .{
                    .logits = lt,
                    .part_val = pv,
                    .part_idx = pi,
                    .out_val = ov,
                    .out_idx = oi,
                    .nonfinite_flag = nf,
                    .k_req = 1,
                    .suppress_mask = mg,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.call;

        // 1. All-negative logits + exact ties across multiple blocks and within the same warp -> lowest index wins.
        for (0..vocab) |i| {
            lp[i] = -50.0 - @as(f32, @floatFromInt(i % 97)) * 0.125;
            mp[i] = 0;
            mask_bool[i] = false;
        }
        const tie_lo: usize = 33001; // block 128 -> block_x=0, simdgroup 7 (33001 % 256 = 233)
        const tie_warp: usize = 33009; // same block & simdgroup 7 as tie_lo
        const tie_hi: usize = 240123; // different block
        lp[tie_lo] = -1.25;
        lp[tie_warp] = -1.25;
        lp[tie_hi] = -1.25;
        try runOne(&ctx, logits, part_val, part_idx, out_val, out_idx, nf_flag, null);
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        var rng_a = std.Random.DefaultPrng.init(1);
        var rng_b = std.Random.DefaultPrng.init(1);
        const cpu_tie = qwen4.engine_entry.Qwen4EngineRuntime.sampleNextTokenSliceWithMasks(alloc, &scratch, lp, greedy_cfg, .{}, &rng_a);
        const gpu_tie = qwen4.engine_entry.Qwen4EngineRuntime.sampleNextTokenTopKWithMasks(alloc, &scratch, out_val.hostSlice(f32).?, out_idx.hostSlice(i32).?, greedy_cfg, .{}, &rng_b);
        try std.testing.expectEqual(@as(u32, @intCast(tie_lo)), cpu_tie);
        try std.testing.expectEqual(cpu_tie, gpu_tie);
        try std.testing.expectEqual(@as(f32, -1.25), out_val.hostSlice(f32).?[0]);

        // 2. Suppress the two lowest tie winners -> third tied token wins identically to CPU.
        mp[tie_lo] = 1;
        mask_bool[tie_lo] = true;
        mp[tie_warp] = 1;
        mask_bool[tie_warp] = true;
        try runOne(&ctx, logits, part_val, part_idx, out_val, out_idx, nf_flag, mask_gpu);
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        const cpu_sup = qwen4.engine_entry.Qwen4EngineRuntime.sampleNextTokenSliceWithMasks(alloc, &scratch, lp, greedy_cfg, .{ .model = mask_bool }, &rng_a);
        const gpu_sup = qwen4.engine_entry.Qwen4EngineRuntime.sampleNextTokenTopKWithMasks(alloc, &scratch, out_val.hostSlice(f32).?, out_idx.hostSlice(i32).?, greedy_cfg, .{ .model = mask_bool }, &rng_b);
        try std.testing.expectEqual(@as(u32, @intCast(tie_hi)), cpu_sup);
        try std.testing.expectEqual(cpu_sup, gpu_sup);

        // 3. All tokens suppressed -> sentinel out_idx == maxInt(i32) -> fallback token 0 matching CPU.
        @memset(mp, 1);
        @memset(mask_bool, true);
        try runOne(&ctx, logits, part_val, part_idx, out_val, out_idx, nf_flag, mask_gpu);
        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        try std.testing.expectEqual(std.math.maxInt(i32), out_idx.hostSlice(i32).?[0]);
        const cpu_all_sup = qwen4.engine_entry.Qwen4EngineRuntime.sampleNextTokenSliceWithMasks(alloc, &scratch, lp, greedy_cfg, .{ .model = mask_bool }, &rng_a);
        const gpu_all_sup = qwen4.engine_entry.Qwen4EngineRuntime.sampleNextTokenTopKWithMasks(alloc, &scratch, out_val.hostSlice(f32).?, out_idx.hostSlice(i32).?, greedy_cfg, .{ .model = mask_bool }, &rng_b);
        try std.testing.expectEqual(@as(u32, 0), cpu_all_sup);
        try std.testing.expectEqual(cpu_all_sup, gpu_all_sup);

        // 4. Non-finite logits (qNaN, +Inf, -Inf) MUST set nonfinite_flag=1 even at a SUPPRESSED
        //    index on BOTH k=1 (fast path) and k=20 (general Top-K path).
        const part_val_k20 = try arena.allocTensor(&.{ 1, 64 * 20 }, .float32);
        const part_idx_k20 = try arena.allocTensor(&.{ 1, 64 * 20 }, .int32);
        const out_val_k20 = try arena.allocTensor(&.{ 1, 20 }, .float32);
        const out_idx_k20 = try arena.allocTensor(&.{ 1, 20 }, .int32);
        @memset(mp, 0);
        mp[12345] = 1;
        for ([_]u32{ 1, 20 }) |k_chk| {
            const pv_use = if (k_chk == 1) part_val else part_val_k20;
            const pi_use = if (k_chk == 1) part_idx else part_idx_k20;
            const ov_use = if (k_chk == 1) out_val else out_val_k20;
            const oi_use = if (k_chk == 1) out_idx else out_idx_k20;
            for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad_val| {
                lp[12345] = bad_val;
                nf_flag.hostSlice(u32).?[0] = 0;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginComputeConcurrent();
                _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits,
                    .part_val = pv_use,
                    .part_idx = pi_use,
                    .out_val = ov_use,
                    .out_idx = oi_use,
                    .nonfinite_flag = nf_flag,
                    .k_req = k_chk,
                    .suppress_mask = mask_gpu,
                });
                enc.end();
                _ = try cb.commitAndWait();
                try std.testing.expectEqual(@as(u32, 1), nf_flag.hostSlice(u32).?[0]);
                lp[12345] = -5.0;
            }
        }
    }

    // Part B: Full E2E engine_entry plain greedy (logprobs=0 -> GPU decodeStepTopK k=1) vs
    //         plain greedy with logprobs=1 (-> CPU decodeStepSlice + sampleNextToken): bit-exact match.
    {
        const dir = "/tmp/qwen4_test_issue18_plain_greedy_topk";
        defer cwd.deleteTree(io, dir) catch {};
        const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, 512, true, 0x1818);
        defer alloc.free(cfg_json);

        var dummy_ctx: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
        const open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 64,
            .max_concurrent = 1,
            .memory_budget = 512 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\",\"prompt_reuse\":false}"),
            .host = &host,
        };
        const eng = qwen4.engine_entry.loadEngineV2();
        var e_info: qwen4.engine_entry.Info = .{};
        var e_v: qwen4.engine_entry.Verdict = .{};
        const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
        defer eng.close.?(eh);
        try std.testing.expect(e_v.isOk());

        const SyncCol = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            done: bool = false,
            reason: qwen4.engine_entry.Reason = .failed,
            toks: [16]u32 = @splat(0),
            lps: [16]f32 = @splat(0),
            len: usize = 0,
            lp_len: usize = 0,
            fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
                const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                self.mu.lockUncancelable(std.Io.Threaded.global_single_threaded.io());
                defer self.mu.unlock(std.Io.Threaded.global_single_threaded.io());
                if (ev.kind == .tokens) {
                    const ts = ev.tokensSlice();
                    const ls = ev.logprobsSlice();
                    for (ts) |tk| {
                        if (self.len < self.toks.len) {
                            self.toks[self.len] = tk;
                            self.len += 1;
                        }
                    }
                    for (ls) |lp_item| {
                        if (self.lp_len < self.lps.len) {
                            self.lps[self.lp_len] = lp_item.logprob;
                            self.lp_len += 1;
                        }
                    }
                } else if (ev.kind == .finished) {
                    self.reason = ev.reason;
                    self.done = true;
                    self.cond.signal(std.Io.Threaded.global_single_threaded.io());
                }
                return .go;
            }
        };

        const prompt = [_]u32{ 5, 19, 43, 87, 131, 211 };
        var c_gpu: SyncCol = .{};
        try std.testing.expect(eng.submit.?(eh, 1, &.{
            .prompt = qwen4.vtable.Span(u32).of(&prompt),
            .max_tokens = 8,
            .no_drafts = true,
            .logprobs = 0,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&c_gpu), .event = SyncCol.onEvent }).isOk());
        c_gpu.mu.lockUncancelable(io);
        while (!c_gpu.done) c_gpu.cond.waitUncancelable(io, &c_gpu.mu);
        c_gpu.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_gpu.reason);
        try std.testing.expectEqual(@as(usize, 8), c_gpu.len);

        var c_cpu: SyncCol = .{};
        try std.testing.expect(eng.submit.?(eh, 2, &.{
            .prompt = qwen4.vtable.Span(u32).of(&prompt),
            .max_tokens = 8,
            .no_drafts = true,
            .logprobs = 1,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&c_cpu), .event = SyncCol.onEvent }).isOk());
        c_cpu.mu.lockUncancelable(io);
        while (!c_cpu.done) c_cpu.cond.waitUncancelable(io, &c_cpu.mu);
        c_cpu.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_cpu.reason);
        try std.testing.expectEqual(@as(usize, 8), c_cpu.len);
        try std.testing.expectEqual(@as(usize, 8), c_cpu.lp_len);
        for (c_cpu.lps[0..8]) |lp_val| try std.testing.expect(std.math.isFinite(lp_val) and lp_val <= 0.0);
        try std.testing.expectEqualSlices(u32, c_cpu.toks[0..8], c_gpu.toks[0..8]);
    }

    std.debug.print("[qwen4 #18 GPU parity] PASS: TopKFiniteF32 k=1 (V=248320 ties/suppress/all-suppress/suppressed-NaN+Inf) & E2E GPU-vs-CPU plain greedy bit-exact\n", .{});
}

test "qwen4 #87 GPU E2E: Request.tool_gate forces opener at token 0 and after think_end (spec off vs spec on, drafting resumes)" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    var prev_depth_buf: [64:0]u8 = @splat(0);
    const has_prev_depth = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEPTH")) |p| blk_d: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_depth_buf.len);
        @memcpy(prev_depth_buf[0..n], s[0..n]);
        prev_depth_buf[n] = 0;
        break :blk_d true;
    } else false;
    defer {
        if (has_prev_depth) {
            _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", &prev_depth_buf, 1);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        }
    }
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1);
    const costs = CheapDrafts.set();
    defer costs.restore();

    const dir = "/tmp/qwen4_test_issue87_tool_gate";
    defer cwd.deleteTree(io, dir) catch {};

    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, 512, true, 0x8700);
    defer alloc.free(cfg_json);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 32,
        .max_concurrent = 1,
        .memory_budget = 512 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\",\"prompt_reuse\":false}"),
        .host = &host,
    };

    const eng = qwen4.engine_entry.loadEngineV2();
    var e_info: qwen4.engine_entry.Info = .{};
    var e_v: qwen4.engine_entry.Verdict = .{};
    const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(eh);
    try std.testing.expect(e_v.isOk());
    try std.testing.expect(e_info.caps.tool_gate);
    try std.testing.expect(e_info.caps.drafts);

    const SyncCol = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: qwen4.engine_entry.Reason = .failed,
        stats: qwen4.engine_entry.Stats = .{},
        toks: [32]u32 = @splat(0),
        len: usize = 0,
        fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
            const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const t_io = std.Io.Threaded.global_single_threaded.io();
            st.mu.lockUncancelable(t_io);
            defer st.mu.unlock(t_io);
            switch (ev.kind) {
                .tokens => {
                    for (ev.tokensSlice()) |tk| {
                        if (st.len < st.toks.len) {
                            st.toks[st.len] = tk;
                            st.len += 1;
                        }
                    }
                },
                .finished => {
                    st.done = true;
                    st.reason = ev.reason;
                    if (ev.has_stats != 0) st.stats = ev.stats;
                    st.cond.broadcast(t_io);
                },
                else => {},
            }
            return .go;
        }
        fn wait(self: *@This(), wait_io: std.Io) void {
            self.mu.lockUncancelable(wait_io);
            while (!self.done) self.cond.waitUncancelable(wait_io, &self.mu);
            self.mu.unlock(wait_io);
        }
    };

    const prompt = [_]u32{ 5, 19, 43, 87, 131, 211 };

    // Baseline unforced greedy run (spec off) so we can pick a guaranteed-distinct opener
    // and pick `think_end` = a real token emitted naturally at decode index 2 (not 0 or 1).
    var c_base: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh, 1, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_base), .event = SyncCol.onEvent }).isOk());
    c_base.wait(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_base.reason);
    try std.testing.expectEqual(@as(usize, 12), c_base.len);

    // Find the first index `think_idx >= 1` whose token hasn't appeared earlier in `c_base`
    // (fallback: use index 0 if the synthetic pack repeats a single token).
    var think_idx: usize = 0;
    for (1..6) |cand| {
        var seen_earlier = false;
        for (0..cand) |j| {
            if (c_base.toks[j] == c_base.toks[cand]) {
                seen_earlier = true;
                break;
            }
        }
        if (!seen_earlier) {
            think_idx = cand;
            break;
        }
    }
    const think_end_tok: u32 = c_base.toks[think_idx];

    // Pick 3 opener tokens guaranteed distinct from `c_base.toks[0]`, `think_end_tok`, and EOS.
    var opener = [_]u32{ 11, 22, 33 };
    for (&opener, 0..) |*tk, i| {
        var v: u32 = @intCast(17 + i * 13);
        while (v == c_base.toks[0] or v == c_base.toks[think_idx + 1] or v == think_end_tok or
            std.mem.indexOfScalar(u32, e_info.eosSlice(), v) != null)
        {
            v += 1;
        }
        tk.* = v;
    }

    // 1. Gate at token 0 (`think_end = no_token`), spec OFF vs spec ON.
    const tg0: qwen4.engine_entry.ToolGate = .{
        .opener = qwen4.vtable.Span(u32).of(&opener),
        .names = .{},
        .think_end = qwen4.engine_entry.no_token,
    };
    var c_tok0_plain: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh, 10, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 10,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        .tool_gate = &tg0,
    }, .{ .ctx = @ptrCast(&c_tok0_plain), .event = SyncCol.onEvent }).isOk());
    c_tok0_plain.wait(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_tok0_plain.reason);
    try std.testing.expectEqual(@as(usize, 10), c_tok0_plain.len);
    try std.testing.expectEqualSlices(u32, &opener, c_tok0_plain.toks[0..3]);
    try std.testing.expectEqual(@as(u32, 0), c_tok0_plain.stats.drafted);

    var c_tok0_spec: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh, 11, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 10,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        .tool_gate = &tg0,
    }, .{ .ctx = @ptrCast(&c_tok0_spec), .event = SyncCol.onEvent }).isOk());
    c_tok0_spec.wait(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_tok0_spec.reason);
    try std.testing.expectEqual(@as(usize, 10), c_tok0_spec.len);
    try std.testing.expectEqualSlices(u32, &opener, c_tok0_spec.toks[0..3]);
    try std.testing.expectEqualSlices(u32, c_tok0_plain.toks[0..10], c_tok0_spec.toks[0..10]);
    try std.testing.expect(c_tok0_spec.stats.drafted >= 2);

    // 2. Gate after `think_end` (`think_end = think_end_tok`), spec OFF vs spec ON.
    const tg_think: qwen4.engine_entry.ToolGate = .{
        .opener = qwen4.vtable.Span(u32).of(&opener),
        .names = .{},
        .think_end = think_end_tok,
    };
    const total_think_toks: u32 = @intCast(think_idx + 1 + opener.len + 5);
    var c_th_plain: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh, 20, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = total_think_toks,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        .tool_gate = &tg_think,
    }, .{ .ctx = @ptrCast(&c_th_plain), .event = SyncCol.onEvent }).isOk());
    c_th_plain.wait(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_th_plain.reason);
    try std.testing.expectEqual(@as(usize, total_think_toks), c_th_plain.len);
    try std.testing.expectEqualSlices(u32, c_base.toks[0 .. think_idx + 1], c_th_plain.toks[0 .. think_idx + 1]);
    try std.testing.expectEqualSlices(u32, &opener, c_th_plain.toks[think_idx + 1 .. think_idx + 1 + opener.len]);
    try std.testing.expectEqual(@as(u32, 0), c_th_plain.stats.drafted);

    var c_th_spec: SyncCol = .{};
    try std.testing.expect(eng.submit.?(eh, 21, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = total_think_toks,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        .tool_gate = &tg_think,
    }, .{ .ctx = @ptrCast(&c_th_spec), .event = SyncCol.onEvent }).isOk());
    c_th_spec.wait(io);
    try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_th_spec.reason);
    try std.testing.expectEqual(@as(usize, total_think_toks), c_th_spec.len);
    try std.testing.expectEqualSlices(u32, c_th_plain.toks[0..total_think_toks], c_th_spec.toks[0..total_think_toks]);
    try std.testing.expect(c_th_spec.stats.drafted >= 2);

    // 3. Real engine submit rejects `names.len > 0` fail-closed.
    const fn_names = [_]qwen4.vtable.Str{qwen4.vtable.Str.of("get_weather")};
    const tg_names: qwen4.engine_entry.ToolGate = .{
        .opener = qwen4.vtable.Span(u32).of(&opener),
        .names = qwen4.vtable.Span(qwen4.vtable.Str).of(&fn_names),
        .think_end = qwen4.engine_entry.no_token,
    };
    var c_unused: SyncCol = .{};
    try std.testing.expectEqual(
        qwen4.engine_entry.Verdict.Code.unsupported,
        eng.submit.?(eh, 30, &.{
            .prompt = qwen4.vtable.Span(u32).of(&prompt),
            .max_tokens = 8,
            .tool_gate = &tg_names,
        }, .{ .ctx = @ptrCast(&c_unused), .event = SyncCol.onEvent }).code,
    );

    std.debug.print("[qwen4 #87 GPU E2E] PASS: tool_gate token-0 + post-think_end (idx={d}, tok={d}) spec-off/spec-on bit-exact, drafted_tok0={d}, drafted_think={d}\n", .{
        think_idx,
        think_end_tok,
        c_tok0_spec.stats.drafted,
        c_th_spec.stats.drafted,
    });
}

test "qwen4 #127 GPU PLE gather > 32 GiB: host & device gathers read BF16 and Q4-G32 rows bit-exact on both sides of 32 GiB" {
    var ctx = qwen4.gpu_device.openMetalContext(std.testing.allocator, null) catch return error.SkipZigTest;
    defer ctx.deinit();

    const GIB_32: u64 = 32 * 1024 * 1024 * 1024;
    const HINT8_ROWS: u64 = 160_003_584; // real HINT8 128 x 1,250,028 rows
    const HINT8_BYTES: u64 = HINT8_ROWS * 256; // 40,960,917,504 B = 38.15 GiB
    const MIN_TEST_BYTES: u64 = GIB_32 + 16 * 1024 * 1024; // 32 GiB + 16 MiB

    const max_buf = try ctx.dev.maxBufferBytes();
    if (max_buf < MIN_TEST_BYTES) return error.SkipZigTest;
    const table_bytes: u64 = if (max_buf >= HINT8_BYTES) HINT8_BYTES else MIN_TEST_BYTES;
    const total_rows: u64 = table_bytes / 256;
    const pages_i32 = try qwen4.metal_weights.pleWrapPagesForBytes(table_bytes);
    try std.testing.expectEqual(@as(u64, @intCast(pages_i32)), try qwen4.routes.weights.validatePleTableWrap(table_bytes));
    try std.testing.expect(table_bytes > GIB_32);

    // Allocate the > 32 GiB PLE arena WITHOUT memset'ing the whole buffer: macOS demand-paged shared
    // memory faults ONLY the handful of 16 KiB pages we write sentinel rows into (< 1 MiB physical RAM).
    var ple_arena = ctx.createArena(@intCast(table_bytes)) catch |err| switch (err) {
        error.OutOfMemory => return error.SkipZigTest,
        else => return err,
    };
    defer ple_arena.deinit();
    const ple_table = try ple_arena.allocTensor(&.{ pages_i32, 512 }, .uint64);
    const table_u64 = ple_table.hostSlice(u64).?;
    const table_raw = std.mem.sliceAsBytes(table_u64);
    const table_u16: [*]u16 = @ptrCast(table_u64.ptr);
    try std.testing.expectEqual(@as(usize, @intCast(table_bytes)), table_raw.len);

    var small_arena = try ctx.createArena(4 * 1024 * 1024);
    defer small_arena.deinit();

    const DIM: u32 = 128;
    const NGRAM_SZ: u32 = 3;
    const HPN: u32 = 8;
    const N_HEADS: u32 = 16;
    const B: u32 = 2;
    const W: u32 = 2;
    const TOTAL_TOKS: u32 = B * W;
    const EOS: u32 = 248044;

    // 1. Real HINT8 NgramHash (when full 38.15 GiB fits) OR scaled 16-head NgramHash straddling 32 GiB:
    //    heads 0..12 lie strictly < 32 GiB, head 13 straddles 32 GiB, heads 14..15 lie strictly > 32 GiB.
    const nh = if (table_bytes >= HINT8_BYTES)
        try qwen4.ple_hash.NgramHash.init(248320, NGRAM_SZ, HPN, 10_000_000, 512, 1234, 0, EOS)
    else
        try qwen4.ple_hash.NgramHash.init(248320, NGRAM_SZ, HPN, 8_390_000, 512, 1234, 0, EOS);
    try std.testing.expect(nh.total_rows <= total_rows);
    try qwen4.model_weights.requirePleHashInTable(&nh, total_rows, null);

    const toks_t = try small_arena.allocTensor(&.{ @as(i32, TOTAL_TOKS), @as(i32, NGRAM_SZ) }, .uint32);
    const ids_t = try small_arena.allocTensor(&.{ @as(i32, B), @as(i32, W) }, .int32);
    const prev_t = try small_arena.allocTensor(&.{ @as(i32, B), @as(i32, NGRAM_SZ - 1) }, .uint32);
    const params_t = try small_arena.allocTensor(&.{81}, .int64);
    const out_host_t = try small_arena.allocTensor(&.{ @as(i32, TOTAL_TOKS), @as(i32, N_HEADS), @as(i32, DIM) }, .bfloat16);
    const out_dev_t = try small_arena.allocTensor(&.{ @as(i32, TOTAL_TOKS), @as(i32, N_HEADS), @as(i32, DIM) }, .bfloat16);

    const ids_vals = [_]i32{ 101, 202, 303, 404 };
    const prev_vals = [_]u32{ 11, 22, 33, EOS };
    @memcpy(ids_t.hostSlice(i32).?, &ids_vals);
    @memcpy(prev_t.hostSlice(u32).?, &prev_vals);

    // Unpack host token windows matching PleDeviceIdsHashLoader exactly.
    const toks_s = toks_t.hostSlice(u32).?;
    for (0..B) |bi| {
        for (0..W) |ti| {
            const t_flat = bi * W + ti;
            toks_s[t_flat * NGRAM_SZ + 0] = @intCast(ids_vals[t_flat]);
            for (1..NGRAM_SZ) |pos| {
                toks_s[t_flat * NGRAM_SZ + pos] = if (ti >= pos)
                    @intCast(ids_vals[bi * W + ti - pos])
                else
                    prev_vals[bi * (NGRAM_SZ - 1) + (NGRAM_SZ - 1) + ti - pos];
            }
        }
    }

    const ps = params_t.hostSlice(i64).?;
    @memset(ps, 0);
    ps[0] = TOTAL_TOKS;
    ps[1] = N_HEADS;
    ps[2] = HPN;
    ps[3] = NGRAM_SZ;
    ps[4] = EOS;
    ps[5] = DIM;
    ps[6] = 256;
    ps[7] = @intFromEnum(qwen4_model.dispatch.PleRowFormat.bf16);
    for (0..NGRAM_SZ) |k| ps[8 + k] = nh.multipliers[k];
    for (0..N_HEADS) |h| {
        ps[16 + h] = nh.vocab[h];
        ps[48 + h] = nh.offsets[h];
    }
    ps[80] = W;

    // Write unique non-zero BF16 sentinel patterns ONLY to the exact 64 hashed rows (touching <= 64 pages).
    var expected_rows: [TOTAL_TOKS * N_HEADS]i64 = undefined;
    var below_32g: usize = 0;
    var above_32g: usize = 0;
    for (0..TOTAL_TOKS) |ti| {
        nh.rowIdsFromWindow(toks_s[ti * NGRAM_SZ ..][0..NGRAM_SZ], expected_rows[ti * N_HEADS ..][0..N_HEADS]);
        for (0..N_HEADS) |h| {
            const row_id: u64 = @intCast(expected_rows[ti * N_HEADS + h]);
            const byte_off: u64 = row_id * 256;
            if (byte_off < GIB_32) below_32g += 1 else above_32g += 1;
            const dst_row = table_u16[@intCast(row_id * DIM) ..][0..DIM];
            for (0..DIM) |di| {
                // Distinct finite non-zero BF16 bits keyed by (row_id, di).
                const salt: u64 = (row_id *% 0x9E3779B97F4A7C15) ^ (@as(u64, di) *% 0xBF58476D1CE4E5B9);
                const bits: u16 = 0x3C00 | @as(u16, @truncate(salt & 0x03FF));
                dst_row[di] = bits;
            }
        }
    }
    try std.testing.expect(below_32g > 0 and above_32g > 0);

    @memset(out_host_t.hostSlice(u16).?, 0xDEAD);
    @memset(out_dev_t.hostSlice(u16).?, 0xBEEF);

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
            .table = ple_table,
            .toks = toks_t,
            .params_i64 = params_t,
            .out = out_host_t,
        }, .{ .total_tokens = TOTAL_TOKS, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .format = .bf16 });
        _ = try qwen4_model.dispatch.encodePleGatherDevice(ctx.dev, &ctx.pipelines, &enc, .{
            .table = ple_table,
            .ids_2d = ids_t,
            .prev_hist = prev_t,
            .params_i64 = params_t,
            .out = out_dev_t,
        }, .{ .total_tokens = TOTAL_TOKS, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .w_len = W, .format = .bf16 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const host_s = out_host_t.hostSlice(u16).?;
    const dev_s = out_dev_t.hostSlice(u16).?;
    for (0..TOTAL_TOKS) |ti| {
        for (0..N_HEADS) |h| {
            const row_id: u64 = @intCast(expected_rows[ti * N_HEADS + h]);
            const exp_row = table_u16[@intCast(row_id * DIM) ..][0..DIM];
            const out_off = (ti * N_HEADS + h) * DIM;
            try std.testing.expectEqualSlices(u16, exp_row, host_s[out_off .. out_off + DIM]);
            try std.testing.expectEqualSlices(u16, exp_row, dev_s[out_off .. out_off + DIM]);
        }
    }

    // 2. Exact 32 GiB boundary probe: row right below 32 GiB (32 GiB - 256 B), right at 32 GiB, and the
    //    very last row of the table (HINT8 row 160,003,583 at 38.15 GiB - 256 B) via BF16 host gather.
    const row_lo: u64 = 1;
    const row_pre32: u64 = (GIB_32 / 256) - 1; // byte offset 32 GiB - 256
    const row_at32: u64 = GIB_32 / 256; // byte offset 32 GiB
    const row_last: u64 = total_rows - 1; // byte offset 38.15 GiB - 256
    const probe_rows = [_]u64{ row_lo, row_pre32, row_at32, row_last };

    const p_toks = try small_arena.allocTensor(&.{ 1, 2 }, .uint32);
    p_toks.hostSlice(u32).?[0] = 7;
    p_toks.hostSlice(u32).?[1] = 13;
    const p_params = try small_arena.allocTensor(&.{80}, .int64);
    const pps = p_params.hostSlice(i64).?;
    @memset(pps, 0);
    pps[0] = 1; // total_tokens
    pps[1] = 4; // n_heads
    pps[2] = 4; // heads_per_ngram
    pps[3] = 2; // ngram_sz
    pps[4] = EOS;
    pps[5] = DIM;
    pps[6] = 256;
    pps[7] = @intFromEnum(qwen4_model.dispatch.PleRowFormat.bf16);
    pps[8] = 1;
    pps[9] = 3;
    for (probe_rows, 0..) |r_id, hi| {
        pps[16 + hi] = 1; // vocab = 1 -> mod = 0 -> exact row_id = offset
        pps[48 + hi] = @intCast(r_id);
        const dst_row = table_u16[@intCast(r_id * DIM) ..][0..DIM];
        for (0..DIM) |di| {
            dst_row[di] = 0x3E00 | @as(u16, @intCast(((hi * 131 + di * 7 + 1) & 0x01FF)));
        }
    }
    const p_out = try small_arena.allocTensor(&.{ 1, 4, @as(i32, DIM) }, .bfloat16);
    @memset(p_out.hostSlice(u16).?, 0xDEAD);

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
            .table = ple_table,
            .toks = p_toks,
            .params_i64 = p_params,
            .out = p_out,
        }, .{ .total_tokens = 1, .n_heads = 4, .dim = DIM, .ngram_sz = 2, .format = .bf16 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const pout_s = p_out.hostSlice(u16).?;
    for (probe_rows, 0..) |r_id, hi| {
        const exp_row = table_u16[@intCast(r_id * DIM) ..][0..DIM];
        try std.testing.expectEqualSlices(u16, exp_row, pout_s[hi * DIM .. (hi + 1) * DIM]);
    }

    // 3. Also verify a quantized decoder (`q4_g32`, 80 B/row) reading a row strictly > 32 GiB.
    const q4_row_hi: u64 = (GIB_32 / 80) + 1024; // byte offset > 32 GiB
    try std.testing.expect((q4_row_hi + 1) * 80 <= table_bytes);
    const q4_off: usize = @intCast(q4_row_hi * 80);
    const q4_raw = table_raw[q4_off .. q4_off + 80];
    for (0..64) |bi| q4_raw[bi] = @intCast((bi * 17 + 3) & 0xFF);
    const sc_bits: [4]u16 = .{ qs.f32ToBf16(0.25), qs.f32ToBf16(0.5), qs.f32ToBf16(0.125), qs.f32ToBf16(0.75) };
    const bi_bits: [4]u16 = .{ qs.f32ToBf16(-1.0), qs.f32ToBf16(0.25), qs.f32ToBf16(-0.5), qs.f32ToBf16(0.5) };
    for (0..4) |g| {
        std.mem.writeInt(u16, q4_raw[64 + g * 2 ..][0..2], sc_bits[g], .little);
        std.mem.writeInt(u16, q4_raw[72 + g * 2 ..][0..2], bi_bits[g], .little);
    }
    pps[1] = 1;
    pps[2] = 1;
    pps[6] = 80;
    pps[7] = @intFromEnum(qwen4_model.dispatch.PleRowFormat.q4_g32);
    pps[16] = 1;
    pps[48] = @intCast(q4_row_hi);
    const q4_out = try small_arena.allocTensor(&.{ 1, 1, @as(i32, DIM) }, .bfloat16);
    @memset(q4_out.hostSlice(u16).?, 0xDEAD);

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
            .table = ple_table,
            .toks = p_toks,
            .params_i64 = p_params,
            .out = q4_out,
        }, .{ .total_tokens = 1, .n_heads = 1, .dim = DIM, .ngram_sz = 2, .format = .q4_g32 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const q4_got = q4_out.hostSlice(u16).?;
    for (0..DIM) |di| {
        const g = di >> 5;
        const cb_b = q4_raw[di >> 1];
        const code: u32 = if ((di & 1) == 0) (cb_b & 0xF) else (cb_b >> 4);
        const sc = qs.bf16ToF32(sc_bits[g]);
        const bi = qs.bf16ToF32(bi_bits[g]);
        const exp_bits = qs.f32ToBf16(@as(f32, @floatFromInt(code)) * sc + bi);
        try std.testing.expectEqual(exp_bits, q4_got[di]);
    }

    std.debug.print(
        "[qwen4 #127 GPU PLE > 32 GiB] PASS: table={d:.2} GiB ({d} pages), host+device 0-ULP (below_32g={d}, above_32g={d}, boundary 32GiB-256/32GiB/last={d}, q4_g32 row={d})\n",
        .{
            @as(f64, @floatFromInt(table_bytes)) / (1024.0 * 1024.0 * 1024.0),
            pages_i32,
            below_32g,
            above_32g,
            row_last,
            q4_row_hi,
        },
    );
}

test "qwen4 #139 GPU E2E: HINT8 with MTP on survives 2044-token prefill at chunk 512 and 2048 without ArenaOutOfMemory" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    const rt_before_139 = if (@hasDecl(qs.Device, "runtimeCompileCount")) probe_ctx.dev.runtimeCompileCount() else 0;
    const late_before_139 = qwen4.fc_dispatch.lateFcSpecializations();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    const env_name = "MLX_SERVE_QWEN4_MTP_DEPTH";
    var prev_buf: [64:0]u8 = @splat(0);
    const has_prev = if (std.c.getenv(env_name)) |p| blk: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_buf.len);
        @memcpy(prev_buf[0..n], s[0..n]);
        prev_buf[n] = 0;
        break :blk true;
    } else false;
    defer _ = if (has_prev) setenv(env_name, &prev_buf, 1) else unsetenv(env_name);
    _ = setenv(env_name, "4", 1);
    const costs = CheapDrafts.set();
    defer costs.restore();

    const dir = ".zig-cache/test-qwen4-issue139-mtp-arena";
    defer cwd.deleteTree(io, dir) catch {};
    const cfg_json = try writeVerifyReady2LayerMtpPack(alloc, io, dir, 512, true, 0x1390);
    defer alloc.free(cfg_json);

    var prompt: [2044]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % 512);

    const N: u32 = 16;
    const Col = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: qwen4.engine_entry.Reason = .failed,
        drafted: u64 = 0,
        toks: [N]u32 = @splat(0),
        len: usize = 0,
        fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
            const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const t_io = std.Io.Threaded.global_single_threaded.io();
            st.mu.lockUncancelable(t_io);
            defer st.mu.unlock(t_io);
            switch (ev.kind) {
                .tokens => for (ev.tokensSlice()) |tk| {
                    if (st.len < N) {
                        st.toks[st.len] = tk;
                        st.len += 1;
                    }
                },
                .finished => {
                    st.done = true;
                    st.reason = ev.reason;
                    st.drafted = if (ev.has_stats != 0) ev.stats.drafted else 0;
                    st.cond.broadcast(t_io);
                },
                else => {},
            }
            return .go;
        }
    };

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const eng = qwen4.engine_entry.loadEngineV2();

    for ([_][]const u8{
        "{\"route\":\"hint8\",\"prefill_chunk\":512}",
        "{\"route\":\"hint8\",\"prefill_chunk\":2048}",
    }, 0..) |opts, ci| {
        const open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 2100,
            .max_concurrent = 1,
            .memory_budget = 16 * 1024 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of(opts),
            .host = &host,
        };
        var e_info: qwen4.engine_entry.Info = .{};
        var e_v: qwen4.engine_entry.Verdict = .{};
        const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
        defer eng.close.?(eh);
        try std.testing.expect(e_v.isOk());
        try std.testing.expect(e_info.caps.drafts);

        // Request 1: plain (`no_drafts = true`), Request 2: drafting (`no_drafts = false`, observes all 2044 prompt tokens).
        var cols: [2]Col = .{ .{}, .{} };
        for (&cols, 0..) |*c, arm| {
            try std.testing.expect(eng.submit.?(eh, @intCast(ci * 10 + arm + 1), &.{
                .prompt = qwen4.vtable.Span(u32).of(&prompt),
                .max_tokens = N,
                // Request 2 must read the whole prompt, and not reuse request 1.
                .cache = .{ .cold = true },
                .no_drafts = (arm == 0),
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, .{ .ctx = @ptrCast(c), .event = Col.onEvent }).isOk());
            c.mu.lockUncancelable(io);
            while (!c.done) c.cond.waitUncancelable(io, &c.mu);
            c.mu.unlock(io);
            try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c.reason);
            try std.testing.expectEqual(@as(usize, N), c.len);
        }
        try std.testing.expectEqual(@as(u64, 0), cols[0].drafted);
        try std.testing.expect(cols[1].drafted > 0);
        // B3: greedy drafting output must be bit-equal to plain decode, and runtime MTP chained
        // scratch high-water across observe, draft chain, and commit must stay <= planned budget.
        try std.testing.expectEqualSlices(u32, &cols[0].toks, &cols[1].toks);
        const sc_stats = qwen4.engine_entry.mtpChainedScratchStatsForTest(eh).?;
        // 256-row HINT8 prefill observe uses ~58 MiB, proving observe (not only 4 MiB draft) was measured and bounded.
        try std.testing.expect(sc_stats.observed_high_water >= 50 * 1024 * 1024);
        try std.testing.expect(sc_stats.observed_high_water <= sc_stats.planned);
        std.debug.print(
            "[qwen4 #139 GPU E2E] PASS opts={s} drafted={d} mtp_hw={d:.2}/{d:.2} MiB\n",
            .{
                opts,
                cols[1].drafted,
                @as(f64, @floatFromInt(sc_stats.observed_high_water)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(sc_stats.planned)) / (1024.0 * 1024.0),
            },
        );
    }

    // #145: the observe passes of the load plan leave the same state as passes of 256 rows.
    {
        const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
        var exec = try qwen4.metal_executor.MetalExecutor.init(alloc, dir, cfg, .hint8, 8192, 4096, 1, 16 * 1024 * 1024 * 1024, null, null);
        defer exec.deinit();
        var long: [4096 + 1701]u32 = undefined;
        for (&long, 0..) |*t, i| t.* = @intCast(splitmix64(0x145 +% @as(u64, i)) % 512);
        try mtp_observe_rows.expectSameState(alloc, &exec, null, &long, .same_bits, "hint8");
    }

    // NB1: prove 0-ULP bit-equality between a 512-row observe pass and 256+256 rows on HINT8 MTP KV/QSA state.
    {
        const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
        var exec = try qwen4.metal_executor.MetalExecutor.init(
            alloc,
            dir,
            cfg,
            .hint8,
            1024,
            512,
            1,
            16 * 1024 * 1024 * 1024,
            null,
            null,
        );
        defer exec.deinit();
        var exec_ref = try qwen4.metal_executor.MetalExecutor.init(
            alloc,
            dir,
            cfg,
            .hint8,
            1024,
            512,
            1,
            16 * 1024 * 1024 * 1024,
            null,
            null,
        );
        defer exec_ref.deinit();
        const rt_before_139_ref = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec_ref.ctx.dev.runtimeCompileCount() else 0;

        const S: i32 = 512;
        const kh: i32 = @intCast(cfg.hc_count * cfg.hidden_size);
        const lr: i32 = @intCast(cfg.hc_lowrank);
        const mtp_w = &exec.weights.mtp.?;
        const mtp_w_ref = &exec_ref.weights.mtp.?;
        const s0 = &exec.slot_states[0].mtp.?;
        const s1 = &exec_ref.slot_states[0].mtp.?;
        s0.reset();
        s1.reset();
        @memset(s0.k_cache.hostSlice(u8).?, 0);
        @memset(s0.v_cache.hostSlice(u8).?, 0);
        @memset(s0.qsa_k_pool.hostSlice(u8).?, 0);
        @memset(s1.k_cache.hostSlice(u8).?, 0);
        @memset(s1.v_cache.hostSlice(u8).?, 0);
        @memset(s1.qsa_k_pool.hostSlice(u8).?, 0);

        var obs_arena = try exec.ctx.createArena(160 * 1024 * 1024);
        defer obs_arena.deinit();
        const h_all = try obs_arena.allocTensor(&.{ S, kh }, .bfloat16);
        fillBf16(h_all.hostSlice(u16).?, 0x139A55, 0.25);
        const tok_all = try obs_arena.allocTensor(&.{S}, .int32);
        for (tok_all.hostSlice(i32).?, 0..) |*dst, ti| dst.* = @intCast((ti * 17 + 5) % 512);
        const ones_all = try obs_arena.allocTensor(&.{ S, lr }, .bfloat16);
        @memset(ones_all.hostSlice(u16).?, qs.f32ToBf16(1.0));
        const two_s = try obs_arena.allocTensor(&.{1}, .bfloat16);
        two_s.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);
        const sc_base = obs_arena.offset;

        var obs_arena_ref = try exec_ref.ctx.createArena(160 * 1024 * 1024);
        defer obs_arena_ref.deinit();
        const h_all_ref = try obs_arena_ref.allocTensor(&.{ S, kh }, .bfloat16);
        @memcpy(h_all_ref.hostSlice(u16).?, h_all.hostSlice(u16).?);
        const tok_all_ref = try obs_arena_ref.allocTensor(&.{S}, .int32);
        @memcpy(tok_all_ref.hostSlice(i32).?, tok_all.hostSlice(i32).?);
        const ones_all_ref = try obs_arena_ref.allocTensor(&.{ S, lr }, .bfloat16);
        @memcpy(ones_all_ref.hostSlice(u16).?, ones_all.hostSlice(u16).?);
        const two_s_ref = try obs_arena_ref.allocTensor(&.{1}, .bfloat16);
        two_s_ref.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);
        const sc_base_ref = obs_arena_ref.offset;

        const viewT = struct {
            fn make(t: qs.Tensor, byte_off: usize, shape: []const i32, dt: qs.DType) !qs.Tensor {
                const adv = if (byte_off == 0) t else try t.advanceBytes(byte_off);
                var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), shape, dt);
                v.owner = adv.owner;
                return v;
            }
        }.make;

        var cur0 = s0.cursorState();
        var cur1 = s1.cursorState();
        {
            var cb = try exec.ctx.beginCommandBuffer(true);
            var enc = try cb.beginComputeConcurrent();
            var sc = qwen4.drafter_mtp.ScratchCursor.fromArenaAt(&obs_arena, sc_base);
            // Reference: single 512-row observe chunk
            try qwen4.drafter_mtp.encodeMtpObservePairs(
                exec.ctx.dev,
                exec.fcCache(),
                &enc,
                &sc,
                &exec.weights,
                mtp_w,
                cfg,
                s0,
                &cur0,
                h_all,
                tok_all,
                1,
                ones_all,
                two_s,
                null,
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb_ref = try exec_ref.ctx.beginCommandBuffer(true);
            var enc_ref = try cb_ref.beginComputeConcurrent();
            var sc_ref = qwen4.drafter_mtp.ScratchCursor.fromArenaAt(&obs_arena_ref, sc_base_ref);
            // Candidate: two 256-row passes
            const half: usize = 256;
            const h_lo = try viewT(h_all_ref, 0, &.{ 256, kh }, .bfloat16);
            const h_hi = try viewT(h_all_ref, half * @as(usize, @intCast(kh)) * 2, &.{ 256, kh }, .bfloat16);
            const t_lo = try viewT(tok_all_ref, 0, &.{256}, .int32);
            const t_hi = try viewT(tok_all_ref, half * 4, &.{256}, .int32);
            const ones_256 = try viewT(ones_all_ref, 0, &.{ 256, lr }, .bfloat16);
            try qwen4.drafter_mtp.encodeMtpObservePairs(
                exec_ref.ctx.dev,
                exec_ref.fcCache(),
                &enc_ref,
                &sc_ref,
                &exec_ref.weights,
                mtp_w_ref,
                cfg,
                s1,
                &cur1,
                h_lo,
                t_lo,
                1,
                ones_256,
                two_s_ref,
                null,
            );
            enc_ref.memoryBarrierBuffers();
            sc_ref.rewind(sc_base_ref);
            try qwen4.drafter_mtp.encodeMtpObservePairs(
                exec_ref.ctx.dev,
                exec_ref.fcCache(),
                &enc_ref,
                &sc_ref,
                &exec_ref.weights,
                mtp_w_ref,
                cfg,
                s1,
                &cur1,
                h_hi,
                t_hi,
                257,
                ones_256,
                two_s_ref,
                null,
            );
            enc_ref.end();
            _ = try cb_ref.commitAndWait();
        }
        try std.testing.expectEqual(cur0, cur1);
        try std.testing.expectEqualSlices(u8, s0.k_cache.hostSlice(u8).?, s1.k_cache.hostSlice(u8).?);
        try std.testing.expectEqualSlices(u8, s0.v_cache.hostSlice(u8).?, s1.v_cache.hostSlice(u8).?);
        try std.testing.expectEqualSlices(u8, s0.qsa_k_pool.hostSlice(u8).?, s1.qsa_k_pool.hostSlice(u8).?);
        try std.testing.expectEqual(late_before_139, qwen4.fc_dispatch.lateFcSpecializations());
        if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
            try std.testing.expectEqual(rt_before_139, exec.ctx.dev.runtimeCompileCount());
            try std.testing.expectEqual(rt_before_139_ref, exec_ref.ctx.dev.runtimeCompileCount());
        }
        std.debug.print("[qwen4 #139 GPU NB1] PASS: 512-row single chunk vs 256+256 chunked HINT8 observe 0-ULP bit-exact (k_cache, v_cache, qsa_k_pool, late_fc=0, rt_jit=0)\n", .{});
    }
}

test "qwen4 GROUP_GDN_QUANT GPU R3: fused decode_1disp_pool_quant matches prompt-form encodeStepSplit4Decode + encodeNormGateUnifiedQuant 0-ULP and kills BF16-round mutant" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const B: usize = 16;
    const B_i: i32 = @intCast(B);
    const eps: f32 = 1e-6;
    const floor_s: f32 = turbonax_gdn.pool_dispatch.DEFAULT_QUANT_SCALE_FLOOR;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const qkvz = try arena.allocTensor(&.{ B_i, 12288 }, .bfloat16);
    const a_in = try arena.allocTensor(&.{ B_i, 32 }, .bfloat16);
    const b_in = try arena.allocTensor(&.{ B_i, 32 }, .bfloat16);
    const conv_in = try arena.allocTensor(&.{ B_i, 3, 8192 }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ B_i, 32, 128, 128 }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{32}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
    const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
    const req_table = try arena.allocTensor(&.{ B_i, 4 }, .uint32);

    const xq_fused = try arena.allocTensor(&.{ B_i, 4096 }, .int8);
    const xs_fused = try arena.allocTensor(&.{ 16, B_i }, .float32);
    const conv_fused = try arena.allocTensor(&.{ B_i, 3, 8192 }, .bfloat16);
    const state_fused = try arena.allocTensor(&.{ B_i, 32, 128, 128 }, .bfloat16);

    const y_ref = try arena.allocTensor(&.{ B_i, 32, 128 }, .bfloat16);
    const conv_ref = try arena.allocTensor(&.{ B_i, 3, 8192 }, .bfloat16);
    const state_ref = try arena.allocTensor(&.{ B_i, 32, 128, 128 }, .bfloat16);
    const xq_ref = try arena.allocTensor(&.{ B_i, 4096 }, .int8);
    const xs_ref = try arena.allocTensor(&.{ 16, B_i }, .float32);

    const x_rot_mut = try arena.allocTensor(&.{ B_i, 4096 }, .bfloat16);
    const conv_mut = try arena.allocTensor(&.{ B_i, 3, 8192 }, .bfloat16);
    const state_mut = try arena.allocTensor(&.{ B_i, 32, 128, 128 }, .bfloat16);
    const xq_mut = try arena.allocTensor(&.{ B_i, 4096 }, .int8);
    const xs_mut = try arena.allocTensor(&.{ 16, B_i }, .float32);

    var prng = std.Random.DefaultPrng.init(0x6D40_0052);
    const rng = prng.random();
    const fillBf16Rand = struct {
        fn go(r: std.Random, t: qs.Tensor, scale: f32) void {
            for (t.hostSlice(u16).?) |*dst| {
                const v: f32 = (r.float(f32) * 2.0 - 1.0) * scale;
                dst.* = qs.f32ToBf16(v);
            }
        }
    }.go;
    fillBf16Rand(rng, qkvz, 0.75);
    fillBf16Rand(rng, a_in, 0.5);
    fillBf16Rand(rng, b_in, 0.5);
    fillBf16Rand(rng, conv_in, 0.5);
    fillBf16Rand(rng, state_in, 0.25);
    fillBf16Rand(rng, conv_w, 0.25);
    fillBf16Rand(rng, a_log, 0.5);
    fillBf16Rand(rng, dt_bias, 0.5);
    fillBf16Rand(rng, norm_w, 1.0);
    q_scale.hostSlice(u16).?[0] = qs.f32ToBf16(0.08838835);
    k_scale.hostSlice(u16).?[0] = qs.f32ToBf16(0.08838835);

    var reqs: [B]turbonax_gdn.request_table.Request = undefined;
    for (0..B) |i| {
        reqs[i] = .{
            .place = @intCast(i),
            .row0 = @intCast(i),
            .rows = 1,
            .pos = 0,
        };
    }

    // 1. Fused `encodeDecode1DispPoolQuant` (quantizing unrounded F32 FWHT output with kUseFastRsqrtExp).
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        _ = try turbonax_gdn.encodeDecode1DispPoolQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .a_in = a_in,
            .b_in = b_in,
            .conv_state = conv_in,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = req_table,
            .xq = xq_fused,
            .xs = xs_fused,
            .conv_out = conv_fused,
            .state_out = state_fused,
            .requests = &reqs,
            .z_off = 8192,
            .eps = eps,
            .floor_s = floor_s,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 2. Exact prompt-form reference: per-request `encodeStepSplit4Decode` -> BF16 `y_ref`
    //    followed by `encodeNormGateUnifiedQuant` (`y_ref`, `qkvz`, `norm_w` -> `xq_ref`, `xs_ref`).
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        for (0..B) |i| {
            var qkv_i = try qs.Tensor.initContiguous(qkvz.mtlBuf(), qkvz.byteOffset() + i * 12288 * 2, null, &.{ 1, 12288 }, .bfloat16);
            qkv_i.owner = qkvz.owner;
            var a_i = try qs.Tensor.initContiguous(a_in.mtlBuf(), a_in.byteOffset() + i * 32 * 2, null, &.{ 1, 32 }, .bfloat16);
            a_i.owner = a_in.owner;
            var b_i = try qs.Tensor.initContiguous(b_in.mtlBuf(), b_in.byteOffset() + i * 32 * 2, null, &.{ 1, 32 }, .bfloat16);
            b_i.owner = b_in.owner;
            var ci_i = try qs.Tensor.initContiguous(conv_in.mtlBuf(), conv_in.byteOffset() + i * 3 * 8192 * 2, null, &.{ 3, 8192 }, .bfloat16);
            ci_i.owner = conv_in.owner;
            var co_i = try qs.Tensor.initContiguous(conv_ref.mtlBuf(), conv_ref.byteOffset() + i * 3 * 8192 * 2, null, &.{ 3, 8192 }, .bfloat16);
            co_i.owner = conv_ref.owner;
            var si_i = try qs.Tensor.initContiguous(state_in.mtlBuf(), state_in.byteOffset() + i * 32 * 128 * 128 * 2, null, &.{ 1, 32, 128, 128 }, .bfloat16);
            si_i.owner = state_in.owner;
            var so_i = try qs.Tensor.initContiguous(state_ref.mtlBuf(), state_ref.byteOffset() + i * 32 * 128 * 128 * 2, null, &.{ 1, 32, 128, 128 }, .bfloat16);
            so_i.owner = state_ref.owner;
            var y_i = try qs.Tensor.initContiguous(y_ref.mtlBuf(), y_ref.byteOffset() + i * 32 * 128 * 2, null, &.{ 1, 32, 128 }, .bfloat16);
            y_i.owner = y_ref.owner;
            _ = try turbonax_gdn.encodeStepSplit4Decode(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = qkv_i,
                .a_in = a_i,
                .b_in = b_i,
                .conv_state = ci_i,
                .state_in = si_i,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .y_out = y_i,
                .conv_out = co_i,
                .state_out = so_i,
            });
        }
        enc.memoryBarrierBuffers();
        _ = try turbonax_gdn.encodeNormGateUnifiedQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_ref,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .xq_out = xq_ref,
            .xs_out = xs_ref,
            .z_off = 8192,
            .eps = eps,
            .floor_s = floor_s,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 3. Red-first BF16-round mutant: `encodeDecode1DispPoolRot` (rounds FWHT output to BF16)
    //    followed by `encodeQuantB256` (BF16 -> INT8). Must disagree with unrounded F32 -> INT8!
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        _ = try turbonax_gdn.encodeDecode1DispPoolRot(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .a_in = a_in,
            .b_in = b_in,
            .conv_state = conv_in,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = req_table,
            .x_rot = x_rot_mut,
            .conv_out = conv_mut,
            .state_out = state_mut,
            .requests = &reqs,
            .z_off = 8192,
            .eps = eps,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x_rot_mut,
            .q = xq_mut,
            .s = xs_mut,
            .variant = .auto,
            .floor_s = floor_s,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Assert 0-ULP exact match between fused `decode_1disp_pool_quant` and prompt-form reference
    // (`conv_out`, `state_out`, `xq`, AND bit-exact `xs`), and kill the BF16-round-before-quant mutant!
    try std.testing.expectEqualSlices(u16, conv_ref.hostSlice(u16).?, conv_fused.hostSlice(u16).?);
    try std.testing.expectEqualSlices(u16, state_ref.hostSlice(u16).?, state_fused.hostSlice(u16).?);
    try std.testing.expectEqualSlices(i8, xq_ref.hostSlice(i8).?, xq_fused.hostSlice(i8).?);
    try std.testing.expectEqualSlices(u32, xs_ref.hostSlice(u32).?, xs_fused.hostSlice(u32).?);

    var xq_mut_diffs: usize = 0;
    for (xq_fused.hostSlice(i8).?, xq_mut.hostSlice(i8).?) |a, b| {
        if (a != b) xq_mut_diffs += 1;
    }
    var xs_mut_diffs: usize = 0;
    for (xs_fused.hostSlice(u32).?, xs_mut.hostSlice(u32).?) |a, b| {
        if (a != b) xs_mut_diffs += 1;
    }
    try std.testing.expect(xq_mut_diffs > 0 and xs_mut_diffs > 0);
    std.debug.print("[qwen4 GROUP_GDN_QUANT R3] PASS: 0-ULP exact vs StepSplit4Decode+NormGateUnifiedQuant (xq/xs/state/conv), BF16-round mutant killed (xq_diffs={d}, xs_diffs={d})\n", .{ xq_mut_diffs, xs_mut_diffs });
}
