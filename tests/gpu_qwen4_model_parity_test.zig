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
const turbonax = @import("turbonax");
const qwen4 = @import("qwen4");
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

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| {
        const x: f32 = (r.float(f32) * 2.0 - 1.0) * scale;
        v.* = qs.f32ToBf16(x);
    }
}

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
        const V1DynConvP = extern struct { B: u32, LB: u32, H: u32, KS: u32, GS: u32, STAGE: u32 };
        const V1DynConvRmsP = extern struct { B: u32, LB: u32, H: u32, KS: u32, GS: u32, eps_bits: u32 };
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
            const dp = V1DynConvP{ .B = B, .LB = LB, .H = H, .KS = KS, .GS = GS, .STAGE = stage };
            enc.setPipeline(pso_dc);
            try enc.setTensorReadOnly(x_in, 0);
            try enc.setTensorReadOnly(base_w, 1);
            try enc.setTensorReadOnly(dyn_flat, 2);
            try enc.setTensorReadOnly(res, 3);
            try enc.setTensor(y_v1, 4);
            try enc.setValue(V1DynConvP, &dp, 5);
            try enc.dispatchThreadgroups(.{ (LB * H + 255) / 256, B, 1 }, .{ 256, 1, 1 });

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
            const rp = V1DynConvRmsP{ .B = B, .LB = LB, .H = H, .KS = KS, .GS = GS, .eps_bits = @bitCast(eps) };
            enc.setPipeline(pso_rms);
            try enc.setTensorReadOnly(x_in, 0);
            try enc.setTensorReadOnly(base_w, 1);
            try enc.setTensorReadOnly(dyn_flat, 2);
            try enc.setTensorReadOnly(res, 3);
            try enc.setTensorReadOnly(norm_w, 4);
            try enc.setTensor(res_v1, 5);
            try enc.setTensor(norm_v1, 6);
            try enc.setValue(V1DynConvRmsP, &rp, 7);
            try enc.dispatchThreadgroups(.{ 1, LB, B }, .{ H / 4, 1, 1 });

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

        // Test all 3 formats: BF16 (256 B/row), HINT4L (72 B/row), HINT4XL (76 B/row)
        const formats = [_]struct { fmt: qwen4_model.dispatch.PleRowFormat, row_bytes: usize }{
            .{ .fmt = .bf16, .row_bytes = DIM * 2 },
            .{ .fmt = .hint4l_g16, .row_bytes = 72 },
            .{ .fmt = .hint4xl_g16_m8, .row_bytes = 76 },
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
                    } else {
                        for (row[64..72]) |*m| m.* = r.int(u8);
                        const sc: f32 = 0.01 + r.float(f32) * 0.05;
                        std.mem.writeInt(u32, row[72..76], @bitCast(sc), .little);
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
            }, .{ .total_tokens = TOTAL_TOKS, .n_heads = N_HEADS, .format = fspec.fmt });
            _ = try qwen4_model.dispatch.encodePleGatherDevice(ctx.dev, &ctx.pipelines, &enc, .{
                .table = table_t,
                .ids_2d = ids_2d_t,
                .prev_hist = prev_hist_t,
                .params_i64 = params_t,
                .out = out_dev_t,
            }, .{ .total_tokens = TOTAL_TOKS, .n_heads = N_HEADS, .format = fspec.fmt });
            enc.end();
            _ = try cb.commitAndWait();

            // 1) Host-toks vs Device-ids MUST be 0-ULP bit-identical!
            const h_vs_d = countDiffU16(out_host_t.hostSlice(u16).?, out_dev_t.hostSlice(u16).?);
            std.debug.print("[qwen4_model 0-ULP] ple_gather_{s} (host vs dev): bit_mismatches={d}\n", .{ @tagName(fspec.fmt), h_vs_d });
            try std.testing.expectEqual(@as(usize, 0), h_vs_d);

            // 2) For BF16, also verify exact byte-for-byte match against CPU `NgramHash.rowIds` + table lookup!
            if (fspec.fmt == .bf16) {
                const out_s = out_host_t.hostSlice(u16).?;
                var cpu_bad: usize = 0;
                var lane_ids_u32: [W]u32 = undefined;
                var lane_rows: [W * N_HEADS]i64 = undefined;
                for (0..B) |bi| {
                    for (0..W) |ti| lane_ids_u32[ti] = @intCast(ids_s[bi * W + ti]);
                    const prev_lane = prev_s[bi * (NGRAM_SZ - 1) .. (bi + 1) * (NGRAM_SZ - 1)];
                    nh.rowIds(prev_lane, &lane_ids_u32, &lane_rows);
                    for (0..W) |ti| {
                        const t_flat = bi * W + ti;
                        for (0..N_HEADS) |h| {
                            const row_id: usize = @intCast(lane_rows[ti * N_HEADS + h]);
                            const row_u16 = std.mem.bytesAsSlice(u16, raw_bytes[row_id * fspec.row_bytes .. (row_id + 1) * fspec.row_bytes]);
                            const got = out_s[(t_flat * N_HEADS + h) * DIM .. (t_flat * N_HEADS + h + 1) * DIM];
                            cpu_bad += countDiffU16(row_u16, got);
                        }
                    }
                }
                std.debug.print("[qwen4_model 0-ULP] ple_gather_bf16 vs CPU NgramHash oracle: bit_mismatches={d}\n", .{cpu_bad});
                try std.testing.expectEqual(@as(usize, 0), cpu_bad);
            }
        }
    }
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
    const qsa_ids = try arena.allocTensor(&.{ @as(i32, M), 8 }, .int32);
    fillBf16(qsa_q.hostSlice(u16).?, 0xE2E0_0020, 0.4);
    fillBf16(qsa_k.hostSlice(u16).?, 0xE2E0_0021, 0.4);

    // Router (`MODE 27` F32 scores + sg_logit)
    const r_wr = try arena.allocTensor(&.{ @as(i32, H), @as(i32, E) }, .bfloat16);
    const r_wsg = try arena.allocTensor(&.{@as(i32, H)}, .bfloat16);
    const r_inds = try arena.allocTensor(&.{@as(i32, M * TOPK)}, .uint32);
    const r_scores = try arena.allocTensor(&.{@as(i32, M * TOPK)}, .float32);
    const r_sg = try arena.allocTensor(&.{@as(i32, M)}, .float32);
    fillBf16(r_wr.hostSlice(u16).?, 0xE2E0_0030, 0.3);
    fillBf16(r_wsg.hostSlice(u16).?, 0xE2E0_0031, 0.3);
    const router_spec: turbonax.nax_int8.moe_router.DecodeRouterSpec = .{
        .x_in = mixed_out,
        .w_r = r_wr,
        .w_sg = r_wsg,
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

        const r_sg_bf = try arena.allocTensor(&.{@as(i32, M)}, .bfloat16);
        const r_sc_bf = try arena.allocTensor(&.{@as(i32, M * TOPK)}, .bfloat16);
        const h8_router: turbonax.nax_int8.moe_router.DecodeRouterSpec = .{
            .x_in = mixed_out,
            .w_r = r_wr,
            .w_sg = r_wsg,
            .inds = r_inds,
            .scores = r_sc_bf,
            .sg_logit = r_sg_bf,
            .topk = TOPK,
        };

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
        std.debug.print("[qwen4 E2E single-CB] routes/hint8 (DET_I32=2, hint8_gemv lm_head) PASS: cmd_bufs={d} drains={d} calls={d} gpu_ms={d:.3} top0={d}\n", .{
            rcpt.command_buffers, rcpt.host_sync_drains, rcpt.total_kernel_calls, rcpt.gpu_elapsed_ms, best_tok,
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
        std.debug.print("[qwen4 E2E single-CB] routes/hint8 (served DET_I32=5 prefill) PASS: cmd_bufs={d} drains={d} calls={d} gpu_ms={d:.3}\n", .{
            rcpt5.command_buffers, rcpt5.host_sync_drains, rcpt5.total_kernel_calls, rcpt5.gpu_elapsed_ms,
        });
    }

    // 2. Live single-CommandBuffer `routes/oq4e` step
    {
        const sigtab = try arena.allocTensor(&.{65536}, .bfloat16);
        turbonax.nax_bf16.sigtab_gates.buildSigtabHostBf16(sigtab.hostSlice(u16).?[0..65536]);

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
        std.debug.print("[qwen4 E2E single-CB] routes/oq4e PASS: cmd_bufs={d} drains={d} calls={d} gpu_ms={d:.3} top0={d}\n", .{
            rcpt.command_buffers, rcpt.host_sync_drains, rcpt.total_kernel_calls, rcpt.gpu_elapsed_ms, best_tok,
        });

        // Red-first CallTelemetry check: empty telemetry MUST fail closed!
        const empty_tel: qwen4.call_telemetry.CallTelemetry = .{};
        const plan = try qwen4.routes.forward_plan.planStep(cfg, .oq4e, .decode_batch, M, true);
        try std.testing.expectError(error.InsufficientHotPathCalls, plan.expected_calls.verify(&empty_tel));
    }
}

const SynthTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    bytes: []u8,
};

fn writeSyntheticSafetensors(alloc: std.mem.Allocator, io: std.Io, path: []const u8, tensors: []const SynthTensor) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(alloc);
    try hdr.append(alloc, '{');
    var offset: u64 = 0;
    for (tensors, 0..) |t, i| {
        if (i > 0) try hdr.append(alloc, ',');
        const end = offset + t.bytes.len;
        var sb: [128]u8 = undefined;
        var s_len: usize = 0;
        for (t.shape, 0..) |d, di| {
            const part = try std.fmt.bufPrint(sb[s_len..], "{s}{d}", .{ if (di > 0) "," else "", d });
            s_len += part.len;
        }
        const entry = try std.fmt.allocPrint(alloc, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{
            t.name, t.dtype, sb[0..s_len], offset, end,
        });
        defer alloc.free(entry);
        try hdr.appendSlice(alloc, entry);
        offset = end;
    }
    try hdr.append(alloc, '}');

    const total = 8 + hdr.items.len + @as(usize, @intCast(offset));
    const buf = try alloc.alloc(u8, total);
    defer alloc.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.items.len, .little);
    @memcpy(buf[8 .. 8 + hdr.items.len], hdr.items);
    var pos = 8 + hdr.items.len;
    for (tensors) |t| {
        @memcpy(buf[pos .. pos + t.bytes.len], t.bytes);
        pos += t.bytes.len;
    }
    const cwd = std.Io.Dir.cwd();
    const f = try cwd.createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, buf);
}

fn addSynthTensor(
    alloc: std.mem.Allocator,
    list: *std.ArrayList(SynthTensor),
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    fill_byte: u8,
    elem_bytes: usize,
) !void {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const data = try alloc.alloc(u8, elems * elem_bytes);
    @memset(data, fill_byte);
    try list.append(alloc, .{
        .name = try alloc.dupe(u8, name),
        .dtype = dtype,
        .shape = try alloc.dupe(u64, shape),
        .bytes = data,
    });
}

fn addSynthF32Tensor(
    alloc: std.mem.Allocator,
    list: *std.ArrayList(SynthTensor),
    name: []const u8,
    shape: []const u64,
    val: f32,
) !void {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const data = try alloc.alloc(u8, elems * 4);
    for (std.mem.bytesAsSlice(f32, data)) |*v| v.* = val;
    try list.append(alloc, .{
        .name = try alloc.dupe(u8, name),
        .dtype = "F32",
        .shape = try alloc.dupe(u64, shape),
        .bytes = data,
    });
}

fn addSynthBf16Tensor(
    alloc: std.mem.Allocator,
    list: *std.ArrayList(SynthTensor),
    name: []const u8,
    shape: []const u64,
    val: f32,
) !void {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const data = try alloc.alloc(u8, elems * 2);
    const bits = qs.f32ToBf16(val);
    for (std.mem.bytesAsSlice(u16, data)) |*v| v.* = bits;
    try list.append(alloc, .{
        .name = try alloc.dupe(u8, name),
        .dtype = "BF16",
        .shape = try alloc.dupe(u64, shape),
        .bytes = data,
    });
}

fn addSynthF16Tensor(
    alloc: std.mem.Allocator,
    list: *std.ArrayList(SynthTensor),
    name: []const u8,
    shape: []const u64,
    val: f16,
) !void {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const data = try alloc.alloc(u8, elems * 2);
    const bits: u16 = @bitCast(val);
    for (std.mem.bytesAsSlice(u16, data)) |*v| v.* = bits;
    try list.append(alloc, .{
        .name = try alloc.dupe(u8, name),
        .dtype = "F16",
        .shape = try alloc.dupe(u64, shape),
        .bytes = data,
    });
}

fn addSynthHcBlock(alloc: std.mem.Allocator, list: *std.ArrayList(SynthTensor), base: []const u8, with_inject: bool) !void {
    var kb: [256]u8 = undefined;
    try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.hc_norm.weight", .{base}), &.{ 4, 256 }, 1.0);
    try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_down.weight", .{base}), &.{ 64, 1024 }, 0.05);
    try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_up.weight", .{base}), &.{ 1024, 64 }, 0.05);
    if (with_inject) {
        try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.block_inject_weight.weight", .{base}), &.{ 4, 1024 }, 0.5);
    }
}

fn noopLog(_: *anyopaque, _: u8, _: qwen4.vtable.Str) callconv(.c) void {}
fn noopWake(_: *anyopaque) callconv(.c) void {}

test "qwen4 C-ABI qs_model_vtable_v1 live GPU E2E over real SafeTensors checkpoints (BOTH routes/hint8 AND routes/oq4e)" {
    var probe_ctx = try qs.Context.init(std.testing.allocator);
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const alloc = std.testing.allocator;
    const vt = qwen4.vtable.qs_model_vtable_v1();

    for ([_]struct { is_hint8: bool, dir: []const u8, cfg_json: []const u8, opts_json: []const u8 }{
        .{
            .is_hint8 = true,
            .dir = ".zig-cache/test-qwen4-vtable-e2e-hint8",
            .cfg_json =
            \\{
            \\  "model_type": "qwen4_moe",
            \\  "vocab_size": 512,
            \\  "hidden_size": 256,
            \\  "num_hidden_layers": 2,
            \\  "num_attention_heads": 4,
            \\  "num_key_value_heads": 2,
            \\  "head_dim": 64,
            \\  "full_attention_interval": 2,
            \\  "hc_count": 4,
            \\  "hc_lowrank": 64,
            \\  "num_experts": 8,
            \\  "num_experts_per_tok": 2,
            \\  "moe_intermediate_size": 256,
            \\  "shared_expert_intermediate_size": 256,
            \\  "hint8_quant": { "block_size": 256, "hadamard": 256 }
            \\}
            ,
            .opts_json = "{\"route\":\"hint8\"}",
        },
        .{
            .is_hint8 = false,
            .dir = ".zig-cache/test-qwen4-vtable-e2e-oq4e",
            .cfg_json =
            \\{
            \\  "model_type": "qwen4_moe",
            \\  "vocab_size": 512,
            \\  "hidden_size": 256,
            \\  "num_hidden_layers": 2,
            \\  "num_attention_heads": 4,
            \\  "num_key_value_heads": 2,
            \\  "head_dim": 64,
            \\  "full_attention_interval": 2,
            \\  "hc_count": 4,
            \\  "hc_lowrank": 64,
            \\  "num_experts": 8,
            \\  "num_experts_per_tok": 2,
            \\  "moe_intermediate_size": 256,
            \\  "shared_expert_intermediate_size": 256,
            \\  "quantization": { "bits": 4, "group_size": 64 }
            \\}
            ,
            .opts_json = "{\"route\":\"oq4e\"}",
        },
    }) |case| {
        try cwd.createDirPath(io, case.dir);
        defer cwd.deleteTree(io, case.dir) catch {};

        const cfg_path = try std.fs.path.join(alloc, &.{ case.dir, "config.json" });
        defer alloc.free(cfg_path);
        const cf = try cwd.createFile(io, cfg_path, .{ .truncate = true });
        try cf.writeStreamingAll(io, case.cfg_json);
        cf.close(io);

        var tensors: std.ArrayList(SynthTensor) = .empty;
        defer {
            for (tensors.items) |t| {
                alloc.free(t.name);
                alloc.free(t.shape);
                alloc.free(t.bytes);
            }
            tensors.deinit(alloc);
        }

        try addSynthBf16Tensor(alloc, &tensors, "model.embed_tokens.weight", &.{ 512, 256 }, 0.25);
        if (case.is_hint8) {
            try addSynthTensor(alloc, &tensors, "lm_head.weight", "I8", &.{ 512, 256 }, 5, 1);
            try addSynthF32Tensor(alloc, &tensors, "lm_head.scales", &.{ 1, 512 }, 0.01);
        } else {
            try addSynthTensor(alloc, &tensors, "lm_head.weight", "U32", &.{ 512, 32 }, 0x33, 4);
            try addSynthF16Tensor(alloc, &tensors, "lm_head.scales", &.{ 512, 4 }, 0.02);
            try addSynthF16Tensor(alloc, &tensors, "lm_head.biases", &.{ 512, 4 }, 0.01);
        }
        try addSynthHcBlock(alloc, &tensors, "model.hyper_connection_mixer", false);

        for (0..2) |li| {
            var lb: [128]u8 = undefined;
            const base = try std.fmt.bufPrint(&lb, "model.layers.{d}", .{li});
            var kb: [256]u8 = undefined;
            try addSynthHcBlock(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.attn_hyper_connection", .{base}), true);
            try addSynthHcBlock(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp_hyper_connection", .{base}), true);

            if (li == 0) {
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_qkv.weight", .{base}), &.{ 512, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_z.weight", .{base}), &.{ 256, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_a.weight", .{base}), &.{ 4, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_b.weight", .{base}), &.{ 4, 256 }, 0.1);
                if (case.is_hint8) {
                    try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj.weight", .{base}), "I8", &.{ 256, 256 }, 3, 1);
                    try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj.scales", .{base}), &.{ 1, 256 }, 0.01);
                } else {
                    try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj.weight", .{base}), "U32", &.{ 256, 32 }, 0x44, 4);
                    try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj.scales", .{base}), &.{ 256, 4 }, 0.05);
                    try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj.biases", .{base}), &.{ 256, 4 }, 0.01);
                }
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.conv1d.weight", .{base}), &.{ 512, 4 }, 0.2);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.A_log", .{base}), &.{4}, -0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.dt_bias", .{base}), &.{4}, 0.2);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.norm.weight", .{base}), &.{64}, 1.0);
            } else {
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.q_proj.weight", .{base}), &.{ 512, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.k_proj.weight", .{base}), &.{ 128, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.v_proj.weight", .{base}), &.{ 128, 256 }, 0.1);
                if (case.is_hint8) {
                    try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.o_proj.weight", .{base}), "I8", &.{ 256, 256 }, 3, 1);
                    try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.o_proj.scales", .{base}), &.{ 1, 256 }, 0.01);
                } else {
                    try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.o_proj.weight", .{base}), "U32", &.{ 256, 32 }, 0x44, 4);
                    try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.o_proj.scales", .{base}), &.{ 256, 4 }, 0.05);
                    try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.o_proj.biases", .{base}), &.{ 256, 4 }, 0.01);
                }
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.q_norm.weight", .{base}), &.{64}, 1.0);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.k_norm.weight", .{base}), &.{64}, 1.0);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.indexer.index_qk_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.indexer.q_layernorm.weight", .{base}), &.{128}, 1.0);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.indexer.k_layernorm.weight", .{base}), &.{128}, 1.0);
            }

            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.gate.weight", .{base}), &.{ 8, 256 }, 0.1);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert_gate.weight", .{base}), &.{256}, 0.2);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.gate_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.up_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.down_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
            if (case.is_hint8) {
                try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.weight", .{base}), "I8", &.{ 8, 512, 256 }, 3, 1);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.scales", .{base}), &.{ 8, 1, 512 }, 0.01);
                try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.weight", .{base}), "I8", &.{ 8, 256, 256 }, 3, 1);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.scales", .{base}), &.{ 8, 1, 256 }, 0.01);
            } else {
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.weight", .{base}), &.{ 8, 512, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.weight", .{base}), &.{ 8, 256, 256 }, 0.1);
            }
        }

        const st_path = try std.fs.path.join(alloc, &.{ case.dir, "model.safetensors" });
        defer alloc.free(st_path);
        try writeSyntheticSafetensors(alloc, io, st_path, tensors.items);

        var dummy_ctx: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
        var probe_v: qwen4.vtable.Verdict = .{};
        try std.testing.expect(vt.probe(qwen4.vtable.Str.of(case.dir), qwen4.vtable.Str.of(case.cfg_json), &probe_v));

        const open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(case.dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(case.cfg_json),
            .context = 256,
            .max_concurrent = 2,
            .memory_budget = 512 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of(case.opts_json),
            .host = &host,
        };
        var info: qwen4.vtable.QsModelInfo = .{};
        var ov: qwen4.vtable.Verdict = .{};
        const handle = vt.open(&open_req, &info, &ov) orelse {
            std.debug.print("[qwen4 C-ABI E2E] open failed: code={s} why={s}\n", .{ @tagName(ov.code), ov.why.slice() });
            return error.TestUnexpectedResult;
        };
        defer vt.close(handle);
        try std.testing.expect(ov.isOk());
        try std.testing.expect(std.mem.indexOf(u8, info.startup.slice(), "gpu=metal4-kgdag") != null);

        var slot: u32 = 99;
        var cached: u32 = 99;
        const prompt = [_]u32{ 10, 20, 30, 40 };
        const hint: qwen4.vtable.CacheHint = .{};
        try std.testing.expect(vt.alloc_slot(handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &slot, &cached).isOk());
        defer vt.free_slot(handle, slot, false, 0);

        // 1. Prefill (4 tokens, single CB)
        var pf_logits: qwen4.vtable.QsLogitsView = .{};
        const pf_v = vt.prefill(handle, slot, qwen4.vtable.Span(u32).of(&prompt), 0, true, &pf_logits);
        if (!pf_v.isOk()) {
            std.debug.print("[qwen4 C-ABI E2E] route={s} prefill failed: code={s} why={s}\n", .{ if (case.is_hint8) "hint8" else "oq4e", @tagName(pf_v.code), pf_v.why.slice() });
        }
        try std.testing.expect(pf_v.isOk());
        try std.testing.expectEqual(@as(u32, 512), pf_logits.len);
        const pf_s: [*]const f32 = @ptrCast(@alignCast(pf_logits.ptr.?));
        for (0..512) |vi| try std.testing.expect(std.math.isFinite(pf_s[vi]));

        // 2. Decode step (1 token, single CB)
        const d_slots = [_]u32{slot};
        const d_toks = [_]u32{41};
        var d_logits = [_]qwen4.vtable.QsLogitsView{.{}};
        try std.testing.expect(vt.decode_step(handle, qwen4.vtable.Span(u32).of(&d_slots), qwen4.vtable.Span(u32).of(&d_toks), &d_logits).isOk());
        try std.testing.expectEqual(@as(u32, 512), d_logits[0].len);

        // 3. Speculative linear-chain verify_step (root + 3 drafts = 4 tokens, single CB)
        const drafts = [_]u32{ 42, 43, 44 };
        var v_logits = [_]qwen4.vtable.QsLogitsView{ .{}, .{}, .{}, .{} };
        try std.testing.expect(vt.verify_step.?(handle, slot, 41, qwen4.vtable.Span(u32).of(&drafts), &v_logits).isOk());
        for (v_logits) |vl| {
            try std.testing.expectEqual(@as(u32, 512), vl.len);
            const vs: [*]const f32 = @ptrCast(@alignCast(vl.ptr.?));
            try std.testing.expect(std.math.isFinite(vs[0]));
        }

        // 4. Rewind + real memory_stats + single-CB telemetry report_json
        try std.testing.expect(vt.rewind_slot(handle, slot, 5).isOk());
        var mem: qwen4.vtable.Memory = .{};
        vt.memory_stats(handle, &mem);
        try std.testing.expect(mem.active > 0 and mem.peak >= mem.active);

        var metrics: qwen4.vtable.Str = .{};
        vt.report_json.?(handle, .metrics, &metrics);
        try std.testing.expect(std.mem.indexOf(u8, metrics.slice(), "\"cmd_bufs\":1,\"drains\":0") != null);
        std.debug.print("[qwen4 C-ABI SafeTensors GPU E2E] route={s} PASS: active_bytes={d} metrics={s}\n", .{
            if (case.is_hint8) "hint8" else "oq4e", mem.active, metrics.slice(),
        });

        // 5. Verify exported `qs_engine_v1` own-thread lifecycle (`qsrv --engine qwen4` ABI)
        {
            const eng = qwen4.engine_entry.qs_engine_get_v1();
            var e_info: qwen4.engine_entry.Info = .{};
            var e_v: qwen4.engine_entry.Verdict = .{};
            const eh = eng.open(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
            defer eng.close(eh);
            try std.testing.expect(e_v.isOk());
            try std.testing.expectEqual(@as(u32, 512), e_info.vocab_size);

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
                        .tokens => st.n_tokens += @intCast(ev.tokens.len),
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
            try std.testing.expect(eng.submit(eh, 7, &req, .{ .ctx = @ptrCast(&ss), .event = SinkState.onEvent }).isOk());
            ss.mu.lockUncancelable(io);
            while (!ss.got_finished) ss.cond.waitUncancelable(io, &ss.mu);
            ss.mu.unlock(io);
            try std.testing.expect(ss.got_prefilled);
            try std.testing.expectEqual(@as(u32, 3), ss.n_tokens);
            try std.testing.expectEqual(qwen4.engine_entry.Reason.length, ss.finish_reason);
            std.debug.print("[qwen4 qs_engine_v1 E2E] route={s} PASS: prefilled=true emitted={d}\n", .{
                if (case.is_hint8) "hint8" else "oq4e", ss.n_tokens,
            });
        }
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
            const want_g = -@exp(al) * qwen4.qwen4_math_ref.softplusF64(av + dtv);
            const bv = qwen4.qwen4_math_ref.bf16ToF64(b_in.hostSlice(u16).?[idx]);
            const want_beta = qwen4.qwen4_math_ref.sigmoidF64(bv);
            try std.testing.expect(@abs(@as(f64, g_out.hostSlice(f32).?[idx]) - want_g) < 1e-5);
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
    try qwen4.routes.forward_dataflow.encodeHcRead(ctx.dev, &ctx.pipelines, &enc, h_in, .{
        .hc_norm = hc_norm,
        .down = .{ .bf16 = w_down_gpu },
        .up = .{ .bf16 = w_up_gpu },
        .inject = .{ .bf16 = w_inj_gpu },
    }, eps, mixed_out, inj_out, hc_sc);
    try qwen4.routes.forward_dataflow.encodeHcWrite(ctx.dev, &ctx.pipelines, &enc, h_in, branch_out, inj_out, h_next_out, hc_sc.add4);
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
    const router = try arena.allocTensor(&.{ h, e_cnt }, .bfloat16);
    fillBf16(router.hostSlice(u16).?, seed + 1, 0.05);
    const sg = try arena.allocTensor(&.{ 1, h }, .bfloat16);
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
        .router = .{ .bf16 = router },
        .experts = .{ .hint8 = .{ .gu_w = gu_w, .gu_s = gu_s, .dn_w = dn_w, .dn_s = dn_s } },
        .shared_gate = try makeTinyHint8Linear(arena, sh_inter, h, seed + 10),
        .shared_up = try makeTinyHint8Linear(arena, sh_inter, h, seed + 11),
        .shared_down = try makeTinyHint8Linear(arena, h, sh_inter, seed + 12),
        .shared_expert_gate = .{ .bf16 = sg },
    };
}

const TinyQwen4Fixture = struct {
    cfg: qwen4.config.Config,
    weights_arena: qs.Arena,
    state_arena: qs.Arena,
    scratch_arena: qs.Arena,
    weights: qwen4.model_weights.LoadedQwen4Weights,
    slot: qwen4.routes.forward_dataflow.SlotDataflowState,

    fn init(ctx: *qs.Context, allocator: std.mem.Allocator) !TinyQwen4Fixture {
        const cfg_json =
            \\{"model_type":"qwen4_moe","text_config":{"vocab_size":512,"hidden_size":256,"num_hidden_layers":2,
            \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":4096,
            \\"full_attention_interval":2,"hc_count":4,"hc_lowrank":64,"num_experts":16,"num_experts_per_tok":4,
            \\"moe_intermediate_size":256,"shared_expert_intermediate_size":256,
            \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4},
            \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
        ;
        const cfg = try qwen4.config.parseConfigJson(allocator, cfg_json);

        const H: i32 = 256;
        const HC: i32 = 4;
        const LR: i32 = 64;
        const VOCAB: i32 = 512;
        const HQ: i32 = 16;
        const HKV: i32 = 2;
        const HD: i32 = 256;
        const GDN_HK: i32 = 2;
        const GDN_HV: i32 = 4;
        const GDN_DK: i32 = 128;
        const GDN_CK: i32 = 4;
        const QKV_DIM: i32 = (2 * GDN_HK + GDN_HV) * GDN_DK;
        const VAL_DIM: i32 = GDN_HV * GDN_DK;
        const QSA_NH: i32 = 4;
        const QSA_HD: i32 = 128;
        const QSA_BLK: u32 = 4;
        const CTX_WIN: u32 = 4096;
        const QSA_NB: u32 = CTX_WIN / QSA_BLK;

        var weights_arena = try ctx.createArena(64 * 1024 * 1024);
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
            .moe = try makeTinyMoeBlock(&weights_arena, H, 16, 256, 256, 0xB140),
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
            .moe = try makeTinyMoeBlock(&weights_arena, H, 16, 256, 256, 0xB240),
        };

        var state_arena = try ctx.createArena(32 * 1024 * 1024);
        errdefer state_arena.deinit();

        const gdn_states = try allocator.alloc(qs.Tensor, 1);
        const gdn_convs = try allocator.alloc(qs.Tensor, 1);
        const kv_ks = try allocator.alloc(qs.Tensor, 1);
        const kv_vs = try allocator.alloc(qs.Tensor, 1);
        const qsa_pools = try allocator.alloc(qs.Tensor, 1);
        const qsa_tails = try allocator.alloc(qs.Tensor, 1);
        const qsa_tlens = try allocator.alloc(u32, 1);
        const qsa_nbs = try allocator.alloc(u32, 1);
        qsa_tlens[0] = 0;
        qsa_nbs[0] = 0;

        gdn_states[0] = try state_arena.allocTensor(&.{ 1, GDN_HV, GDN_DK, GDN_DK }, .float32);
        @memset(gdn_states[0].hostSlice(f32).?, 0.0);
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
            qwen4.metal_executor.MAX_PREFILL_CHUNK,
            qwen4.metal_executor.MAX_STEP_TOKENS,
            @intCast(GDN_HV),
            @intCast(GDN_HK),
            @intCast(GDN_DK),
            256,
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
                .embed_tokens = emb,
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
        @memset(self.slot.gdn_states[0].hostSlice(f32).?, 0.0);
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
            &ctx,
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
        &ctx,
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
        const sig: f32 = if (g_signed >= 0.0)
            1.0 / (1.0 + @exp(-g_signed))
        else
            @exp(g_signed) / (1.0 + @exp(g_signed));
        const expected = qs.f32ToBf16(sig);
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
    const bad_idx_qk = try fx.weights_arena.allocTensor(&.{ 128, 256 }, .bfloat16);
    fx.weights.layers[1].attn.full.idx_qk = .{ .bf16 = bad_idx_qk };
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    const bad_toks = [_]u32{ 1, 2, 3, 4 };
    try std.testing.expectError(error.InvalidShape, qwen4.routes.forward_dataflow.executeForwardStep(
        &ctx,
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

    // 2. Inject a mid-encoding error AFTER beginCommandBuffer/beginCompute and scratch bindings:
    // replace layer 1 o_proj with a wrong input dimension so encodeLinear returns InvalidShape mid-CB.
    const saved_o_proj = fx.weights.layers[1].attn.full.o_proj;
    const bad_w = try fx.weights_arena.allocTensor(&.{ 256, 256 }, .bfloat16);
    fx.weights.layers[1].attn.full.o_proj = .{ .bf16 = bad_w };

    const fail_res = qwen4.routes.forward_dataflow.executeForwardStep(
        &ctx,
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
        &ctx,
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
