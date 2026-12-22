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
    const SHARDS: u32 = 4;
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
        const lm_ws = try arena.allocTensor(&.{ 1, @as(i32, VOCAB) }, .float32);
        const lm_mask = try arena.allocTensor(&.{@as(i32, VOCAB)}, .uint8);
        const lm_ov = try arena.allocTensor(&.{ @as(i32, M), @as(i32, VOCAB / 16) }, .float32);
        const lm_oi = try arena.allocTensor(&.{ @as(i32, M), @as(i32, VOCAB / 16) }, .int32);
        const lm_pm = try arena.allocTensor(&.{ @as(i32, M), @as(i32, SHARDS), 4 }, .float32);
        @memset(lm_wq.hostSlice(i8).?, 5);
        @memset(lm_ws.hostSlice(f32).?, 0.01);
        @memset(lm_mask.hostSlice(u8).?, 0);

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

        // Also test production `f16` x_rot LM-head input (`hint8_decode.zig:1284`)
        const x_rot_f16 = try arena.allocTensor(&.{ @as(i32, M), @as(i32, H) }, .float16);
        @memset(x_rot_f16.hostSlice(u16).?, @bitCast(@as(f16, 0.25)));

        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        const rcpt = try qwen4.routes.gpu_step.executeHint8SingleCmdBufStep(
            &ctx,
            cfg,
            .decode_batch,
            M,
            ple_bind,
            &h8_layers,
            .{
                .argmax = .{
                    .x_rot = x_rot_f16,
                    .wq = lm_wq,
                    .ws = lm_ws,
                    .mask = lm_mask,
                    .out_v = lm_ov,
                    .out_i = lm_oi,
                    .vocab = VOCAB,
                    .has_mask = false,
                    .softcap = 0.0,
                },
                .pmass = lm_pm,
            },
            &tel,
        );
        try std.testing.expectEqual(qwen4.route.ActiveRoute.hint8, rcpt.active_route);
        try std.testing.expectEqual(@as(u32, 1), rcpt.command_buffers);
        try std.testing.expectEqual(@as(u32, 0), rcpt.host_sync_drains);
        try std.testing.expect(rcpt.total_kernel_calls >= 15);
        const top_tok: i32 = @bitCast(lm_pm.hostSlice(f32).?[3]);
        try std.testing.expect(top_tok >= 0 and top_tok < @as(i32, VOCAB));
        std.debug.print("[qwen4 E2E single-CB] routes/hint8 (DET_I32=2, f16 lm_head) PASS: cmd_bufs={d} drains={d} calls={d} gpu_ms={d:.3} top0={d}\n", .{
            rcpt.command_buffers, rcpt.host_sync_drains, rcpt.total_kernel_calls, rcpt.gpu_elapsed_ms, top_tok,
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

        const lm_wq4 = try arena.allocTensor(&.{ @as(i32, VOCAB), @as(i32, H / 2) }, .uint8);
        const lm_ws4 = try arena.allocTensor(&.{ @as(i32, VOCAB), @as(i32, H / 64) }, .float16);
        const lm_mask = try arena.allocTensor(&.{@as(i32, VOCAB)}, .uint8);
        const lm_ov = try arena.allocTensor(&.{ @as(i32, M), @as(i32, VOCAB / 32) }, .float32);
        const lm_oi = try arena.allocTensor(&.{ @as(i32, M), @as(i32, VOCAB / 32) }, .int32);
        const lm_pm = try arena.allocTensor(&.{ @as(i32, M), @as(i32, SHARDS), 4 }, .float32);
        @memset(lm_wq4.hostSlice(u8).?, 0x99);
        @memset(lm_ws4.hostSlice(u16).?, @bitCast(@as(f16, 0.02)));
        @memset(lm_mask.hostSlice(u8).?, 0);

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
                .argmax = .{
                    .x_rot = mixed_out,
                    .wq_q4 = lm_wq4,
                    .ws_q4 = lm_ws4,
                    .mask = lm_mask,
                    .out_v = lm_ov,
                    .out_i = lm_oi,
                    .vocab = VOCAB,
                    .has_mask = false,
                    .softcap = 0.0,
                },
                .pmass = lm_pm,
            },
            &tel,
        );
        try std.testing.expectEqual(qwen4.route.ActiveRoute.oq4e, rcpt.active_route);
        try std.testing.expectEqual(@as(u32, 1), rcpt.command_buffers);
        try std.testing.expectEqual(@as(u32, 0), rcpt.host_sync_drains);
        try std.testing.expect(rcpt.total_kernel_calls >= 19);
        const top_tok: i32 = @bitCast(lm_pm.hostSlice(f32).?[3]);
        try std.testing.expect(top_tok >= 0 and top_tok < @as(i32, VOCAB));
        std.debug.print("[qwen4 E2E single-CB] routes/oq4e PASS: cmd_bufs={d} drains={d} calls={d} gpu_ms={d:.3} top0={d}\n", .{
            rcpt.command_buffers, rcpt.host_sync_drains, rcpt.total_kernel_calls, rcpt.gpu_elapsed_ms, top_tok,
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
    try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_down.weight", .{base}), &.{ 256, 256 }, 0.05);
    try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_up.weight", .{base}), &.{ 256, 256 }, 0.05);
    if (with_inject) {
        try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.block_inject_weight.weight", .{base}), &.{ 4, 256 }, 0.5);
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
            \\  "num_experts": 64,
            \\  "num_experts_per_tok": 4,
            \\  "moe_intermediate_size": 128,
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
            \\  "num_experts": 64,
            \\  "num_experts_per_tok": 4,
            \\  "moe_intermediate_size": 128,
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
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_qkv.weight", .{base}), &.{ 256, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_z.weight", .{base}), &.{ 256, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_a.weight", .{base}), &.{ 256, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_b.weight", .{base}), &.{ 256, 256 }, 0.1);
                if (case.is_hint8) {
                    try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj.weight", .{base}), "I8", &.{ 256, 256 }, 3, 1);
                    try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj.scales", .{base}), &.{ 1, 256 }, 0.01);
                } else {
                    try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj.weight", .{base}), "U32", &.{ 256, 32 }, 0x44, 4);
                    try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj.scales", .{base}), &.{ 256, 4 }, 0.05);
                    try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj.biases", .{base}), &.{ 256, 4 }, 0.01);
                }
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.conv1d.weight", .{base}), &.{ 256, 4 }, 0.2);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.A_log", .{base}), &.{4}, -0.1);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.dt_bias", .{base}), &.{4}, 0.2);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.norm.weight", .{base}), &.{128}, 1.0);
            } else {
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.q_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.k_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.v_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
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

            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.gate.weight", .{base}), &.{ 256, 64 }, 0.1);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert_gate.weight", .{base}), &.{256}, 0.2);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.gate_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.up_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.down_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
            if (case.is_hint8) {
                try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.weight", .{base}), "I8", &.{ 2, 256, 256 }, 3, 1);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.scales", .{base}), &.{ 2, 1, 256 }, 0.01);
                try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.weight", .{base}), "I8", &.{ 2, 256, 256 }, 3, 1);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.scales", .{base}), &.{ 2, 1, 256 }, 0.01);
            } else {
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
                try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.weight", .{base}), &.{ 256, 256 }, 0.1);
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
        try std.testing.expect(vt.prefill(handle, slot, qwen4.vtable.Span(u32).of(&prompt), 0, true, &pf_logits).isOk());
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
    }
}
