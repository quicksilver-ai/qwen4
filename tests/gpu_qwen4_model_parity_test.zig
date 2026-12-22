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
