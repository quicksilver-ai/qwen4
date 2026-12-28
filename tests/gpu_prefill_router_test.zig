// SPDX-License-Identifier: Apache-2.0
//! GPU parity tests for `serve.engine_options.prefill_router` (`#21`):
//! - Default (`bf16`) matches stock BF16 routing (`encodeStockRouting`) bit-for-bit on both
//!   HINT4L (`M=32, 65, 512`) and HINT8 (`M=32, 65`) packs with zero INT8 router copy at load.
//! - Override (`int8`) switches to the INT8 prefill router and produces distinct expert choices
//!   on planted near-tie router weights while keeping `rt_jit == 0` under both modes.

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_quant = @import("turbonax_quant");
const qwen4 = @import("qwen4");

fn splitmix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    for (dst, 0..) |*v, i| {
        const r: i32 = @intCast(splitmix64(seed +% @as(u64, i)) % 2001);
        v.* = qs.f32ToBf16(@as(f32, @floatFromInt(r - 1000)) / 1000.0 * scale);
    }
}

test "qwen4 #21 GPU parity: prefill_router default=bf16 matches stock routing on HINT4L and HINT8, override=int8 switches path (rt_jit==0)" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    const warmed = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8);
    try std.testing.expect(warmed > 0);
    const rt_before = ctx.dev.runtimeCompileCount();

    const H_U32: u32 = 2048;
    const E_U32: u32 = 256;
    const TOPK: u32 = 8;
    const VOCAB_U32: u32 = 256;

    const PackKind = enum { hint4l, hint8 };
    const Helpers = struct {
        fn allocH8(a: *qs.Arena, out_d: i32, in_d: i32, seed: u64, scale: f32) !qwen4.model_weights.LinearTensor {
            const wq = try a.allocTensor(&.{ out_d, in_d }, .int8);
            const ws = try a.allocTensor(&.{ @divExact(in_d, 256), out_d }, .float32);
            for (wq.hostSlice(i8).?, 0..) |*v, i| {
                const r: i32 = @intCast(splitmix64(seed +% @as(u64, i)) % 61);
                v.* = @intCast(r - 30);
            }
            @memset(ws.hostSlice(f32).?, scale);
            return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
        }
        fn allocBf(a: *qs.Arena, d0: i32, d1: i32, seed: u64, scale: f32) !qwen4.model_weights.LinearTensor {
            const t = try a.allocTensor(&.{ d0, d1 }, .bfloat16);
            fillBf16(t.hostSlice(u16).?, seed, scale);
            return .{ .bf16 = t };
        }
        fn fillBf16Const(t: qs.Tensor, val: f32) void {
            @memset(t.hostSlice(u16).?, qs.f32ToBf16(val));
        }
    };

    const pack_cases = [_]struct { kind: PackKind, ms: []const u32 }{
        .{ .kind = .hint4l, .ms = &.{ 32, 65, 512 } },
        .{ .kind = .hint8, .ms = &.{ 32, 65 } },
    };

    for (pack_cases) |pc| {
        const is_h4l = pc.kind == .hint4l;
        const cfg: qwen4.config.Config = .{
            .vocab_size = VOCAB_U32,
            .hidden_size = H_U32,
            .num_hidden_layers = 1,
            .num_attention_heads = 16,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .max_position_embeddings = 4096,
            .full_attention_interval = 4,
            .rms_norm_eps = 1e-6,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = false,
            .num_experts = E_U32,
            .num_experts_per_tok = TOPK,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .gdn_state_f32 = qwen4.config.gdnStateF32ForTrunk(.hint8),
            .qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 },
            .hint8 = .{ .enabled = true, .is_hint4l_experts = is_h4l, .block_size = 256, .hadamard = 256 },
        };

        // INT8 experts alone take 768 MiB (256 x (1024 x 2048 + 2048 x 512)); the rest is under 128 MiB.
        var w_arena = try ctx.createArena(1024 * 1024 * 1024);
        defer w_arena.deinit();

        const makeHc = struct {
            fn f(a: *qs.Arena, seed: u64, with_inj: bool) !qwen4.model_weights.HcTensorBlock {
                const norm = try a.allocTensor(&.{ 4, 2048 }, .bfloat16);
                Helpers.fillBf16Const(norm, 1.0);
                const up_lin = try Helpers.allocH8(a, 8192, 256, seed + 2, 0.004);
                const up_jhs_q = try a.allocTensor(&.{ 2048, 4, 256 }, .int8);
                const up_jhs_s = try a.allocTensor(&.{ 2048, 4 }, .float32);
                const src_q = up_lin.hint8.w_q.hostSlice(i8).?;
                const src_s = up_lin.hint8.w_s.hostSlice(f32).?;
                const dst_q = up_jhs_q.hostSlice(i8).?;
                const dst_s = up_jhs_s.hostSlice(f32).?;
                for (0..4) |s_idx| {
                    for (0..2048) |h_idx| {
                        const row = s_idx * 2048 + h_idx;
                        @memcpy(dst_q[(h_idx * 4 + s_idx) * 256 ..][0..256], src_q[row * 256 ..][0..256]);
                        dst_s[h_idx * 4 + s_idx] = src_s[row];
                    }
                }
                const inj_lin = if (with_inj) try Helpers.allocBf(a, 4, 8192, seed + 3, 0.05) else null;
                var inj_t: ?qwen4.quickweights.WeightKN = null;
                if (inj_lin) |il| {
                    const it = try a.allocTensor(&.{ 8192, 4 }, .bfloat16);
                    const s_bf = il.bf16.hostSlice(u16).?;
                    const d_bf = it.hostSlice(u16).?;
                    for (0..4) |s_idx| {
                        for (0..8192) |k_idx| d_bf[k_idx * 4 + s_idx] = s_bf[s_idx * 8192 + k_idx];
                    }
                    inj_t = .{ .raw = it };
                }
                return .{
                    .hc_norm = norm,
                    .down = try Helpers.allocH8(a, 256, 8192, seed + 1, 0.004),
                    .up = up_lin,
                    .inject = inj_lin,
                    .up_jhs_q = up_jhs_q,
                    .up_jhs_s = up_jhs_s,
                    .inject_t = inj_t,
                };
            }
        }.f;

        const qkv_lin = try Helpers.allocH8(&w_arena, 8192, 2048, 0x2101, 0.004);
        const z_lin = try Helpers.allocH8(&w_arena, 4096, 2048, 0x2102, 0.004);
        const qkvz_lin = try Helpers.allocH8(&w_arena, 12288, 2048, 0x2101, 0.004);
        @memcpy(qkvz_lin.hint8.w_q.hostSlice(i8).?[0 .. 8192 * 2048], qkv_lin.hint8.w_q.hostSlice(i8).?);
        @memcpy(qkvz_lin.hint8.w_q.hostSlice(i8).?[8192 * 2048 ..], z_lin.hint8.w_q.hostSlice(i8).?);
        const a_lin = try Helpers.allocBf(&w_arena, 32, 2048, 0x2103, 0.05);
        const b_lin = try Helpers.allocBf(&w_arena, 32, 2048, 0x2104, 0.05);
        const ab_lin = try Helpers.allocBf(&w_arena, 64, 2048, 0x2103, 0.05);
        @memcpy(ab_lin.bf16.hostSlice(u16).?[0 .. 32 * 2048], a_lin.bf16.hostSlice(u16).?);
        @memcpy(ab_lin.bf16.hostSlice(u16).?[32 * 2048 ..], b_lin.bf16.hostSlice(u16).?);
        const ab_t = try w_arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
        for (0..64) |r| {
            for (0..2048) |k| ab_t.hostSlice(u16).?[k * 64 + r] = ab_lin.bf16.hostSlice(u16).?[r * 2048 + k];
        }
        const conv1d_w = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        fillBf16(conv1d_w.hostSlice(u16).?, 0x2105, 0.1);
        const a_log = try w_arena.allocTensor(&.{32}, .float32);
        const a_log_bf16 = try w_arena.allocTensor(&.{32}, .bfloat16);
        const dt_bias = try w_arena.allocTensor(&.{32}, .bfloat16);
        const gdn_norm = try w_arena.allocTensor(&.{128}, .bfloat16);
        @memset(a_log.hostSlice(f32).?, -1.0);
        Helpers.fillBf16Const(a_log_bf16, -1.0);
        Helpers.fillBf16Const(dt_bias, 0.1);
        Helpers.fillBf16Const(gdn_norm, 1.0);
        const gdn_block: qwen4.model_weights.GdnTensorBlock = .{
            .in_proj_qkv = qkv_lin,
            .in_proj_z = z_lin,
            .in_proj_a = a_lin,
            .in_proj_b = b_lin,
            .in_proj_qkvz = qkvz_lin,
            .in_proj_ab = ab_lin,
            .in_proj_ab_t = .{ .raw = ab_t },
            .out_proj = try Helpers.allocH8(&w_arena, 2048, 4096, 0x2106, 0.004),
            .conv1d_w = conv1d_w,
            .a_log = a_log,
            .a_log_bf16 = a_log_bf16,
            .dt_bias = dt_bias,
            .norm_w = gdn_norm,
        };

        // Router weights with block-0 outliers so per-256-block INT8 quantization coarsens small
        // entries and creates genuine top-8 flips relative to BF16 scoring.
        const r_ek = try w_arena.allocTensor(&.{ 256, 2048 }, .bfloat16);
        {
            const d = r_ek.hostSlice(u16).?;
            for (0..256) |e| {
                for (0..2048) |k| {
                    const v: f32 = if (k == 0)
                        (if ((e & 1) == 0) 4.0 else -4.0)
                    else blk_v: {
                        const r: i32 = @intCast(splitmix64(0x2199 +% @as(u64, e * 2048 + k)) % 201);
                        break :blk_v @as(f32, @floatFromInt(r - 100)) * 0.0005;
                    };
                    d[e * 2048 + k] = qs.f32ToBf16(v);
                }
            }
        }
        const r_ke = try w_arena.allocTensor(&.{ 2048, 256 }, .bfloat16);
        for (0..256) |e| {
            for (0..2048) |k| r_ke.hostSlice(u16).?[k * 256 + e] = r_ek.hostSlice(u16).?[e * 2048 + k];
        }
        const r_q = try w_arena.allocTensor(&.{ 256, 2048 }, .int8);
        const r_s = try w_arena.allocTensor(&.{ 8, 256 }, .float32);
        const seg_bf = try Helpers.allocBf(&w_arena, 1, 2048, 0x2111, 0.05);
        const sg_rot = try w_arena.allocTensor(&.{2048}, .float32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = r_ek, .q = r_q, .s = r_s, .variant = .r1 });
            _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
                .x = seg_bf.bf16,
                .x_rot = try qs.Tensor.initContiguous(sg_rot.mtlBuf(), sg_rot.byteOffset(), sg_rot.hostPtr(), &.{ 1, 2048 }, .float32),
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const experts: qwen4.model_weights.RoutedExpertsTensor = if (is_h4l) blk_h4l: {
            const gu_w = try w_arena.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
            const gu_m = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .uint64);
            const gu_s = try w_arena.allocTensor(&.{ 256, 8, 1024 }, .float32);
            const gu_s_enb = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
            const dn_w = try w_arena.allocTensor(&.{ 256, 2048, 256 }, .uint8);
            const dn_m = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .uint64);
            const dn_s = try w_arena.allocTensor(&.{ 256, 2, 2048 }, .float32);
            const dn_s_enb = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
            for (gu_w.hostSlice(u8).?, 0..) |*v, i| v.* = @truncate(splitmix64(0x2131 +% @as(u64, i)));
            for (gu_m.hostSlice(u64).?, 0..) |*v, i| v.* = splitmix64(0x2132 +% @as(u64, i));
            @memset(gu_s.hostSlice(f32).?, 0.002);
            @memset(gu_s_enb.hostSlice(f32).?, 0.002);
            for (dn_w.hostSlice(u8).?, 0..) |*v, i| v.* = @truncate(splitmix64(0x2133 +% @as(u64, i)));
            for (dn_m.hostSlice(u64).?, 0..) |*v, i| v.* = splitmix64(0x2134 +% @as(u64, i));
            @memset(dn_s.hostSlice(f32).?, 0.002);
            @memset(dn_s_enb.hostSlice(f32).?, 0.002);
            break :blk_h4l .{ .hint4l = .{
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
            } };
        } else blk_h8: {
            const gu_w = try w_arena.allocTensor(&.{ 256, 1024, 2048 }, .int8);
            const gu_s = try w_arena.allocTensor(&.{ 256, 8, 1024 }, .float32);
            const gu_s_enb = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
            const dn_w = try w_arena.allocTensor(&.{ 256, 2048, 512 }, .int8);
            const dn_s = try w_arena.allocTensor(&.{ 256, 2, 2048 }, .float32);
            const dn_s_enb = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
            for (gu_w.hostSlice(i8).?, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(splitmix64(0x2141 +% @as(u64, i)) % 41)) - 20);
            @memset(gu_s.hostSlice(f32).?, 0.002);
            @memset(gu_s_enb.hostSlice(f32).?, 0.002);
            for (dn_w.hostSlice(i8).?, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(splitmix64(0x2142 +% @as(u64, i)) % 41)) - 20);
            @memset(dn_s.hostSlice(f32).?, 0.002);
            @memset(dn_s_enb.hostSlice(f32).?, 0.002);
            break :blk_h8 .{ .hint8 = .{
                .gu_w = gu_w,
                .gu_s = gu_s,
                .gu_s_enb = gu_s_enb,
                .dn_w = dn_w,
                .dn_s = dn_s,
                .dn_s_enb = dn_s_enb,
            } };
        };

        const sh_g = try Helpers.allocH8(&w_arena, 512, 2048, 0x2150, 0.004);
        const sh_u = try Helpers.allocH8(&w_arena, 512, 2048, 0x2151, 0.004);
        const sh_gu = try Helpers.allocH8(&w_arena, 1024, 2048, 0x2150, 0.004);
        @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[0 .. 512 * 2048], sh_g.hint8.w_q.hostSlice(i8).?);
        @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[512 * 2048 ..], sh_u.hint8.w_q.hostSlice(i8).?);
        const moe_block: qwen4.model_weights.MoeTensorBlock = .{
            .router = .{ .bf16 = r_ke },
            .router_ek = r_ek,
            .router_q = r_q,
            .router_s = r_s,
            .sg_rot_f32 = sg_rot,
            .experts = experts,
            .shared_gate = sh_g,
            .shared_up = sh_u,
            .shared_gate_up = sh_gu,
            .shared_down = try Helpers.allocH8(&w_arena, 2048, 512, 0x2152, 0.004),
            .shared_expert_gate = seg_bf,
        };

        const layers = try alloc.alloc(qwen4.model_weights.LayerTensors, 1);
        layers[0] = .{
            .hc_attn = try makeHc(&w_arena, 0x2160, true),
            .hc_mlp = try makeHc(&w_arena, 0x2170, true),
            .attn = .{ .linear = gdn_block },
            .moe = moe_block,
            .ple = null,
        };
        const embed = try Helpers.allocBf(&w_arena, VOCAB_U32, H_U32, 0x2180, 0.35);
        const gdn_q_sc = try w_arena.allocTensor(&.{1}, .bfloat16);
        const gdn_k_sc = try w_arena.allocTensor(&.{1}, .bfloat16);
        // Match the real model loader (`model_weights.zig`: `1/dk` and `1/sqrt(dk)` for `dk = 128`)
        // so the M >= 64 GDN WY recurrence does not overflow `|k|^2` to NaN in the state tensor.
        Helpers.fillBf16Const(gdn_q_sc, 1.0 / 128.0);
        Helpers.fillBf16Const(gdn_k_sc, 1.0 / @sqrt(128.0));
        var weights: qwen4.model_weights.LoadedQwen4Weights = .{
            .allocator = alloc,
            .prefix = "model.language_model",
            .active_route = .hint8,
            .embed_tokens = .{ .bf16 = embed.bf16 },
            .lm_head = try Helpers.allocH8(&w_arena, VOCAB_U32, H_U32, 0x2181, 0.004),
            .final_mixer = try makeHc(&w_arena, 0x2190, false),
            .layers = layers,
            .gdn_q_scale_bf16 = gdn_q_sc,
            .gdn_k_scale_bf16 = gdn_k_sc,
        };
        defer weights.deinit();

        const max_m: u32 = pc.ms[pc.ms.len - 1];
        const fast_caps = qwen4.routes.forward_dataflow.FastWeightCaps.fromWeights(&weights, true);
        const sc_bytes = qwen4.routes.forward_dataflow.computeExecutorScratchBytesFull(
            cfg,
            .hint8,
            4096,
            max_m,
            16,
            32,
            16,
            128,
            512,
            H_U32,
            4,
            false,
            1,
            fast_caps,
            0,
            0,
            .bf16,
        );
        var sc_arena = try ctx.createArena(@intCast(sc_bytes));
        defer sc_arena.deinit();
        var s_arena = try ctx.createArena(64 * 1024 * 1024);
        defer s_arena.deinit();

        const gdn_dt: qs.DType = if (cfg.gdn_state_f32) .float32 else .bfloat16;
        var gdn_states = [_]qwen4.quickweights.GdnStateDvDk{.{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, gdn_dt) }};
        var gdn_convs = [_]qs.Tensor{try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16)};
        const logits_t = try s_arena.allocTensor(&.{ 1, VOCAB_U32 }, .float32);

        const oracle_sk = try s_arena.allocTensor(&.{qwen4.linear_dispatch.MTP_SPLITK_FLOATS}, .float32);

        var tok_buf: [512]u32 = undefined;
        for (&tok_buf, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % VOCAB_U32);

        const resetSlot = struct {
            fn f(st: *qwen4.routes.forward_dataflow.SlotDataflowState) void {
                @memset(st.gdn_states[0].raw.hostSlice(u8).?, 0);
                @memset(st.gdn_conv_states[0].hostSlice(u8).?, 0);
                @memset(st.logits_f32.hostSlice(u8).?, 0);
                st.kv_pos = 0;
            }
        }.f;

        for (pc.ms) |m_u32| {
            const m_usize: usize = @intCast(m_u32);
            const ta_usize: usize = m_usize * TOPK;
            const oracle_logits = try s_arena.allocTensor(&.{ @intCast(m_u32), E_U32 }, .bfloat16);
            const oracle_inds = try s_arena.allocTensor(&.{@intCast(ta_usize)}, .uint32);
            const oracle_scores = try s_arena.allocTensor(&.{@intCast(ta_usize)}, .bfloat16);
            const oracle_sg = try s_arena.allocTensor(&.{@intCast(m_u32)}, .bfloat16);
            var slot: qwen4.routes.forward_dataflow.SlotDataflowState = .{
                .gdn_states = &gdn_states,
                .gdn_conv_states = &gdn_convs,
                .kv_k_caches = &.{},
                .kv_v_caches = &.{},
                .qsa_k_pools = &.{},
                .qsa_k_raw_tails = &.{},
                .qsa_k_tail_lens = &.{},
                .qsa_nb_cached = &.{},
                .kv_pos = 0,
                .logits_f32 = logits_t,
            };

            // 1. Default (unset) vs explicit prefill_router=bf16: 0-ULP bit-for-bit identical logits.
            //    Also proves default BF16 runs cleanly with router_q/router_s/sg_rot_f32 == null!
            weights.prefill_router = qwen4.route.DEFAULT_PREFILL_ROUTER;
            weights.layers[0].moe.router_q = null;
            weights.layers[0].moe.router_s = null;
            weights.layers[0].moe.sg_rot_f32 = null;

            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            resetSlot(&slot);
            _ = try qwen4.routes.forward_dataflow.executeForwardStep(
                qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
                &sc_arena,
                &weights,
                cfg,
                .hint8,
                .prefill,
                tok_buf[0..m_usize],
                &slot,
                true,
                null,
                null,
                &tel,
            );
            const logits_default = try alloc.dupe(u32, logits_t.hostSlice(u32).?[0..VOCAB_U32]);
            defer alloc.free(logits_default);

            weights.prefill_router = .bf16;
            resetSlot(&slot);
            _ = try qwen4.routes.forward_dataflow.executeForwardStep(
                qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
                &sc_arena,
                &weights,
                cfg,
                .hint8,
                .prefill,
                tok_buf[0..m_usize],
                &slot,
                true,
                null,
                null,
                &tel,
            );
            try std.testing.expectEqualSlices(u32, logits_default, logits_t.hostSlice(u32).?[0..VOCAB_U32]);
            for (logits_t.hostSlice(f32).?[0..VOCAB_U32]) |v| try std.testing.expect(std.math.isFinite(v));

            // 2. Default prefill_router=bf16: 0-ULP bit-exact expert IDs, scores, and shared-gate
            //    logits against stock BF16 routing (`encodeStockRouting`) on layer 0's `mixed`.
            resetSlot(&slot);
            try sc_arena.reset();
            const prep_bf = try qwen4.routes.forward_dataflow.prepareForwardStepTree(
                ctx.dev,
                &sc_arena,
                &weights,
                cfg,
                .hint8,
                .prefill,
                tok_buf[0..m_usize],
                null,
                null,
                &slot,
                false,
                null,
                null,
            );
            {
                var step = try qwen4.routes.gpu_step.StepScope.begin(&ctx, &sc_arena);
                errdefer step.abort();
                _ = try qwen4.routes.forward_dataflow.encodeForwardStepIntoEncoder(
                    ctx.dev,
                    qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                    &step.enc,
                    &ctx,
                    &step,
                    false,
                    &sc_arena,
                    &prep_bf,
                    &weights,
                    cfg,
                    .hint8,
                    .prefill,
                    tok_buf[0..m_usize],
                    &slot,
                    false,
                    &tel,
                );
                _ = try step.commitAndWait();
            }
            const got_bf_inds = try alloc.dupe(u32, prep_bf.sc.r_inds.hostSlice(u32).?[0..ta_usize]);
            defer alloc.free(got_bf_inds);
            const got_bf_scores = try alloc.dupe(u16, prep_bf.sc.r_scores.hostSlice(u16).?[0..ta_usize]);
            defer alloc.free(got_bf_scores);
            const got_bf_sg = try alloc.dupe(u16, prep_bf.sc.r_sg.hostSlice(u16).?[0..m_usize]);
            defer alloc.free(got_bf_sg);

            {
                var oracle_moe = moe_block;
                oracle_moe.router = .{ .bf16 = r_ek };
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                try qwen4.routes.forward_dataflow.encodeStockRouting(
                    ctx.dev,
                    qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                    &enc,
                    prep_bf.sc.mixed,
                    &oracle_moe,
                    oracle_logits,
                    oracle_inds,
                    oracle_scores,
                    oracle_sg,
                    TOPK,
                    .{ .affine_splitk_scratch = oracle_sk },
                );
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqualSlices(u32, oracle_inds.hostSlice(u32).?[0..ta_usize], got_bf_inds);
            try std.testing.expectEqualSlices(u16, oracle_scores.hostSlice(u16).?[0..ta_usize], got_bf_scores);
            try std.testing.expectEqualSlices(u16, oracle_sg.hostSlice(u16).?[0..m_usize], got_bf_sg);

            // 3. Explicit prefill_router=int8 override (with INT8 router copy present):
            //    chooses different experts on the planted weights and produces finite, distinct logits.
            weights.layers[0].moe.router_q = r_q;
            weights.layers[0].moe.router_s = r_s;
            weights.layers[0].moe.sg_rot_f32 = sg_rot;

            // Every step kind plans its scratch for the router the weights were loaded with.
            for ([_]struct { router: qwen4.route.PrefillRouter, want_bf16_logits: bool }{
                .{ .router = .bf16, .want_bf16_logits = true },
                .{ .router = .int8, .want_bf16_logits = false },
            }) |tc| {
                weights.prefill_router = tc.router;
                resetSlot(&slot);
                try sc_arena.reset();
                const prep_verify = try qwen4.routes.forward_dataflow.prepareForwardStep(
                    ctx.dev,
                    &sc_arena,
                    &weights,
                    cfg,
                    .hint8,
                    .tree_verify,
                    tok_buf[0..8],
                    null,
                    &slot,
                    false,
                    null,
                    null,
                );
                try std.testing.expectEqual(tc.want_bf16_logits, prep_verify.sc.r_logits_mlx != null);
            }

            resetSlot(&slot);
            try sc_arena.reset();
            const prep_i8 = try qwen4.routes.forward_dataflow.prepareForwardStepTree(
                ctx.dev,
                &sc_arena,
                &weights,
                cfg,
                .hint8,
                .prefill,
                tok_buf[0..m_usize],
                null,
                null,
                &slot,
                false,
                null,
                null,
            );
            {
                var step = try qwen4.routes.gpu_step.StepScope.begin(&ctx, &sc_arena);
                errdefer step.abort();
                _ = try qwen4.routes.forward_dataflow.encodeForwardStepIntoEncoder(
                    ctx.dev,
                    qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                    &step.enc,
                    &ctx,
                    &step,
                    false,
                    &sc_arena,
                    &prep_i8,
                    &weights,
                    cfg,
                    .hint8,
                    .prefill,
                    tok_buf[0..m_usize],
                    &slot,
                    false,
                    &tel,
                );
                _ = try step.commitAndWait();
            }
            var diff_experts: usize = 0;
            const i8_inds = prep_i8.sc.r_inds.hostSlice(u32).?[0..ta_usize];
            for (0..m_usize) |r| {
                var set_bf: [256]bool = @splat(false);
                var set_i8: [256]bool = @splat(false);
                for (0..TOPK) |k| {
                    set_bf[got_bf_inds[r * TOPK + k]] = true;
                    set_i8[i8_inds[r * TOPK + k]] = true;
                }
                if (!std.mem.eql(bool, &set_bf, &set_i8)) diff_experts += 1;
            }
            try std.testing.expect(diff_experts > 0);

            resetSlot(&slot);
            _ = try qwen4.routes.forward_dataflow.executeForwardStep(
                qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
                &sc_arena,
                &weights,
                cfg,
                .hint8,
                .prefill,
                tok_buf[0..m_usize],
                &slot,
                true,
                null,
                null,
                &tel,
            );
            for (logits_t.hostSlice(f32).?[0..VOCAB_U32]) |v| try std.testing.expect(std.math.isFinite(v));
            try std.testing.expect(!std.mem.eql(u32, logits_default, logits_t.hostSlice(u32).?[0..VOCAB_U32]));

            std.debug.print(
                "[qwen4 #21 GPU parity] pack={s} M={d}: default==bf16==stock 0-ULP (no router_q), int8_override_diff_rows={d}/{d}\n",
                .{ @tagName(pc.kind), m_u32, diff_experts, m_usize },
            );
        }
    }

    const rt_after = ctx.dev.runtimeCompileCount();
    try std.testing.expectEqual(rt_before, rt_after);
    std.debug.print("[qwen4 #21 GPU parity] PASS: HINT4L (M=32,65,512) + HINT8 (M=32,65), rt_jit=0\n", .{});
}
