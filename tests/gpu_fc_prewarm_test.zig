// SPDX-License-Identifier: Apache-2.0
//! GPU tests for load-time `[[function_constant]]` prewarming (`warmModelFixedFcPipelines`)
//! and fail-closed `require_fc` dispatch across all 12 specialized kernel families (`qwen4#73`,
//! `qwen4#82`). Kept out of `src/metal_executor.zig` because `zig build test` opens no GPU
//! device (`#107`).

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_hc = @import("turbonax_hc");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_quant = @import("turbonax_quant");
const config = qwen4.config;
const model_weights = qwen4.model_weights;
const forward_dataflow = qwen4.routes.forward_dataflow;
const gpu_step = qwen4.routes.gpu_step;
const linear_dispatch = qwen4.linear_dispatch;
const metal_executor = qwen4.metal_executor;
const served_aot = metal_executor.served_aot;
const registerServedMetallib = metal_executor.registerServedMetallib;
const warmModelFixedFcPipelines = metal_executor.warmModelFixedFcPipelines;

fn runtimeCompileCount(dev: qs.Device) u64 {
    return if (@hasDecl(qs.Device, "runtimeCompileCount")) dev.runtimeCompileCount() else 0;
}

test "metal_executor: warmModelFixedFcPipelines prewarms exact route counts with rt_jit == 0" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const alloc = testing.allocator;

    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try registerServedMetallib(ctx.dev);

    const dummyTensor = struct {
        fn make(shape: []const i32, dt: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(null, 0, null, shape, dt) catch unreachable;
        }
    }.make;
    const h8Lin = struct {
        fn make(n: i32, k: i32) model_weights.LinearTensor {
            return .{ .hint8 = .{
                .w_q = dummyTensor(&.{ n, k }, .int8),
                .w_s = dummyTensor(&.{ @divExact(k, 256), n }, .float32),
            } };
        }
    }.make;
    const q8Lin = struct {
        fn make(n: i32, k: i32) model_weights.LinearTensor {
            return .{ .affine = .{
                .w_q = dummyTensor(&.{ n, @divExact(k, 4) }, .uint32),
                .scales = dummyTensor(&.{ n, @divExact(k, 64) }, .bfloat16),
                .biases = dummyTensor(&.{ n, @divExact(k, 64) }, .bfloat16),
                .bits = 8,
                .group_size = 64,
            } };
        }
    }.make;

    const q4Lin = struct {
        fn make(n: i32, k: i32) model_weights.LinearTensor {
            return .{ .q4_g64 = .{
                .w_q = dummyTensor(&.{ n, @divExact(k, 8) }, .uint32),
                .scales = dummyTensor(&.{ n, @divExact(k, 64) }, .bfloat16),
                .biases = dummyTensor(&.{ n, @divExact(k, 64) }, .bfloat16),
            } };
        }
    }.make;
    const h8Hc = struct {
        fn make() model_weights.HcTensorBlock {
            return .{
                .hc_norm = dummyTensor(&.{2048}, .bfloat16),
                .down = h8Lin(256, 8192),
                .up = h8Lin(8192, 256),
                .up_jhs_q = dummyTensor(&.{ 2048, 4, 256 }, .int8),
                .up_jhs_s = dummyTensor(&.{ 2048, 4 }, .float32),
            };
        }
    }.make;
    const q8Hc = struct {
        fn make() model_weights.HcTensorBlock {
            return .{
                .hc_norm = dummyTensor(&.{2048}, .bfloat16),
                .down = q8Lin(256, 8192),
                .up = q8Lin(8192, 256),
            };
        }
    }.make;

    var cfg: config.Config = .{};
    cfg.hidden_size = 2048;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 256;
    cfg.hc_count = 4;
    cfg.qsa.compress_ratio = 4;
    cfg.num_experts = 256;
    cfg.num_experts_per_tok = 8;
    cfg.moe_intermediate_size = 512;
    cfg.rms_norm_eps = 1e-6;

    // 1. HINT8 synthetic Qwen4-35B-A3B layer pair (GDN + FullAttn w/ PLE, HC JHS, Q2 LM head) -> 100 FC PSOs (98 if k32 off).
    {
        var pcache = qs.PipelineCache.init(alloc);
        defer pcache.deinit();
        var layers = [_]model_weights.LayerTensors{
            .{
                .hc_attn = h8Hc(),
                .hc_mlp = h8Hc(),
                .attn = .{ .linear = .{
                    .in_proj_qkv = h8Lin(8192, 2048),
                    .in_proj_z = h8Lin(4096, 2048),
                    .in_proj_a = h8Lin(32, 2048),
                    .in_proj_b = h8Lin(32, 2048),
                    .in_proj_qkvz = h8Lin(12288, 2048),
                    .in_proj_ab_t = .{ .raw = dummyTensor(&.{ 2048, 64 }, .bfloat16) },
                    .out_proj = h8Lin(2048, 4096),
                    .conv1d_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
                    .a_log = dummyTensor(&.{32}, .float32),
                    .a_log_bf16 = dummyTensor(&.{32}, .bfloat16),
                    .dt_bias = dummyTensor(&.{32}, .bfloat16),
                    .norm_w = dummyTensor(&.{128}, .bfloat16),
                } },
                .moe = .{
                    .router = h8Lin(256, 2048),
                    .experts = .{ .hint8 = .{
                        .gu_w = dummyTensor(&.{ 256, 1024, 2048 }, .int8),
                        .gu_s = dummyTensor(&.{ 256, 8, 1024 }, .float32),
                        .dn_w = dummyTensor(&.{ 256, 2048, 512 }, .int8),
                        .dn_s = dummyTensor(&.{ 256, 2, 2048 }, .float32),
                    } },
                    .shared_gate = h8Lin(512, 2048),
                    .shared_up = h8Lin(512, 2048),
                    .shared_gate_up = h8Lin(1024, 2048),
                    .shared_down = h8Lin(2048, 512),
                    .shared_expert_gate = h8Lin(1, 2048),
                },
                .ple = .{
                    .key_proj = h8Lin(8192, 2048),
                    .value_proj = h8Lin(2048, 2048),
                    .joined_kv = h8Lin(10240, 2048),
                    .norm_key = dummyTensor(&.{128}, .bfloat16),
                    .norm_query = dummyTensor(&.{128}, .bfloat16),
                    .norm_conv = dummyTensor(&.{128}, .bfloat16),
                    .conv_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
                },
            },
            .{
                .hc_attn = h8Hc(),
                .hc_mlp = h8Hc(),
                .attn = .{ .full = .{
                    .q_proj = h8Lin(8192, 2048),
                    .k_proj = h8Lin(512, 2048),
                    .v_proj = h8Lin(512, 2048),
                    .o_proj = h8Lin(2048, 4096),
                    .q_norm = dummyTensor(&.{256}, .bfloat16),
                    .k_norm = dummyTensor(&.{256}, .bfloat16),
                    .idx_qk = h8Lin(640, 2048),
                    .idx_q_norm = dummyTensor(&.{128}, .bfloat16),
                    .idx_k_norm = dummyTensor(&.{128}, .bfloat16),
                    .joined_qkvi = h8Lin(9856, 2048),
                } },
                .moe = .{
                    .router = h8Lin(256, 2048),
                    .experts = .{ .hint8 = .{
                        .gu_w = dummyTensor(&.{ 256, 1024, 2048 }, .int8),
                        .gu_s = dummyTensor(&.{ 256, 8, 1024 }, .float32),
                        .dn_w = dummyTensor(&.{ 256, 2048, 512 }, .int8),
                        .dn_s = dummyTensor(&.{ 256, 2, 2048 }, .float32),
                    } },
                    .shared_gate = h8Lin(512, 2048),
                    .shared_up = h8Lin(512, 2048),
                    .shared_gate_up = h8Lin(1024, 2048),
                    .shared_down = h8Lin(2048, 512),
                    .shared_expert_gate = h8Lin(1, 2048),
                },
                .ple = null,
            },
        };
        var w: model_weights.LoadedQwen4Weights = undefined;
        w.final_mixer = h8Hc();
        w.layers = &layers;
        w.mtp = null;
        w.fc_pipelines_prewarmed = false;
        w.lm_head = h8Lin(248320, 2048);
        w.lm_head_q2 = .{
            .wq_q2 = dummyTensor(&.{ 248320, 128 }, .uint32),
            .ws_q2 = dummyTensor(&.{ 248320, 32 }, .bfloat16),
            .wb_q2 = dummyTensor(&.{ 248320, 32 }, .bfloat16),
            .suppress_mask = dummyTensor(&.{248320}, .uint8),
            .vocab = 248320,
            .k_dim = 2048,
        };

        const expected_h8: usize = if (forward_dataflow.q2RerankK32Enabled()) 113 else 111;
        const rt0 = runtimeCompileCount(ctx.dev);
        const t0 = gpu_step.monotonicNowNs();
        const n_h8 = try warmModelFixedFcPipelines(ctx.dev, &pcache, cfg, &w, null);
        const t1 = gpu_step.monotonicNowNs();
        const rt1 = runtimeCompileCount(ctx.dev);
        try testing.expectEqual(expected_h8, n_h8);
        if (served_aot.enabled) try testing.expectEqual(rt0, rt1);
        std.debug.print("[qwen4-73-warm] HINT8: fc_warmed={d} fc_warm_ms={d:.2} rt_jit={d}\n", .{ n_h8, gpu_step.elapsedMs(t0, t1), rt1 -| rt0 });
    }

    // 2. oQ4e synthetic Qwen4-35B-A3B layer pair -> 11 FC PSOs (3 Q8 o_proj + 2 Group4 M=1 + 2 Q4 MoE + 2 Q4 row-inv + 1 GDN BF16 norm-gate + 1 QSA decode parts).
    {
        var pcache = qs.PipelineCache.init(alloc);
        defer pcache.deinit();
        var layers = [_]model_weights.LayerTensors{
            .{
                .hc_attn = q8Hc(),
                .hc_mlp = q8Hc(),
                .attn = .{ .linear = .{
                    .in_proj_qkv = q8Lin(8192, 2048),
                    .in_proj_z = q8Lin(4096, 2048),
                    .in_proj_a = q8Lin(32, 2048),
                    .in_proj_b = q8Lin(32, 2048),
                    .out_proj = q8Lin(2048, 4096),
                    .conv1d_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
                    .a_log = dummyTensor(&.{32}, .float32),
                    .dt_bias = dummyTensor(&.{32}, .bfloat16),
                    .norm_w = dummyTensor(&.{128}, .bfloat16),
                } },
                .moe = .{
                    .router = q8Lin(256, 2048),
                    .experts = .{ .q4_g64 = .{
                        .gu_w = dummyTensor(&.{ 256, 1024, 256 }, .uint32),
                        .gu_s = dummyTensor(&.{ 256, 1024, 32 }, .bfloat16),
                        .gu_b = dummyTensor(&.{ 256, 1024, 32 }, .bfloat16),
                        .dn_w = dummyTensor(&.{ 256, 2048, 64 }, .uint32),
                        .dn_s = dummyTensor(&.{ 256, 2048, 8 }, .bfloat16),
                        .dn_b = dummyTensor(&.{ 256, 2048, 8 }, .bfloat16),
                    } },
                    .shared_gate = q4Lin(512, 2048),
                    .shared_up = q4Lin(512, 2048),
                    .shared_down = q4Lin(2048, 512),
                    .shared_expert_gate = q8Lin(1, 2048),
                },
                .ple = null,
            },
            .{
                .hc_attn = q8Hc(),
                .hc_mlp = q8Hc(),
                .attn = .{ .full = .{
                    .q_proj = q8Lin(8192, 2048),
                    .k_proj = q8Lin(512, 2048),
                    .v_proj = q8Lin(512, 2048),
                    .o_proj = q8Lin(2048, 4096),
                    .q_norm = dummyTensor(&.{256}, .bfloat16),
                    .k_norm = dummyTensor(&.{256}, .bfloat16),
                    .idx_qk = q8Lin(640, 2048),
                    .idx_q_norm = dummyTensor(&.{128}, .bfloat16),
                    .idx_k_norm = dummyTensor(&.{128}, .bfloat16),
                } },
                .moe = .{
                    .router = q8Lin(256, 2048),
                    .experts = .{ .q4_g64 = .{
                        .gu_w = dummyTensor(&.{ 256, 1024, 256 }, .uint32),
                        .gu_s = dummyTensor(&.{ 256, 1024, 32 }, .bfloat16),
                        .gu_b = dummyTensor(&.{ 256, 1024, 32 }, .bfloat16),
                        .dn_w = dummyTensor(&.{ 256, 2048, 64 }, .uint32),
                        .dn_s = dummyTensor(&.{ 256, 2048, 8 }, .bfloat16),
                        .dn_b = dummyTensor(&.{ 256, 2048, 8 }, .bfloat16),
                    } },
                    .shared_gate = q4Lin(512, 2048),
                    .shared_up = q4Lin(512, 2048),
                    .shared_down = q4Lin(2048, 512),
                    .shared_expert_gate = q8Lin(1, 2048),
                },
                .ple = null,
            },
        };
        var w: model_weights.LoadedQwen4Weights = undefined;
        w.final_mixer = q8Hc();
        w.layers = &layers;
        w.mtp = null;
        w.fc_pipelines_prewarmed = false;
        w.lm_head = q8Lin(248320, 2048);
        w.lm_head_q2 = null;

        const rt0 = runtimeCompileCount(ctx.dev);
        const t0 = gpu_step.monotonicNowNs();
        const n_oq = try warmModelFixedFcPipelines(ctx.dev, &pcache, cfg, &w, null);
        const t1 = gpu_step.monotonicNowNs();
        const rt1 = runtimeCompileCount(ctx.dev);
        try testing.expectEqual(@as(usize, 11), n_oq);
        if (served_aot.enabled) try testing.expectEqual(rt0, rt1);
        std.debug.print("[qwen4-73-warm] oQ4e: fc_warmed={d} fc_warm_ms={d:.2} rt_jit={d}\n", .{ n_oq, gpu_step.elapsedMs(t0, t1), rt1 -| rt0 });
    }
}

test "metal_executor: fail-closed require_fc refuses unprewarmed dispatch and matches runtime 0-ULP after warmModelFixedFcPipelines" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const alloc = testing.allocator;

    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try registerServedMetallib(ctx.dev);

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    var seed: u64 = 0x82_73_fc01;
    const fill = struct {
        fn u(s: *u64) u32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @truncate(s.* >> 32);
        }
        fn bf(s: *u64) u16 {
            const v: f32 = (@as(f32, @floatFromInt(u(s) & 0xFFFF)) / 32768.0 - 1.0) * 0.3;
            const b: u32 = @bitCast(v);
            return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
        }
        fn bfSlice(s: *u64, t: qs.Tensor) void {
            for (t.hostSlice(u16).?) |*v| v.* = bf(s);
        }
        fn i8Slice(s: *u64, t: qs.Tensor) void {
            for (t.hostSlice(i8).?) |*v| v.* = @intCast(@as(i32, @intCast(u(s) & 0xFF)) - 128);
        }
        fn f32Slice(s: *u64, t: qs.Tensor) void {
            for (t.hostSlice(f32).?) |*v| v.* = 0.01 + @as(f32, @floatFromInt(u(s) & 0xFF)) * 0.0002;
        }
        fn u32Slice(s: *u64, t: qs.Tensor) void {
            for (t.hostSlice(u32).?) |*v| v.* = u(s);
        }
    };

    const dummyTensor = struct {
        fn make(shape: []const i32, dt: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(null, 0, null, shape, dt) catch unreachable;
        }
    }.make;

    // ── Part 1: HINT8 served dispatchers (NaxInt8Gemv + Hint8RotGeneric K=512 + QuantB256Generic K=512 + GdnNormGateRot) ──
    {
        const x_512 = try arena.allocTensor(&.{ 1, 512 }, .bfloat16);
        const rot_512 = try arena.allocTensor(&.{ 1, 512 }, .bfloat16);
        const wq_sdn = try arena.allocTensor(&.{ 2048, 512 }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ 2, 2048 }, .float32);
        const y_sdn_rt = try arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
        const y_sdn_fc = try arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
        const q512_rt = try arena.allocTensor(&.{ 2, 512 }, .int8);
        const s512_rt = try arena.allocTensor(&.{ 2, 2 }, .float32);
        const q512_fc = try arena.allocTensor(&.{ 2, 512 }, .int8);
        const s512_fc = try arena.allocTensor(&.{ 2, 2 }, .float32);
        const x_2x512 = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        const gdn_y = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);
        const gdn_z = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
        const gdn_nw = try arena.allocTensor(&.{128}, .bfloat16);
        const gdn_rot_rt = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
        const gdn_rot_fc = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);

        fill.bfSlice(&seed, x_512);
        fill.i8Slice(&seed, wq_sdn);
        fill.f32Slice(&seed, ws_sdn);
        fill.bfSlice(&seed, x_2x512);
        fill.bfSlice(&seed, gdn_y);
        fill.bfSlice(&seed, gdn_z);
        fill.bfSlice(&seed, gdn_nw);

        const sdn_lin: model_weights.LinearTensor = .{ .hint8 = .{ .w_q = wq_sdn, .w_s = ws_sdn } };
        const h8Hc: model_weights.HcTensorBlock = .{
            .hc_norm = dummyTensor(&.{2048}, .bfloat16),
            .down = sdn_lin,
            .up = sdn_lin,
        };
        var cfg: config.Config = .{};
        cfg.hidden_size = 2048;
        cfg.hc_count = 4;
        cfg.num_experts = 256;
        cfg.num_experts_per_tok = 8;
        cfg.moe_intermediate_size = 512;
        cfg.rms_norm_eps = 1e-6;

        var layers = [_]model_weights.LayerTensors{.{
            .hc_attn = h8Hc,
            .hc_mlp = h8Hc,
            .attn = .{ .linear = .{
                .in_proj_qkv = sdn_lin,
                .in_proj_z = sdn_lin,
                .in_proj_a = sdn_lin,
                .in_proj_b = sdn_lin,
                .out_proj = .{ .hint8 = .{ .w_q = dummyTensor(&.{ 2048, 4096 }, .int8), .w_s = dummyTensor(&.{ 16, 2048 }, .float32) } },
                .conv1d_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
                .a_log = dummyTensor(&.{32}, .float32),
                .dt_bias = dummyTensor(&.{32}, .bfloat16),
                .norm_w = dummyTensor(&.{128}, .bfloat16),
            } },
            .moe = .{
                .router = sdn_lin,
                .experts = .{ .bf16 = .{ .gu_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16), .dn_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16) } },
                .shared_gate = sdn_lin,
                .shared_up = sdn_lin,
                .shared_down = sdn_lin,
                .shared_expert_gate = sdn_lin,
            },
            .ple = null,
        }};
        var w: model_weights.LoadedQwen4Weights = undefined;
        w.final_mixer = h8Hc;
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = .{ .bf16 = dummyTensor(&.{ 4, 4 }, .bfloat16) };
        w.lm_head_q2 = null;
        w.fc_pipelines_prewarmed = true;

        var fc_cache = qs.PipelineCache.init(alloc);
        defer fc_cache.deinit();

        // 1a. Before prewarm: fail-closed require_fc refuses every FC dispatcher with PipelineNotPrepared.
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var ac: linear_dispatch.ActCache = .{};
            try testing.expectError(error.PipelineNotPrepared, linear_dispatch.encodeLinear(ctx.dev, &fc_cache, &enc, x_512, sdn_lin, y_sdn_fc, &ac, .{
                .rot_bf16 = rot_512,
                .require_fc = true,
            }));
            try testing.expectError(error.PipelineNotPrepared, turbonax_quant.encodeQuantB256Fc(ctx.dev, &fc_cache, &enc, .{
                .x = x_2x512,
                .q = q512_fc,
                .s = s512_fc,
                .variant = .auto,
                .floor_s = 1e-20,
            }));
            try testing.expectError(error.PipelineNotPrepared, turbonax_gdn.encodeNormGateRotFc(ctx.dev, &fc_cache, &enc, .{
                .y_in = gdn_y,
                .z_buf = gdn_z,
                .norm_w = gdn_nw,
                .x_rot_out = gdn_rot_fc,
                .z_off = 0,
                .eps = cfg.rms_norm_eps,
            }));
            enc.end();
        }

        // 1b. Load-time prewarm populates all needed FC pipelines.
        const n_warmed = try warmModelFixedFcPipelines(ctx.dev, &fc_cache, cfg, &w, null);
        try testing.expect(n_warmed > 0);
        const count_after_warm = fc_cache.count();

        // 1c. Runtime baseline (separate cache, require_fc = false).
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var ac: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(ctx.dev, &ctx.pipelines, &enc, x_512, sdn_lin, y_sdn_rt, &ac, .{
                .rot_bf16 = rot_512,
                .require_fc = false,
            });
            _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
                .x = x_2x512,
                .q = q512_rt,
                .s = s512_rt,
                .variant = .auto,
                .floor_s = 1e-20,
            });
            _ = try turbonax_gdn.encodeNormGateRot(ctx.dev, &ctx.pipelines, &enc, .{
                .y_in = gdn_y,
                .z_buf = gdn_z,
                .norm_w = gdn_nw,
                .x_rot_out = gdn_rot_rt,
                .z_off = 0,
                .eps = cfg.rms_norm_eps,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // 1d. Fail-closed FC path executes with zero new cache entries and 0-ULP parity.
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var ac: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(ctx.dev, &fc_cache, &enc, x_512, sdn_lin, y_sdn_fc, &ac, .{
                .rot_bf16 = rot_512,
                .require_fc = true,
            });
            _ = try turbonax_quant.encodeQuantB256Fc(ctx.dev, &fc_cache, &enc, .{
                .x = x_2x512,
                .q = q512_fc,
                .s = s512_fc,
                .variant = .auto,
                .floor_s = 1e-20,
            });
            _ = try turbonax_gdn.encodeNormGateRotFc(ctx.dev, &fc_cache, &enc, .{
                .y_in = gdn_y,
                .z_buf = gdn_z,
                .norm_w = gdn_nw,
                .x_rot_out = gdn_rot_fc,
                .z_off = 0,
                .eps = cfg.rms_norm_eps,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try testing.expectEqual(count_after_warm, fc_cache.count());
        try testing.expectEqualSlices(u16, y_sdn_rt.hostSlice(u16).?, y_sdn_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(i8, q512_rt.hostSlice(i8).?, q512_fc.hostSlice(i8).?);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(s512_rt.hostSlice(f32).?), std.mem.sliceAsBytes(s512_fc.hostSlice(f32).?));
        try testing.expectEqualSlices(u16, gdn_rot_rt.hostSlice(u16).?, gdn_rot_fc.hostSlice(u16).?);
    }

    // ── Part 2: oQ4e served dispatchers (Q4-G64 row-inv + GdnBf16NormGate) ──
    {
        try arena.reset();
        const x_q4 = try arena.allocTensor(&.{ 1, 512 }, .bfloat16);
        const wq_q4 = try arena.allocTensor(&.{ 256, 64 }, .uint32);
        const sc_q4 = try arena.allocTensor(&.{ 256, 8 }, .bfloat16);
        const bi_q4 = try arena.allocTensor(&.{ 256, 8 }, .bfloat16);
        const y_q4_rt = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        const y_q4_fc = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        const gdn_y = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);
        const gdn_z = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);
        const gdn_nw = try arena.allocTensor(&.{128}, .bfloat16);
        const gdn_out_rt = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);
        const gdn_out_fc = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);

        fill.bfSlice(&seed, x_q4);
        fill.u32Slice(&seed, wq_q4);
        fill.bfSlice(&seed, sc_q4);
        fill.bfSlice(&seed, bi_q4);
        fill.bfSlice(&seed, gdn_y);
        fill.bfSlice(&seed, gdn_z);
        fill.bfSlice(&seed, gdn_nw);

        const q4_lin: model_weights.LinearTensor = .{ .q4_g64 = .{ .w_q = wq_q4, .scales = sc_q4, .biases = bi_q4 } };
        const bf_lin: model_weights.LinearTensor = .{ .bf16 = dummyTensor(&.{ 4, 4 }, .bfloat16) };
        const oqHc: model_weights.HcTensorBlock = .{
            .hc_norm = dummyTensor(&.{2048}, .bfloat16),
            .down = bf_lin,
            .up = bf_lin,
        };
        var cfg: config.Config = .{};
        cfg.hidden_size = 2048;
        cfg.rms_norm_eps = 1e-6;

        var layers = [_]model_weights.LayerTensors{.{
            .hc_attn = oqHc,
            .hc_mlp = oqHc,
            .attn = .{ .linear = .{
                .in_proj_qkv = bf_lin,
                .in_proj_z = bf_lin,
                .in_proj_a = bf_lin,
                .in_proj_b = bf_lin,
                .out_proj = bf_lin,
                .conv1d_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
                .a_log = dummyTensor(&.{32}, .float32),
                .dt_bias = dummyTensor(&.{32}, .bfloat16),
                .norm_w = dummyTensor(&.{128}, .bfloat16),
            } },
            .moe = .{
                .router = bf_lin,
                .experts = .{ .bf16 = .{ .gu_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16), .dn_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16) } },
                .shared_gate = bf_lin,
                .shared_up = bf_lin,
                .shared_down = q4_lin,
                .shared_expert_gate = bf_lin,
            },
            .ple = null,
        }};
        var w: model_weights.LoadedQwen4Weights = undefined;
        w.final_mixer = oqHc;
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = bf_lin;
        w.lm_head_q2 = null;
        w.fc_pipelines_prewarmed = true;

        var fc_cache = qs.PipelineCache.init(alloc);
        defer fc_cache.deinit();

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var ac: linear_dispatch.ActCache = .{};
            try testing.expectError(error.PipelineNotPrepared, linear_dispatch.encodeLinear(ctx.dev, &fc_cache, &enc, x_q4, q4_lin, y_q4_fc, &ac, .{ .require_fc = true }));
            try testing.expectError(error.PipelineNotPrepared, turbonax_gdn.encodeBf16GdnNormGateFc(ctx.dev, &fc_cache, &enc, .{
                .y_in = gdn_y,
                .z_in = gdn_z,
                .norm_w = gdn_nw,
                .y_out = gdn_out_fc,
                .eps = cfg.rms_norm_eps,
            }));
            enc.end();
        }

        const n_warmed = try warmModelFixedFcPipelines(ctx.dev, &fc_cache, cfg, &w, null);
        try testing.expectEqual(@as(usize, 2), n_warmed);
        const count_after_warm = fc_cache.count();

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var ac: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(ctx.dev, &ctx.pipelines, &enc, x_q4, q4_lin, y_q4_rt, &ac, .{ .require_fc = false });
            _ = try turbonax_gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{
                .y_in = gdn_y,
                .z_in = gdn_z,
                .norm_w = gdn_nw,
                .y_out = gdn_out_rt,
                .eps = cfg.rms_norm_eps,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var ac: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(ctx.dev, &fc_cache, &enc, x_q4, q4_lin, y_q4_fc, &ac, .{ .require_fc = true });
            _ = try turbonax_gdn.encodeBf16GdnNormGateFc(ctx.dev, &fc_cache, &enc, .{
                .y_in = gdn_y,
                .z_in = gdn_z,
                .norm_w = gdn_nw,
                .y_out = gdn_out_fc,
                .eps = cfg.rms_norm_eps,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try testing.expectEqual(count_after_warm, fc_cache.count());
        try testing.expectEqualSlices(u16, y_q4_rt.hostSlice(u16).?, y_q4_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, gdn_out_rt.hostSlice(u16).?, gdn_out_fc.hostSlice(u16).?);
    }

    // ── Part 3: Remaining HINT8 served FC dispatchers (GdnDecode1Disp tl=1 + HcL2U2v no_inj/inj + QsaDecodeParts + Q2RerankBlkLse) ──
    {
        try arena.reset();
        // GdnDecode1Disp tl=1 (joined qkvz=12288, z_off=8192, ab_stride=32)
        const d1_qkvz = try arena.allocTensor(&.{ 1, 12288 }, .bfloat16);
        const d1_a = try arena.allocTensor(&.{ 1, 32 }, .bfloat16);
        const d1_b = try arena.allocTensor(&.{ 1, 32 }, .bfloat16);
        const d1_cs = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        const d1_st = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const d1_cw = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        const d1_al = try arena.allocTensor(&.{32}, .bfloat16);
        const d1_dt = try arena.allocTensor(&.{32}, .bfloat16);
        const d1_qs = try arena.allocTensor(&.{1}, .bfloat16);
        const d1_ks = try arena.allocTensor(&.{1}, .bfloat16);
        const d1_nw = try arena.allocTensor(&.{128}, .bfloat16);
        const d1_xr_rt = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
        const d1_co_rt = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        const d1_so_rt = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const d1_xr_fc = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
        const d1_co_fc = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        const d1_so_fc = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        for ([_]qs.Tensor{ d1_qkvz, d1_a, d1_b, d1_cs, d1_st, d1_cw, d1_al, d1_dt, d1_qs, d1_ks, d1_nw }) |t| fill.bfSlice(&seed, t);

        // HcL2U2v bm=1 (no_inj + inj)
        const hc_dp = try arena.allocTensor(&.{ 1, 4, 256 }, .float32);
        const hc_uq = try arena.allocTensor(&.{ 2048, 4, 256 }, .int8);
        const hc_us = try arena.allocTensor(&.{ 2048, 4 }, .float32);
        const hc_n4 = try arena.allocTensor(&.{ 1, 1, 4, 2048 }, .bfloat16);
        const hc_ip = try arena.allocTensor(&.{ 1, 4, 4 }, .float32);
        const hc_mx0_rt = try arena.allocTensor(&.{ 1, 1, 2048 }, .bfloat16);
        const hc_mx0_fc = try arena.allocTensor(&.{ 1, 1, 2048 }, .bfloat16);
        const hc_mx1_rt = try arena.allocTensor(&.{ 1, 1, 2048 }, .bfloat16);
        const hc_ij1_rt = try arena.allocTensor(&.{ 1, 1, 4, 1 }, .bfloat16);
        const hc_mx1_fc = try arena.allocTensor(&.{ 1, 1, 2048 }, .bfloat16);
        const hc_ij1_fc = try arena.allocTensor(&.{ 1, 1, 4, 1 }, .bfloat16);
        fill.f32Slice(&seed, hc_dp);
        fill.i8Slice(&seed, hc_uq);
        fill.f32Slice(&seed, hc_us);
        fill.bfSlice(&seed, hc_n4);
        fill.f32Slice(&seed, hc_ip);

        // QsaDecodeParts (ratio=4, kb=512, kv_len=2048 -> complete_nb=512 >= kb)
        const qsa_plan = try turbonax_qsa.QsaDecodeSplitPlan.init(2048, 512, 4);
        const qsa_q = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const qsa_k = try arena.allocTensor(&.{ 1, 2, 2048, 256 }, .bfloat16);
        const qsa_v = try arena.allocTensor(&.{ 1, 2, 2048, 256 }, .bfloat16);
        const qsa_bl = try arena.allocTensor(&.{ 1, 1, 512 }, .int32);
        const qsa_pa_rt = try arena.allocTensor(&.{ 16, @intCast(qsa_plan.n_splits), 256 }, .float32);
        const qsa_ml_rt = try arena.allocTensor(&.{ 16, @intCast(qsa_plan.n_splits), 2 }, .float32);
        const qsa_pa_fc = try arena.allocTensor(&.{ 16, @intCast(qsa_plan.n_splits), 256 }, .float32);
        const qsa_ml_fc = try arena.allocTensor(&.{ 16, @intCast(qsa_plan.n_splits), 2 }, .float32);
        fill.bfSlice(&seed, qsa_q);
        fill.bfSlice(&seed, qsa_k);
        fill.bfSlice(&seed, qsa_v);
        for (qsa_bl.hostSlice(i32).?, 0..) |*v, idx| v.* = @intCast(idx % 512);

        // Q2RerankBlkLse (vocab=8192, k=2048, num_tgs=64, topk=1)
        const q2_vocab: u32 = 8192;
        const q2_k: u32 = 2048;
        const q2_tgs: u32 = turbonax_nax_int8.q2_lm_head.numTgsForGemv(q2_vocab);
        const q2_x = try arena.allocTensor(&.{ 1, @intCast(q2_k) }, .float16);
        const q2_wq = try arena.allocTensor(&.{ @intCast(q2_vocab), @intCast(q2_k) }, .int8);
        const q2_ws = try arena.allocTensor(&.{ @intCast(q2_k / 256), @intCast(q2_vocab) }, .float32);
        const q2_ov = try arena.allocTensor(&.{ 1, @intCast(q2_tgs), 4 }, .float32);
        const q2_oi = try arena.allocTensor(&.{ 1, @intCast(q2_tgs), 4 }, .int32);
        const q2_om = try arena.allocTensor(&.{ 1, @intCast(q2_tgs) }, .float32);
        const q2_os = try arena.allocTensor(&.{ 1, @intCast(q2_tgs) }, .float32);
        const q2_id_rt = try arena.allocTensor(&.{1}, .int32);
        const q2_lp_rt = try arena.allocTensor(&.{1}, .float32);
        const q2_id_fc = try arena.allocTensor(&.{1}, .int32);
        const q2_lp_fc = try arena.allocTensor(&.{1}, .float32);
        for (q2_x.hostSlice(u16).?) |*v| v.* = @bitCast(@as(f16, @floatCast((@as(f32, @floatFromInt(fill.u(&seed) & 0xFFFF)) / 32768.0 - 1.0) * 0.25)));
        fill.i8Slice(&seed, q2_wq);
        fill.f32Slice(&seed, q2_ws);
        fill.f32Slice(&seed, q2_ov);
        for (q2_oi.hostSlice(i32).?, 0..) |*v, idx| v.* = @intCast((idx * 31) % q2_vocab);
        fill.f32Slice(&seed, q2_om);
        fill.f32Slice(&seed, q2_os);

        const qkvz_lin: model_weights.LinearTensor = .{ .hint8 = .{ .w_q = dummyTensor(&.{ 12288, 2048 }, .int8), .w_s = dummyTensor(&.{ 8, 12288 }, .float32) } };
        const h8_2k: model_weights.LinearTensor = .{ .hint8 = .{ .w_q = dummyTensor(&.{ 2048, 2048 }, .int8), .w_s = dummyTensor(&.{ 8, 2048 }, .float32) } };
        const h8Hc: model_weights.HcTensorBlock = .{
            .hc_norm = dummyTensor(&.{2048}, .bfloat16),
            .down = h8_2k,
            .up = h8_2k,
            .up_jhs_q = hc_uq,
            .up_jhs_s = hc_us,
        };
        var cfg: config.Config = .{};
        cfg.hidden_size = 2048;
        cfg.hc_count = 4;
        cfg.num_attention_heads = 16;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 256;
        cfg.qsa.compress_ratio = 4;
        cfg.rms_norm_eps = 1e-6;
        cfg.gdn_state_f32 = false;

        var layers = [_]model_weights.LayerTensors{
            .{
                .hc_attn = h8Hc,
                .hc_mlp = h8Hc,
                .attn = .{ .linear = .{
                    .in_proj_qkv = h8_2k,
                    .in_proj_z = h8_2k,
                    .in_proj_a = h8_2k,
                    .in_proj_b = h8_2k,
                    .in_proj_qkvz = qkvz_lin,
                    .in_proj_ab_t = .{ .raw = dummyTensor(&.{ 2048, 64 }, .bfloat16) },
                    .out_proj = h8_2k,
                    .conv1d_w = d1_cw,
                    .a_log = dummyTensor(&.{32}, .float32),
                    .a_log_bf16 = d1_al,
                    .dt_bias = d1_dt,
                    .norm_w = d1_nw,
                } },
                .moe = .{
                    .router = h8_2k,
                    .experts = .{ .bf16 = .{ .gu_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16), .dn_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16) } },
                    .shared_gate = h8_2k,
                    .shared_up = h8_2k,
                    .shared_down = h8_2k,
                    .shared_expert_gate = h8_2k,
                },
                .ple = null,
            },
            .{
                .hc_attn = h8Hc,
                .hc_mlp = h8Hc,
                .attn = .{ .full = .{
                    .q_proj = h8_2k,
                    .k_proj = h8_2k,
                    .v_proj = h8_2k,
                    .o_proj = h8_2k,
                    .idx_qk = h8_2k,
                    .q_norm = dummyTensor(&.{256}, .bfloat16),
                    .k_norm = dummyTensor(&.{256}, .bfloat16),
                    .idx_q_norm = dummyTensor(&.{128}, .bfloat16),
                    .idx_k_norm = dummyTensor(&.{128}, .bfloat16),
                } },
                .moe = .{
                    .router = h8_2k,
                    .experts = .{ .bf16 = .{ .gu_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16), .dn_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16) } },
                    .shared_gate = h8_2k,
                    .shared_up = h8_2k,
                    .shared_down = h8_2k,
                    .shared_expert_gate = h8_2k,
                },
                .ple = null,
            },
        };
        var w: model_weights.LoadedQwen4Weights = undefined;
        w.final_mixer = h8Hc;
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = .{ .bf16 = dummyTensor(&.{ 4, 4 }, .bfloat16) };
        w.lm_head_q2 = .{
            .wq_q2 = dummyTensor(&.{ @intCast(q2_vocab), @intCast(q2_k / 16) }, .uint32),
            .ws_q2 = dummyTensor(&.{ @intCast(q2_vocab), @intCast(q2_k / 64) }, .float16),
            .wb_q2 = dummyTensor(&.{ @intCast(q2_vocab), @intCast(q2_k / 64) }, .float16),
            .suppress_mask = dummyTensor(&.{1}, .uint32),
            .has_suppress_mask = false,
            .out_v_mask_gemv = null,
            .out_v_mask_nax = null,
            .vocab = q2_vocab,
            .k_dim = q2_k,
        };
        w.fc_pipelines_prewarmed = true;

        var fc_cache = qs.PipelineCache.init(alloc);
        defer fc_cache.deinit();

        const d1_spec_fc: turbonax_gdn.decode_1disp.Decode1DispSpec = .{
            .qkv = d1_qkvz, .a_in = d1_a, .b_in = d1_b, .conv_state = d1_cs, .state_in = d1_st,
            .conv_w = d1_cw, .a_log = d1_al, .dt_bias = d1_dt, .q_scale = d1_qs, .k_scale = d1_ks,
            .z_buf = d1_qkvz, .norm_w = d1_nw, .x_rot = d1_xr_fc, .conv_out = d1_co_fc, .state_out = d1_so_fc,
            .a_off = 0, .b_off = 0, .z_off = 8192, .eps = cfg.rms_norm_eps,
        };
        const hc0_spec_fc: turbonax_hc.HcL2U2vSpec = .{
            .down_part = hc_dp, .up_q = hc_uq, .up_s = hc_us, .n4 = hc_n4, .mixed = hc_mx0_fc,
        };
        const hc1_spec_fc: turbonax_hc.HcL2U2vSpec = .{
            .down_part = hc_dp, .up_q = hc_uq, .up_s = hc_us, .n4 = hc_n4, .inj_part = hc_ip, .mixed = hc_mx1_fc, .inj = hc_ij1_fc,
        };
        const qsa_spec_fc: turbonax_qsa.decode.DecodePartsSpec = .{
            .q = qsa_q, .k = qsa_k, .v = qsa_v, .blocks = qsa_bl, .pacc = qsa_pa_fc, .pml = qsa_ml_fc,
            .scale = 1.0 / 16.0, .plan = qsa_plan,
        };
        const q2_spec: turbonax_nax_int8.q2_lm_head.Q2RerankBlkSpec = .{
            .m_rows = 1, .k_dim = q2_k, .n_tot = q2_vocab, .vocab = q2_vocab, .num_tgs = q2_tgs, .topk = 1, .need_lse = true,
        };

        // 3a. Before prewarm: every FC dispatcher refuses with PipelineNotPrepared.
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try testing.expectError(error.PipelineNotPrepared, turbonax_gdn.encodeDecode1DispStridedFc(ctx.dev, &fc_cache, &enc, d1_spec_fc));
            try testing.expectError(error.PipelineNotPrepared, turbonax_hc.encodeHcL2U2vFc(ctx.dev, &fc_cache, &enc, hc0_spec_fc));
            try testing.expectError(error.PipelineNotPrepared, turbonax_hc.encodeHcL2U2vFc(ctx.dev, &fc_cache, &enc, hc1_spec_fc));
            try testing.expectError(error.PipelineNotPrepared, turbonax_qsa.encodeDecodePartsFc(ctx.dev, &fc_cache, &enc, qsa_spec_fc));
            if (forward_dataflow.q2RerankK32Enabled()) {
                try testing.expectError(error.PipelineNotPrepared, turbonax_nax_int8.q2_lm_head.encodeQ2RerankBlkLseFc(
                    ctx.dev, &fc_cache, &enc, q2_spec, q2_x, q2_wq, q2_ws, q2_ov, q2_oi, q2_om, q2_os, q2_id_fc, q2_lp_fc,
                ));
            }
            enc.end();
        }

        const n_warmed = try warmModelFixedFcPipelines(ctx.dev, &fc_cache, cfg, &w, null);
        try testing.expect(n_warmed > 0);
        const count_after_warm = fc_cache.count();

        // 3b. Runtime baseline vs fail-closed FC path.
        {
            var d1_spec_rt = d1_spec_fc;
            d1_spec_rt.x_rot = d1_xr_rt;
            d1_spec_rt.conv_out = d1_co_rt;
            d1_spec_rt.state_out = d1_so_rt;
            var hc0_spec_rt = hc0_spec_fc;
            hc0_spec_rt.mixed = hc_mx0_rt;
            var hc1_spec_rt = hc1_spec_fc;
            hc1_spec_rt.mixed = hc_mx1_rt;
            hc1_spec_rt.inj = hc_ij1_rt;
            var qsa_spec_rt = qsa_spec_fc;
            qsa_spec_rt.pacc = qsa_pa_rt;
            qsa_spec_rt.pml = qsa_ml_rt;

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_gdn.encodeDecode1DispStrided(ctx.dev, &ctx.pipelines, &enc, d1_spec_rt);
            _ = try turbonax_hc.encodeHcL2U2v(ctx.dev, &ctx.pipelines, &enc, hc0_spec_rt);
            _ = try turbonax_hc.encodeHcL2U2v(ctx.dev, &ctx.pipelines, &enc, hc1_spec_rt);
            _ = try turbonax_qsa.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, qsa_spec_rt);
            if (forward_dataflow.q2RerankK32Enabled()) {
                const pso_q2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_nax_int8.q2_lm_head.q2_rerank_blk_lse_bundle);
                try turbonax_nax_int8.q2_lm_head.encodeQ2RerankBlkWithPso(
                    &enc, pso_q2, q2_spec, q2_x, q2_wq, q2_ws, q2_ov, q2_oi, q2_om, q2_os, q2_id_rt, q2_lp_rt,
                );
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_gdn.encodeDecode1DispStridedFc(ctx.dev, &fc_cache, &enc, d1_spec_fc);
            _ = try turbonax_hc.encodeHcL2U2vFc(ctx.dev, &fc_cache, &enc, hc0_spec_fc);
            _ = try turbonax_hc.encodeHcL2U2vFc(ctx.dev, &fc_cache, &enc, hc1_spec_fc);
            _ = try turbonax_qsa.encodeDecodePartsFc(ctx.dev, &fc_cache, &enc, qsa_spec_fc);
            if (forward_dataflow.q2RerankK32Enabled()) {
                try turbonax_nax_int8.q2_lm_head.encodeQ2RerankBlkLseFc(
                    ctx.dev, &fc_cache, &enc, q2_spec, q2_x, q2_wq, q2_ws, q2_ov, q2_oi, q2_om, q2_os, q2_id_fc, q2_lp_fc,
                );
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        try testing.expectEqual(count_after_warm, fc_cache.count());
        try testing.expectEqualSlices(u16, d1_xr_rt.hostSlice(u16).?, d1_xr_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, d1_co_rt.hostSlice(u16).?, d1_co_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, d1_so_rt.hostSlice(u16).?, d1_so_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, hc_mx0_rt.hostSlice(u16).?, hc_mx0_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, hc_mx1_rt.hostSlice(u16).?, hc_mx1_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, hc_ij1_rt.hostSlice(u16).?, hc_ij1_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(qsa_pa_rt.hostSlice(f32).?), std.mem.sliceAsBytes(qsa_pa_fc.hostSlice(f32).?));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(qsa_ml_rt.hostSlice(f32).?), std.mem.sliceAsBytes(qsa_ml_fc.hostSlice(f32).?));
        if (forward_dataflow.q2RerankK32Enabled()) {
            try testing.expectEqualSlices(i32, q2_id_rt.hostSlice(i32).?, q2_id_fc.hostSlice(i32).?);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(q2_lp_rt.hostSlice(f32).?), std.mem.sliceAsBytes(q2_lp_fc.hostSlice(f32).?));
        }
    }

    // ── Part 4: oQ4e Q8-G64 RowExactAffineQmvCore (single r1/r2/r4 + Group4 M=1) ──
    {
        try arena.reset();
        const k_q8: i32 = 512;
        const n0: i32 = 256;
        const n1: i32 = 128;
        const n2: i32 = 64;
        const n3: i32 = 32;
        const x1 = try arena.allocTensor(&.{ 1, k_q8 }, .bfloat16);
        const x2 = try arena.allocTensor(&.{ 2, k_q8 }, .bfloat16);
        const x4 = try arena.allocTensor(&.{ 4, k_q8 }, .bfloat16);
        const mkQ8 = struct {
            fn init(ar: *qs.Arena, s: *u64, n_dim: i32, k_dim: i32) !model_weights.LinearTensor {
                const wq = try ar.allocTensor(&.{ n_dim, @divExact(k_dim, 4) }, .uint32);
                const sc = try ar.allocTensor(&.{ n_dim, @divExact(k_dim, 64) }, .bfloat16);
                const bi = try ar.allocTensor(&.{ n_dim, @divExact(k_dim, 64) }, .bfloat16);
                fill.u32Slice(s, wq);
                fill.bfSlice(s, sc);
                fill.bfSlice(s, bi);
                return .{ .affine = .{ .w_q = wq, .scales = sc, .biases = bi, .bits = 8, .group_size = 64 } };
            }
        }.init;
        fill.bfSlice(&seed, x1);
        fill.bfSlice(&seed, x2);
        fill.bfSlice(&seed, x4);
        const q8_0 = try mkQ8(&arena, &seed, n0, k_q8);
        const q8_1 = try mkQ8(&arena, &seed, n1, k_q8);
        const q8_2 = try mkQ8(&arena, &seed, n2, k_q8);
        const q8_3 = try mkQ8(&arena, &seed, n3, k_q8);
        const y1_rt = try arena.allocTensor(&.{ 1, n0 }, .bfloat16);
        const y1_fc = try arena.allocTensor(&.{ 1, n0 }, .bfloat16);
        const y2_rt = try arena.allocTensor(&.{ 2, n0 }, .bfloat16);
        const y2_fc = try arena.allocTensor(&.{ 2, n0 }, .bfloat16);
        const y4_rt = try arena.allocTensor(&.{ 4, n0 }, .bfloat16);
        const y4_fc = try arena.allocTensor(&.{ 4, n0 }, .bfloat16);
        const g4_y0_rt = try arena.allocTensor(&.{ 1, n0 }, .bfloat16);
        const g4_y1_rt = try arena.allocTensor(&.{ 1, n1 }, .bfloat16);
        const g4_y2_rt = try arena.allocTensor(&.{ 1, n2 }, .bfloat16);
        const g4_y3_rt = try arena.allocTensor(&.{ 1, n3 }, .bfloat16);
        const g4_y0_fc = try arena.allocTensor(&.{ 1, n0 }, .bfloat16);
        const g4_y1_fc = try arena.allocTensor(&.{ 1, n1 }, .bfloat16);
        const g4_y2_fc = try arena.allocTensor(&.{ 1, n2 }, .bfloat16);
        const g4_y3_fc = try arena.allocTensor(&.{ 1, n3 }, .bfloat16);

        const bf_lin: model_weights.LinearTensor = .{ .bf16 = dummyTensor(&.{ 4, 4 }, .bfloat16) };
        const oqHc: model_weights.HcTensorBlock = .{ .hc_norm = dummyTensor(&.{2048}, .bfloat16), .down = bf_lin, .up = bf_lin };
        var cfg: config.Config = .{};
        cfg.hidden_size = 2048;
        cfg.rms_norm_eps = 1e-6;
        var layers = [_]model_weights.LayerTensors{.{
            .hc_attn = oqHc,
            .hc_mlp = oqHc,
            .attn = .{ .full = .{
                .q_proj = q8_0,
                .k_proj = q8_1,
                .v_proj = q8_2,
                .o_proj = q8_0,
                .idx_qk = q8_3,
                .q_norm = dummyTensor(&.{256}, .bfloat16),
                .k_norm = dummyTensor(&.{256}, .bfloat16),
                .idx_q_norm = dummyTensor(&.{128}, .bfloat16),
                .idx_k_norm = dummyTensor(&.{128}, .bfloat16),
            } },
            .moe = .{
                .router = bf_lin,
                .experts = .{ .bf16 = .{ .gu_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16), .dn_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16) } },
                .shared_gate = bf_lin,
                .shared_up = bf_lin,
                .shared_down = bf_lin,
                .shared_expert_gate = bf_lin,
            },
            .ple = null,
        }};
        var w: model_weights.LoadedQwen4Weights = undefined;
        w.final_mixer = oqHc;
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = bf_lin;
        w.lm_head_q2 = null;
        w.fc_pipelines_prewarmed = true;

        var fc_cache = qs.PipelineCache.init(alloc);
        defer fc_cache.deinit();

        const g4_fc: turbonax_nax_bf16.row_exact_qmv.Group4Spec = .{
            .x_in = x1,
            .m0 = .{ .w_q = q8_0.affine.w_q, .scales = q8_0.affine.scales, .biases = q8_0.affine.biases },
            .m1 = .{ .w_q = q8_1.affine.w_q, .scales = q8_1.affine.scales, .biases = q8_1.affine.biases },
            .m2 = .{ .w_q = q8_2.affine.w_q, .scales = q8_2.affine.scales, .biases = q8_2.affine.biases },
            .m3 = .{ .w_q = q8_3.affine.w_q, .scales = q8_3.affine.scales, .biases = q8_3.affine.biases },
            .y0 = g4_y0_fc, .y1 = g4_y1_fc, .y2 = g4_y2_fc, .y3 = g4_y3_fc,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try testing.expectError(error.PipelineNotPrepared, turbonax_nax_bf16.row_exact_qmv.encodeQ8G64Fc(ctx.dev, &fc_cache, &enc, .{ .x_in = x1, .w_q = q8_0.affine.w_q, .scales = q8_0.affine.scales, .biases = q8_0.affine.biases, .y_out = y1_fc }));
            try testing.expectError(error.PipelineNotPrepared, turbonax_nax_bf16.row_exact_qmv.encodeQ8G64Fc(ctx.dev, &fc_cache, &enc, .{ .x_in = x2, .w_q = q8_0.affine.w_q, .scales = q8_0.affine.scales, .biases = q8_0.affine.biases, .y_out = y2_fc }));
            try testing.expectError(error.PipelineNotPrepared, turbonax_nax_bf16.row_exact_qmv.encodeQ8G64Fc(ctx.dev, &fc_cache, &enc, .{ .x_in = x4, .w_q = q8_0.affine.w_q, .scales = q8_0.affine.scales, .biases = q8_0.affine.biases, .y_out = y4_fc }));
            try testing.expectError(error.PipelineNotPrepared, turbonax_nax_bf16.row_exact_qmv.encodeGroup4Q8G64Fc(ctx.dev, &fc_cache, &enc, g4_fc));
            enc.end();
        }
        const n_warmed = try warmModelFixedFcPipelines(ctx.dev, &fc_cache, cfg, &w, null);
        try testing.expectEqual(@as(usize, 4), n_warmed); // single r1/r2/r4 + Group4 M=1
        const count_after_warm = fc_cache.count();

        {
            var g4_rt = g4_fc;
            g4_rt.y0 = g4_y0_rt;
            g4_rt.y1 = g4_y1_rt;
            g4_rt.y2 = g4_y2_rt;
            g4_rt.y3 = g4_y3_rt;
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x1, .w_q = q8_0.affine.w_q, .scales = q8_0.affine.scales, .biases = q8_0.affine.biases, .y_out = y1_rt });
            _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x2, .w_q = q8_0.affine.w_q, .scales = q8_0.affine.scales, .biases = q8_0.affine.biases, .y_out = y2_rt });
            _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x4, .w_q = q8_0.affine.w_q, .scales = q8_0.affine.scales, .biases = q8_0.affine.biases, .y_out = y4_rt });
            _ = try turbonax_nax_bf16.row_exact_qmv.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, g4_rt);
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64Fc(ctx.dev, &fc_cache, &enc, .{ .x_in = x1, .w_q = q8_0.affine.w_q, .scales = q8_0.affine.scales, .biases = q8_0.affine.biases, .y_out = y1_fc });
            _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64Fc(ctx.dev, &fc_cache, &enc, .{ .x_in = x2, .w_q = q8_0.affine.w_q, .scales = q8_0.affine.scales, .biases = q8_0.affine.biases, .y_out = y2_fc });
            _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64Fc(ctx.dev, &fc_cache, &enc, .{ .x_in = x4, .w_q = q8_0.affine.w_q, .scales = q8_0.affine.scales, .biases = q8_0.affine.biases, .y_out = y4_fc });
            _ = try turbonax_nax_bf16.row_exact_qmv.encodeGroup4Q8G64Fc(ctx.dev, &fc_cache, &enc, g4_fc);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try testing.expectEqual(count_after_warm, fc_cache.count());
        try testing.expectEqualSlices(u16, y1_rt.hostSlice(u16).?, y1_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, y2_rt.hostSlice(u16).?, y2_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, y4_rt.hostSlice(u16).?, y4_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, g4_y0_rt.hostSlice(u16).?, g4_y0_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, g4_y1_rt.hostSlice(u16).?, g4_y1_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, g4_y2_rt.hostSlice(u16).?, g4_y2_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, g4_y3_rt.hostSlice(u16).?, g4_y3_fc.hostSlice(u16).?);
    }
}
