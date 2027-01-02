// SPDX-License-Identifier: Apache-2.0
//! GPU tests for load-time `[[function_constant]]` prewarming (`warmModelFixedFcPipelines`)
//! and fail-closed `require_fc` dispatch across all 12 specialized kernel families (`qwen4#73`,
//! `qwen4#82`). Kept out of `src/metal_executor.zig` because `zig build test` opens no GPU
//! device (`#107`).

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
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
const fc_dispatch = qwen4.fc_dispatch;
const linear_dispatch = qwen4.linear_dispatch;
const step_kernels = qwen4.step_kernels;
const metal_executor = qwen4.metal_executor;
const served_aot = metal_executor.served_aot;
const registerServedMetallib = metal_executor.registerServedMetallib;
const warmModelFixedFcPipelines = metal_executor.warmModelFixedFcPipelines;
const oq4e_pack_layout = @import("oq4e_pack_layout.zig");

fn runtimeCompileCount(dev: qs.Device) u64 {
    return if (@hasDecl(qs.Device, "runtimeCompileCount")) dev.runtimeCompileCount() else 0;
}

/// What an oQ4e pack with a full attention layer needs besides the kernels for its matrices.
fn warmOq4eFullAttn(dev: qs.Device, cache: *qs.PipelineCache) !void {
    const unified = turbonax_qsa.qsa_unified;
    _ = try turbonax_qsa.prewarmDecodePartsFc(dev, cache, .{ .ratio = 4, .kb = 512, .bl_s2 = 1, .q_s1 = 256, .q_s3 = 1, .k_s2 = 256, .k_s3 = 1, .v_s2 = 256, .v_s3 = 1 });
    if (dev.info.supportsNax()) _ = try turbonax_qsa.prewarmPrefillNaxI8PairedFc(dev, cache, .{});
    _ = try turbonax_qsa.prewarmPrepIdxQFc(dev, cache, 64, true, 640, 1, 1);
    for ([_]turbonax_qsa.SelectPackedPolicy{ .f16_t512_k512_d8, .f32_t512_k512_d11, .f16_t128_k512_d8, .f16_t512_k512_d11 }) |policy| {
        _ = try turbonax_qsa.prewarmSelectPackedFc(dev, cache, policy, 4);
    }
    _ = try turbonax_qsa.prewarmPoolKPrepWithTail(dev, cache, 4, 64);
    _ = try turbonax_qsa.prewarmPoolKPrepWithTailDyn(dev, cache, 4, 64);
    _ = try turbonax_qsa.many_requests.prewarmCommitRequests(dev, cache);
    _ = try turbonax_qsa.many_requests.prewarmScoreSelectRequests(dev, cache);
    _ = try turbonax_qsa.many_requests.prewarmAttentionRequests(dev, cache);
    for ([_]u32{ 64, 65 }) |ns| {
        _ = try turbonax_qsa.prewarmDecodeMergeGate(dev, cache, .bf16, unified.OUT_DIM, .pre_sigmoid_bf16, ns);
    }
    for (forward_dataflow.QsaServingPolicy.gateEpiloguePrewarmSpecs(false)) |ge| {
        _ = try turbonax_qsa.prewarmAttnGateEpilogue(dev, cache, ge.epi, unified.OUT_DIM, ge.gate_mode, ge.rpt);
    }
    for ([_]turbonax_qsa.DenseSdpaUnifiedPlan{ .plan1, .plan2 }) |plan| {
        _ = try turbonax_qsa.prewarmDenseSdpaUnifiedChains(dev, cache, plan, false, false);
        _ = try turbonax_qsa.prewarmDenseSdpaUnifiedCombine(dev, cache, plan, .bf16, unified.OUT_DIM, .pre_sigmoid_bf16);
    }
}

/// `warmed` must hold the pipelines of one full attention layer with Q8-G64 matrices, no other and none less:
/// `o_proj` of `[n_out, k]`, and q, k, v and index projections of `n_group` rows.
fn expectQ8FullAttnWarmed(dev: qs.Device, warmed: *qs.PipelineCache, k: u32, n_out: u32, n_group: [4]u32) !void {
    var expected = qs.PipelineCache.init(std.testing.allocator);
    defer expected.deinit();
    const n_warmed = warmed.count();
    for ([_]*qs.PipelineCache{ &expected, warmed }) |cache| {
        for (turbonax_nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS) |rows| {
            _ = try turbonax_nax_bf16.prewarmQ8G64Fc(dev, cache, rows, n_out, k);
        }
        _ = try turbonax_nax_bf16.prewarmGroup4Q8G64M1Fc(dev, cache, k, n_group[0], n_group[1], n_group[2], n_group[3]);
        try warmOq4eFullAttn(dev, cache);
    }
    try std.testing.expectEqual(n_warmed, warmed.count());
    try std.testing.expectEqual(expected.count(), n_warmed);
}

/// The matrix with the rotation inside and the gate inputs beside it, for one row of an INT8 GDN matrix. A packed trunk
/// has neither.
const GDN_IN_INLINE_ROT_PIPELINES = 2;

/// The BF16 LM head in one launch for a batch of 9 to 16 rows. The base counts below hold the head for 1 to 8 rows.
const LM_HEAD_BATCH_PIPELINES = 8;

/// Pooled QSA many-requests pipelines (`turbonax#368` commit = 2, `#372`/`#374` score/select/split = 4, `#378` attention = 1).
const QSA_MANY_REQUESTS_PIPELINES = 7;

/// Pooled GDN kernels on HINT packs: lazy verify pool, replay pool, and pooled plain decode (#375).
const GDN_ROUNDS_PIPELINES = 3;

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

    const bf16Lin = struct {
        fn make(n: i32, k: i32) model_weights.LinearTensor {
            return .{ .bf16 = dummyTensor(&.{ n, k }, .bfloat16) };
        }
    }.make;
    const q8g128Lin = struct {
        fn make(n: i32, k: i32) model_weights.LinearTensor {
            return .{ .affine = .{
                .w_q = dummyTensor(&.{ n, @divExact(k, 4) }, .uint32),
                .scales = dummyTensor(&.{ n, @divExact(k, 128) }, .bfloat16),
                .biases = dummyTensor(&.{ n, @divExact(k, 128) }, .bfloat16),
                .bits = 8,
                .group_size = 128,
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
                .inject = q8Lin(4, 8192),
            };
        }
    }.make;

    const cfg = qwen4.served_model.withServedSizes(.{});
    const eps_bits: u32 = @bitCast(cfg.rms_norm_eps);
    const floor_s_bits: u32 = @bitCast(@as(f32, 1e-20));
    const moe_spec: turbonax_nax_int8.MoeUnifiedPrewarmSpec = .{
        .k_dim = 2048,
        .h_dim = 2048,
        .inter = 512,
        .ns = 512,
        .e_dim = 256,
    };

    const q2WidePrewarmCount = struct {
        fn count(vocab: u32) usize {
            // Mirrors `warmModelFixedFcPipelines` Tier-2 wide-M Q2 Pass-1 bundles + distinct WideNax rerank num_tgs.
            const nt_gemv = turbonax_nax_int8.q2_lm_head.numTgsForPass1Kernel(.gemv_bm1, vocab);
            const nt_nax = turbonax_nax_int8.q2_lm_head.numTgsForPass1Kernel(.nax_smallm, vocab);
            const nt_wide = turbonax_nax_int8.q2_lm_head.numTgsForPass1Kernel(.wide_nax, vocab);
            const rerank_extra: usize = if (forward_dataflow.q2RerankK32Enabled() and nt_wide != nt_gemv and nt_wide != nt_nax) 1 else 0;
            const max_group_rows = step_kernels.BatchGroupPolicy.configuredGroupRowsChecked(.hint8) catch step_kernels.BatchGroupPolicy.defaultGroupRows(.hint8);
            return step_kernels.Q2LmHeadPolicy.servedWidePass1BundlesForRows(max_group_rows).len + rerank_extra;
        }
    }.count;
    const assertQ2WideCached = struct {
        fn check(dev: qs.Device, cache: *qs.PipelineCache, hv2_fmt: ?turbonax_nax_int8.HintPromptFormat, vocab: u32, k_dim: u32) !void {
            const max_group_rows = step_kernels.BatchGroupPolicy.configuredGroupRowsChecked(.hint8) catch step_kernels.BatchGroupPolicy.defaultGroupRows(.hint8);
            for (step_kernels.Q2LmHeadPolicy.servedWidePass1BundlesForRows(max_group_rows)) |b| {
                _ = try cache.getOrCompileBundle(dev, b);
            }
            if (forward_dataflow.q2RerankK32Enabled()) {
                const nt_gemv = turbonax_nax_int8.q2_lm_head.numTgsForPass1Kernel(.gemv_bm1, vocab);
                const nt_nax = turbonax_nax_int8.q2_lm_head.numTgsForPass1Kernel(.nax_smallm, vocab);
                const nt_wide = turbonax_nax_int8.q2_lm_head.numTgsForPass1Kernel(.wide_nax, vocab);
                if (nt_wide != nt_gemv and nt_wide != nt_nax) {
                    const key: turbonax_nax_int8.q2_lm_head.Q2RerankBlkFcKey = .{ .vocab = vocab, .num_tgs = nt_wide, .n_tot = vocab, .k_dim = k_dim, .topk = 1 };
                    if (hv2_fmt) |fmt| {
                        _ = try turbonax_nax_int8.q2_lm_head.prewarmQ2RerankBlkHintV2LseFc(dev, cache, fmt, .float16, key);
                    } else {
                        _ = try turbonax_nax_int8.q2_lm_head.prewarmQ2RerankBlkLseFc(dev, cache, .float16, key);
                    }
                }
            }
        }
    }.check;

    // 1. HINT8 synthetic Qwen4-35B-A3B real-pack layout (GDN + FullAttn w/ PLE, HC JHS, BF16 router, Q2 LM head)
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
                    .in_proj_a = bf16Lin(32, 2048),
                    .in_proj_b = bf16Lin(32, 2048),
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
                    .router = bf16Lin(256, 2048),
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
                    .shared_expert_gate = bf16Lin(1, 2048),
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
                    .router = bf16Lin(256, 2048),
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
                    .shared_expert_gate = bf16Lin(1, 2048),
                },
                .ple = null,
            },
        };
        var w: model_weights.LoadedQwen4Weights = .forTest(.hint8);
        w.final_mixer = h8Hc();
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = h8Lin(248320, 2048);
        w.lm_head_q2 = .{
            .wq_q2 = dummyTensor(&.{ 248320, 128 }, .uint32),
            .ws_q2 = dummyTensor(&.{ 248320, 32 }, .bfloat16),
            .wb_q2 = dummyTensor(&.{ 248320, 32 }, .bfloat16),
            .suppress_mask = dummyTensor(&.{248320}, .uint8),
            .vocab = 248320,
            .k_dim = 2048,
        };

        const rt0 = runtimeCompileCount(ctx.dev);
        const miss0 = catalog.precompiled_catalog.missCount();
        const t0 = gpu_step.monotonicNowNs();
        const n_h8 = try warmModelFixedFcPipelines(ctx.dev, &pcache, cfg, &w, null);
        const t1 = gpu_step.monotonicNowNs();
        const rt1 = runtimeCompileCount(ctx.dev);
        const miss1 = catalog.precompiled_catalog.missCount();
        // Verify every active unified HINT8 graph across MoE (policy-derived max_m=4: 13 incl. #250 Router-in-S1), GDN (19), QSA (9), and HC (L1+L2 M=1..8)
        // is ALREADY cached with zero additional PSO creations.
        const count_after_h8 = pcache.count();
        var moe_spec_h8 = moe_spec;
        moe_spec_h8.max_m = forward_dataflow.MoeServingPolicy.maxUnifiedM(.hint8);
        const h8_moe_warmed = try turbonax_nax_int8.prewarmMoeUnifiedPack(ctx.dev, &pcache, .hint8, moe_spec_h8);
        try testing.expectEqual(@as(u32, 1 + 3 * forward_dataflow.MoeServingPolicy.maxUnifiedM(.hint8)), h8_moe_warmed);
        _ = try turbonax_gdn.prewarmNormGateUnifiedBf16Fc(ctx.dev, &pcache, .{ .hv = 32, .head_dim = 128, .z_off = 0, .z_stride = 4096, .eps_bits = eps_bits });
        _ = try turbonax_gdn.prewarmNormGateUnifiedBf16Fc(ctx.dev, &pcache, .{ .hv = 32, .head_dim = 128, .z_off = 8192, .z_stride = 12288, .eps_bits = eps_bits });
        _ = try turbonax_gdn.prewarmNormGateUnifiedRotFc(ctx.dev, &pcache, .{ .hv = 32, .z_off = 0, .z_stride = 4096, .eps_bits = eps_bits });
        _ = try turbonax_gdn.prewarmNormGateUnifiedRotFc(ctx.dev, &pcache, .{ .hv = 32, .z_off = 8192, .z_stride = 12288, .eps_bits = eps_bits });
        for ([_]u32{ 1, 4 }) |rps| {
            _ = try turbonax_gdn.prewarmNormGateUnifiedQuantFc(ctx.dev, &pcache, .{ .hv = 32, .z_off = 8192, .z_stride = 12288, .eps_bits = eps_bits, .floor_s_bits = floor_s_bits, .rows_per_sg = rps });
        }
        _ = try turbonax_gdn.prewarmDecode1DispTl1Fc(ctx.dev, &pcache, .{ .qs_stride = 12288, .ab_stride = 32, .a_off = 0, .b_off = 0, .z_off = 8192, .z_stride = 12288, .eps_bits = eps_bits });
        _ = try turbonax_gdn.pool_dispatch.prewarmDecode1DispPoolRotFc(ctx.dev, &pcache, .{ .qs_stride = 12288, .ab_stride = 32, .a_off = 0, .b_off = 0, .z_off = 8192, .z_stride = 12288, .eps_bits = eps_bits });
        _ = try turbonax_gdn.prewarmStepSplit4DecFc(ctx.dev, &pcache, .{ .state_dtype = .bfloat16, .tl = 8, .qs_stride = 12288, .ab_stride = 32, .a_off = 0, .b_off = 0 });
        for (turbonax_gdn.gdn_unified.VER_LIN_BF16_TLS) |tl| {
            _ = try pcache.getOrCompileBundle(ctx.dev, try turbonax_gdn.gdn_unified.stepVerLinBundle(tl));
        }
        for (turbonax_gdn.gdn_unified.VER_TREE_BF16_TLS) |tl| {
            _ = try pcache.getOrCompileBundle(ctx.dev, try turbonax_gdn.gdn_unified.stepVerTreeBundle(tl));
        }
        _ = try turbonax_qsa.prewarmPoolKPrepWithTail(ctx.dev, &pcache, 4, @min(@as(u32, 128), cfg.rotaryDims()));
        _ = try turbonax_qsa.prewarmPoolKPrepWithTailDyn(ctx.dev, &pcache, 4, @min(@as(u32, 128), cfg.rotaryDims()));
        _ = try pcache.getOrCompileBundle(ctx.dev, turbonax_qsa.qsa_unified.PREP_DIRECT_KV_KRAW_IDXQ_BUNDLE);
        for ([_]u32{ 64, 65 }) |ns| {
            _ = try turbonax_qsa.prewarmDecodeMergeGate(ctx.dev, &pcache, .fwht256_rot, turbonax_qsa.qsa_unified.JOINED_Q_STRIDE, .raw_exact_exp, ns);
        }
        for (forward_dataflow.QsaServingPolicy.gateEpiloguePrewarmSpecs(true)) |ge| {
            _ = try turbonax_qsa.prewarmAttnGateEpilogue(ctx.dev, &pcache, ge.epi, turbonax_qsa.qsa_unified.JOINED_Q_STRIDE, ge.gate_mode, ge.rpt);
        }
        _ = try turbonax_qsa.prewarmDenseSdpaUnifiedChains(ctx.dev, &pcache, .plan1, false, false);
        _ = try turbonax_qsa.prewarmDenseSdpaUnifiedChains(ctx.dev, &pcache, .plan1, false, true);
        _ = try turbonax_qsa.prewarmDenseSdpaUnifiedChains(ctx.dev, &pcache, .plan1, true, true);
        _ = try turbonax_qsa.prewarmDenseSdpaUnifiedCombine(ctx.dev, &pcache, .plan1, .fwht256_rot, turbonax_qsa.qsa_unified.JOINED_Q_STRIDE, .raw_exact_exp);
        var m_hc: u32 = 1;
        while (m_hc <= turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) : (m_hc += 1) {
            for ([_]bool{ false, true }) |wi| {
                for ([_]bool{ false, true }) |ww| {
                    _ = try turbonax_hc.prewarmHcL1UnifiedFc(ctx.dev, &pcache, .hint8, ww, wi, m_hc);
                }
            }
        }
        var m_l2: u32 = 1;
        while (m_l2 <= turbonax_hc.hc_unified.l2MaxKernelRows(.hint8)) : (m_l2 += 1) {
            for ([_]bool{ false, true }) |wi| {
                _ = try turbonax_hc.prewarmHcL2UnifiedFc(ctx.dev, &pcache, .hint8, wi, m_l2);
            }
        }
        _ = try turbonax_qsa.prewarmPrefillNaxI8PairedFc(ctx.dev, &pcache, .{});
        _ = try turbonax_qsa.many_requests.prewarmCommitRequests(ctx.dev, &pcache);
        _ = try turbonax_qsa.many_requests.prewarmScoreSelectRequests(ctx.dev, &pcache);
        _ = try turbonax_qsa.many_requests.prewarmAttentionRequests(ctx.dev, &pcache);
        try assertQ2WideCached(ctx.dev, &pcache, null, 248320, 2048);
        try testing.expectEqual(count_after_h8, pcache.count());
        // Derive expected HINT8 prewarm count from serving policy helpers (non-policy base + MoE Form 2 + QSA gate epi):
        // base = 244 (246 with k32; incl. turbonax#264 QsaPoolKPrepWithTailDyn + turbonax#263 5 BF16 LM-head BM in {4..8}),
        // HC L2 native 9..16 (turbonax#384) = (l2MaxKernelRows(.hint8) - MAX_KERNEL_M_ROWS) * 2 (=16),
        // MoE = 1 + 3 * maxUnifiedM(.hint8) (=13 incl. #250 Router-in-S1, dropping 36 unused M=5..16 pipelines),
        // QSA gate epi = gateEpiloguePrewarmSpecs(true).len (=2, dropping unused .fwht256_quant_i8).
        const hc_l2_16_pipelines: usize = @as(usize, turbonax_hc.hc_unified.l2MaxKernelRows(.hint8) - turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) * 2;
        const h8_base: usize = if (forward_dataflow.q2RerankK32Enabled()) 246 else 244;
        const expected_h8: usize = h8_base + hc_l2_16_pipelines + LM_HEAD_BATCH_PIPELINES + QSA_MANY_REQUESTS_PIPELINES + GDN_ROUNDS_PIPELINES + GDN_IN_INLINE_ROT_PIPELINES +
            q2WidePrewarmCount(248320) +
            @as(usize, 1 + 3 * forward_dataflow.MoeServingPolicy.maxUnifiedM(.hint8)) +
            forward_dataflow.QsaServingPolicy.gateEpiloguePrewarmSpecs(true).len;
        try testing.expectEqual(expected_h8, n_h8);
        if (served_aot.enabled) {
            try testing.expectEqual(rt0, rt1);
            try testing.expectEqual(miss0, miss1);
        }
        std.debug.print("[qwen4-208-warm] HINT8: fc_warmed={d} (moe_max_m={d}) fc_warm_ms={d:.2} rt_jit={d} catalog_miss_count={d}\n", .{
            n_h8, moe_spec_h8.max_m, gpu_step.elapsedMs(t0, t1), rt1 -| rt0, miss1 -| miss0,
        });
    }

    const hintPromptPackCount = struct {
        fn count(fmt: turbonax_nax_int8.HintPromptFormat) usize {
            // Mirrors `turbonax_nax_int8.prewarmHintPrompt`: `hintPromptBundles(fmt)` (4 hybrid
            // M=17..511 + 4 inline Coop B256 M=512..7168) plus `hint4v2UnpackBundle(fmt)` when served.
            const unpack_n: usize = if (turbonax_nax_int8.hint4v2UnpackBundle(fmt)) |_| 1 else |_| 0;
            return turbonax_nax_int8.hintPromptBundles(fmt).len + unpack_n;
        }
    }.count;

    // 2. HINT4L synthetic Qwen4-35B-A3B real-pack layout (HINT4L experts + HINT8 shared expert & HC + BF16 router, Q2 LM head)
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
                    .in_proj_a = bf16Lin(32, 2048),
                    .in_proj_b = bf16Lin(32, 2048),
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
                    .router = bf16Lin(256, 2048),
                    .experts = .{ .hint4l = .{
                        .gu_w = dummyTensor(&.{ 256, 1024, 1024 }, .uint8),
                        .gu_m = dummyTensor(&.{ 256, 1024, 8 }, .uint64),
                        .gu_s = dummyTensor(&.{ 256, 8, 1024 }, .float32),
                        .gu_s_enb = dummyTensor(&.{ 256, 1024, 8 }, .float32),
                        .dn_w = dummyTensor(&.{ 256, 2048, 256 }, .uint8),
                        .dn_m = dummyTensor(&.{ 256, 2048, 2 }, .uint64),
                        .dn_s = dummyTensor(&.{ 256, 2, 2048 }, .float32),
                        .dn_s_enb = dummyTensor(&.{ 256, 2048, 2 }, .float32),
                    } },
                    .shared_gate = h8Lin(512, 2048),
                    .shared_up = h8Lin(512, 2048),
                    .shared_gate_up = h8Lin(1024, 2048),
                    .shared_down = h8Lin(2048, 512),
                    .shared_expert_gate = bf16Lin(1, 2048),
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
                    .router = bf16Lin(256, 2048),
                    .experts = .{ .hint4l = .{
                        .gu_w = dummyTensor(&.{ 256, 1024, 1024 }, .uint8),
                        .gu_m = dummyTensor(&.{ 256, 1024, 8 }, .uint64),
                        .gu_s = dummyTensor(&.{ 256, 8, 1024 }, .float32),
                        .gu_s_enb = dummyTensor(&.{ 256, 1024, 8 }, .float32),
                        .dn_w = dummyTensor(&.{ 256, 2048, 256 }, .uint8),
                        .dn_m = dummyTensor(&.{ 256, 2048, 2 }, .uint64),
                        .dn_s = dummyTensor(&.{ 256, 2, 2048 }, .float32),
                        .dn_s_enb = dummyTensor(&.{ 256, 2048, 2 }, .float32),
                    } },
                    .shared_gate = h8Lin(512, 2048),
                    .shared_up = h8Lin(512, 2048),
                    .shared_gate_up = h8Lin(1024, 2048),
                    .shared_down = h8Lin(2048, 512),
                    .shared_expert_gate = bf16Lin(1, 2048),
                },
                .ple = null,
            },
        };
        var w: model_weights.LoadedQwen4Weights = .forTest(.hint8);
        w.final_mixer = h8Hc();
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = h8Lin(248320, 2048);
        w.lm_head_q2 = .{
            .wq_q2 = dummyTensor(&.{ 248320, 128 }, .uint32),
            .ws_q2 = dummyTensor(&.{ 248320, 32 }, .bfloat16),
            .wb_q2 = dummyTensor(&.{ 248320, 32 }, .bfloat16),
            .suppress_mask = dummyTensor(&.{248320}, .uint8),
            .vocab = 248320,
            .k_dim = 2048,
        };

        const rt0 = runtimeCompileCount(ctx.dev);
        const miss0 = catalog.precompiled_catalog.missCount();
        const t0 = gpu_step.monotonicNowNs();
        const n_h4l = try warmModelFixedFcPipelines(ctx.dev, &pcache, cfg, &w, null);
        const t1 = gpu_step.monotonicNowNs();
        const rt1 = runtimeCompileCount(ctx.dev);
        const miss1 = catalog.precompiled_catalog.missCount();
        const count_after_h4l = pcache.count();
        var moe_spec_h4l = moe_spec;
        moe_spec_h4l.max_m = forward_dataflow.MoeServingPolicy.maxUnifiedM(.hint4l);
        const h4l_moe_warmed = try turbonax_nax_int8.prewarmMoeUnifiedPack(ctx.dev, &pcache, .hint4l, moe_spec_h4l);
        try testing.expectEqual(@as(u32, 1 + 3 * forward_dataflow.MoeServingPolicy.maxUnifiedM(.hint4l)), h4l_moe_warmed);
        try turbonax_nax_int8.prewarmHintPrompt(ctx.dev, &pcache, .hint4l);
        var m_hc: u32 = 1;
        while (m_hc <= turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) : (m_hc += 1) {
            for ([_]bool{ false, true }) |wi| {
                for ([_]bool{ false, true }) |ww| {
                    _ = try turbonax_hc.prewarmHcL1UnifiedFc(ctx.dev, &pcache, .hint8, ww, wi, m_hc);
                }
            }
        }
        var m_l2: u32 = 1;
        while (m_l2 <= turbonax_hc.hc_unified.l2MaxKernelRows(.hint8)) : (m_l2 += 1) {
            for ([_]bool{ false, true }) |wi| {
                _ = try turbonax_hc.prewarmHcL2UnifiedFc(ctx.dev, &pcache, .hint8, wi, m_l2);
            }
        }
        _ = try turbonax_qsa.prewarmPrefillNaxI8PairedFc(ctx.dev, &pcache, .{});
        _ = try turbonax_qsa.many_requests.prewarmCommitRequests(ctx.dev, &pcache);
        _ = try turbonax_qsa.many_requests.prewarmScoreSelectRequests(ctx.dev, &pcache);
        _ = try turbonax_qsa.many_requests.prewarmAttentionRequests(ctx.dev, &pcache);
        try assertQ2WideCached(ctx.dev, &pcache, null, 248320, 2048);
        try testing.expectEqual(count_after_h4l, pcache.count());
        // Derive expected HINT4L prewarm count from serving policy helpers + turbonax's prompt pack
        // (2 fewer legacy hint8_moe tasks than HINT8 base; prompt pack = 4 hybrid + 4 inline Coop).
        const hc_l2_16_pipelines: usize = @as(usize, turbonax_hc.hc_unified.l2MaxKernelRows(.hint8) - turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) * 2;
        const h4l_base: usize = if (forward_dataflow.q2RerankK32Enabled()) 244 else 242;
        const expected_h4l: usize = h4l_base + hc_l2_16_pipelines + LM_HEAD_BATCH_PIPELINES + QSA_MANY_REQUESTS_PIPELINES + GDN_ROUNDS_PIPELINES + GDN_IN_INLINE_ROT_PIPELINES +
            q2WidePrewarmCount(248320) +
            @as(usize, 1 + 3 * forward_dataflow.MoeServingPolicy.maxUnifiedM(.hint4l)) +
            hintPromptPackCount(.hint4l) +
            forward_dataflow.QsaServingPolicy.gateEpiloguePrewarmSpecs(true).len;
        try testing.expectEqual(expected_h4l, n_h4l);
        if (served_aot.enabled) {
            try testing.expectEqual(rt0, rt1);
            try testing.expectEqual(miss0, miss1);
        }
        std.debug.print("[qwen4-208-warm] HINT4L: fc_warmed={d} (moe_max_m={d}) fc_warm_ms={d:.2} rt_jit={d} catalog_miss_count={d}\n", .{
            n_h4l, moe_spec_h4l.max_m, gpu_step.elapsedMs(t0, t1), rt1 -| rt0, miss1 -| miss0,
        });
    }

    // 2b. Served HINTv2 synthetic Qwen4-35B-A3B real-pack layouts (HINT4v2/HINT5v2/HINT6v2 when served)
    for ([_]config.Hint8ExpertFormat{ .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |ef| {
        if (!model_weights.servesHintV2Experts(ef)) continue;
        const pfmt = forward_dataflow.hintPromptFormatFor(ef).?;
        const upack = forward_dataflow.moeUnifiedPackFor(pfmt);
        const bits: i32 = @intCast(pfmt.facts().bits);
        var pcache = qs.PipelineCache.init(alloc);
        defer pcache.deinit();
        var layers = [_]model_weights.LayerTensors{
            .{
                .hc_attn = h8Hc(),
                .hc_mlp = h8Hc(),
                .attn = .{ .linear = .{
                    .in_proj_qkv = h8Lin(8192, 2048),
                    .in_proj_z = h8Lin(4096, 2048),
                    .in_proj_a = bf16Lin(32, 2048),
                    .in_proj_b = bf16Lin(32, 2048),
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
                    .router = bf16Lin(256, 2048),
                    .experts = .{ .hint_v2 = .{
                        .format = ef,
                        .gu_w = dummyTensor(&.{ 256, 1024, @divExact(2048 * bits, 8) }, .uint8),
                        .gu_m = dummyTensor(&.{ 256, 1024, 128 }, .uint8),
                        .gu_s = dummyTensor(&.{ 256, 8, 1024 }, .float32),
                        .gu_s_enb = dummyTensor(&.{ 256, 1024, 8 }, .float32),
                        .dn_w = dummyTensor(&.{ 256, 2048, @divExact(512 * bits, 8) }, .uint8),
                        .dn_m = dummyTensor(&.{ 256, 2048, 32 }, .uint8),
                        .dn_s = dummyTensor(&.{ 256, 2, 2048 }, .float32),
                        .dn_s_enb = dummyTensor(&.{ 256, 2048, 2 }, .float32),
                    } },
                    .shared_gate = h8Lin(512, 2048),
                    .shared_up = h8Lin(512, 2048),
                    .shared_gate_up = h8Lin(1024, 2048),
                    .shared_down = h8Lin(2048, 512),
                    .shared_expert_gate = bf16Lin(1, 2048),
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
                    .router = bf16Lin(256, 2048),
                    .experts = .{ .hint_v2 = .{
                        .format = ef,
                        .gu_w = dummyTensor(&.{ 256, 1024, @divExact(2048 * bits, 8) }, .uint8),
                        .gu_m = dummyTensor(&.{ 256, 1024, 128 }, .uint8),
                        .gu_s = dummyTensor(&.{ 256, 8, 1024 }, .float32),
                        .gu_s_enb = dummyTensor(&.{ 256, 1024, 8 }, .float32),
                        .dn_w = dummyTensor(&.{ 256, 2048, @divExact(512 * bits, 8) }, .uint8),
                        .dn_m = dummyTensor(&.{ 256, 2048, 32 }, .uint8),
                        .dn_s = dummyTensor(&.{ 256, 2, 2048 }, .float32),
                        .dn_s_enb = dummyTensor(&.{ 256, 2048, 2 }, .float32),
                    } },
                    .shared_gate = h8Lin(512, 2048),
                    .shared_up = h8Lin(512, 2048),
                    .shared_gate_up = h8Lin(1024, 2048),
                    .shared_down = h8Lin(2048, 512),
                    .shared_expert_gate = bf16Lin(1, 2048),
                },
                .ple = null,
            },
        };
        var w: model_weights.LoadedQwen4Weights = .forTest(.hint8);
        w.final_mixer = h8Hc();
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = h8Lin(248320, 2048);
        w.lm_head_q2 = .{
            .wq_q2 = dummyTensor(&.{ 248320, 128 }, .uint32),
            .ws_q2 = dummyTensor(&.{ 248320, 32 }, .bfloat16),
            .wb_q2 = dummyTensor(&.{ 248320, 32 }, .bfloat16),
            .suppress_mask = dummyTensor(&.{248320}, .uint8),
            .vocab = 248320,
            .k_dim = 2048,
        };

        const rt0 = runtimeCompileCount(ctx.dev);
        const miss0 = catalog.precompiled_catalog.missCount();
        const t0 = gpu_step.monotonicNowNs();
        const n_v2 = try warmModelFixedFcPipelines(ctx.dev, &pcache, cfg, &w, null);
        const t1 = gpu_step.monotonicNowNs();
        const rt1 = runtimeCompileCount(ctx.dev);
        const miss1 = catalog.precompiled_catalog.missCount();
        const count_after_v2 = pcache.count();
        var moe_spec_v2 = moe_spec;
        moe_spec_v2.max_m = forward_dataflow.MoeServingPolicy.maxUnifiedM(upack);
        const v2_moe_warmed = try turbonax_nax_int8.prewarmMoeUnifiedPack(ctx.dev, &pcache, upack, moe_spec_v2);
        // Few rows of HINT4v2 experts beside an INT8 shared expert have a stage 2 that rotates the activations itself.
        const mid_fused: u32 = if (ef == .hint4v2_s16d16) @min(turbonax_nax_int8.FUSED_MID_S2_MAX_M, moe_spec_v2.max_m) else 0;
        try testing.expectEqual(1 + 3 * forward_dataflow.MoeServingPolicy.maxUnifiedM(upack) + mid_fused, v2_moe_warmed);
        try turbonax_nax_int8.prewarmHintPrompt(ctx.dev, &pcache, pfmt);
        _ = try pcache.getOrCompileBundle(ctx.dev, try turbonax_nax_int8.hint4v2UnpackBundle(pfmt));
        var m_hc: u32 = 1;
        while (m_hc <= turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) : (m_hc += 1) {
            for ([_]bool{ false, true }) |wi| {
                for ([_]bool{ false, true }) |ww| {
                    _ = try turbonax_hc.prewarmHcL1UnifiedFc(ctx.dev, &pcache, .hint8, ww, wi, m_hc);
                }
            }
        }
        var m_l2: u32 = 1;
        while (m_l2 <= turbonax_hc.hc_unified.l2MaxKernelRows(.hint8)) : (m_l2 += 1) {
            for ([_]bool{ false, true }) |wi| {
                _ = try turbonax_hc.prewarmHcL2UnifiedFc(ctx.dev, &pcache, .hint8, wi, m_l2);
            }
        }
        _ = try turbonax_qsa.prewarmPrefillNaxI8PairedFc(ctx.dev, &pcache, .{});
        _ = try turbonax_qsa.many_requests.prewarmCommitRequests(ctx.dev, &pcache);
        _ = try turbonax_qsa.many_requests.prewarmScoreSelectRequests(ctx.dev, &pcache);
        _ = try turbonax_qsa.many_requests.prewarmAttentionRequests(ctx.dev, &pcache);
        try assertQ2WideCached(ctx.dev, &pcache, null, 248320, 2048);
        try testing.expectEqual(count_after_v2, pcache.count());
        const hc_l2_16_pipelines: usize = @as(usize, turbonax_hc.hc_unified.l2MaxKernelRows(.hint8) - turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) * 2;
        const v2_base: usize = if (forward_dataflow.q2RerankK32Enabled()) 244 else 242;
        const expected_v2: usize = v2_base + hc_l2_16_pipelines + LM_HEAD_BATCH_PIPELINES + QSA_MANY_REQUESTS_PIPELINES + GDN_ROUNDS_PIPELINES + GDN_IN_INLINE_ROT_PIPELINES + mid_fused +
            q2WidePrewarmCount(248320) +
            @as(usize, 1 + 3 * forward_dataflow.MoeServingPolicy.maxUnifiedM(upack)) +
            hintPromptPackCount(pfmt) +
            forward_dataflow.QsaServingPolicy.gateEpiloguePrewarmSpecs(true).len;
        try testing.expectEqual(expected_v2, n_v2);
        if (served_aot.enabled) {
            try testing.expectEqual(rt0, rt1);
            try testing.expectEqual(miss0, miss1);
        }
        std.debug.print("[qwen4-208-warm] {s}: fc_warmed={d} (moe_max_m={d}) fc_warm_ms={d:.2} rt_jit={d} catalog_miss_count={d}\n", .{
            @tagName(ef), n_v2, moe_spec_v2.max_m, gpu_step.elapsedMs(t0, t1), rt1 -| rt0, miss1 -| miss0,
        });
    }

    // 2c. Packed-trunk synthetic Qwen4-35B-A3B layouts (HINT6-E4-P4, HINT5-E3-P4, HINT4-E2-P4 when served)
    for ([_]struct {
        label: []const u8,
        trunk_ef: config.Hint8ExpertFormat,
        expert_ef: config.Hint8ExpertFormat,
        hc_quant: turbonax_hc.HcQuant,
    }{
        .{ .label = "HINT6-E4-P4", .trunk_ef = .hint6v2_s16d16, .expert_ef = .hint4v2_s16d16, .hc_quant = .hint6v2 },
        .{ .label = "HINT5-E3-P4", .trunk_ef = .hint5v2_s16d16, .expert_ef = .hint3v2_s16d16, .hc_quant = .hint5v2 },
        .{ .label = "HINT4-E2-P4", .trunk_ef = .hint4v2_s16d16, .expert_ef = .hint2v2_s4d8, .hc_quant = .hint4v2 },
    }) |ptc| {
        const tfmt = linear_dispatch.hintTrunkFormat(ptc.trunk_ef) orelse continue;
        const efmt = forward_dataflow.hintPromptFormatFor(ptc.expert_ef) orelse continue;
        if (!efmt.facts().served_expert_decode or !efmt.facts().served_expert_prompt) continue;
        const upack = forward_dataflow.moeUnifiedPackFor(efmt);
        if (!forward_dataflow.isServedMoeSharedPair(upack, tfmt)) continue;
        const tbits: i32 = @intCast(tfmt.facts().bits);
        const ebits: i32 = @intCast(efmt.facts().bits);
        const em_b: i32 = @intCast(efmt.facts().m_bytes_per_256);
        const hv2Lin = struct {
            fn make(fmt: config.Hint8ExpertFormat, bits: i32, n: i32, k: i32) model_weights.LinearTensor {
                return .{ .hint_v2 = .{
                    .format = fmt,
                    .w_q = dummyTensor(&.{ n, @divExact(k * bits, 8) }, .uint8),
                    .w_m = dummyTensor(&.{ n, @divExact(k, 16) }, .uint8),
                    .w_s = dummyTensor(&.{ @divExact(k, 256), n }, .float32),
                } };
            }
        }.make;
        const hv2Hc = struct {
            fn make(fmt: config.Hint8ExpertFormat, bits: i32) model_weights.HcTensorBlock {
                return .{
                    .hc_norm = dummyTensor(&.{2048}, .bfloat16),
                    .down = hv2Lin(fmt, bits, 256, 8192),
                    .up = hv2Lin(fmt, bits, 8192, 256),
                };
            }
        }.make;
        var pcache = qs.PipelineCache.init(alloc);
        defer pcache.deinit();
        var layers = [_]model_weights.LayerTensors{
            .{
                .hc_attn = hv2Hc(ptc.trunk_ef, tbits),
                .hc_mlp = hv2Hc(ptc.trunk_ef, tbits),
                .attn = .{ .linear = .{
                    .in_proj_qkv = hv2Lin(ptc.trunk_ef, tbits, 8192, 2048),
                    .in_proj_z = hv2Lin(ptc.trunk_ef, tbits, 4096, 2048),
                    .in_proj_a = bf16Lin(32, 2048),
                    .in_proj_b = bf16Lin(32, 2048),
                    .in_proj_qkvz = hv2Lin(ptc.trunk_ef, tbits, 12288, 2048),
                    .in_proj_ab_t = .{ .raw = dummyTensor(&.{ 2048, 64 }, .bfloat16) },
                    .out_proj = hv2Lin(ptc.trunk_ef, tbits, 2048, 4096),
                    .conv1d_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
                    .a_log = dummyTensor(&.{32}, .float32),
                    .a_log_bf16 = dummyTensor(&.{32}, .bfloat16),
                    .dt_bias = dummyTensor(&.{32}, .bfloat16),
                    .norm_w = dummyTensor(&.{128}, .bfloat16),
                } },
                .moe = .{
                    .router = bf16Lin(256, 2048),
                    .experts = .{ .hint_v2 = .{
                        .format = ptc.expert_ef,
                        .gu_w = dummyTensor(&.{ 256, 1024, @divExact(2048 * ebits, 8) }, .uint8),
                        .gu_m = dummyTensor(&.{ 256, 1024, 8 * em_b }, .uint8),
                        .gu_s = dummyTensor(&.{ 256, 8, 1024 }, .float32),
                        .gu_s_enb = dummyTensor(&.{ 256, 1024, 8 }, .float32),
                        .dn_w = dummyTensor(&.{ 256, 2048, @divExact(512 * ebits, 8) }, .uint8),
                        .dn_m = dummyTensor(&.{ 256, 2048, 2 * em_b }, .uint8),
                        .dn_s = dummyTensor(&.{ 256, 2, 2048 }, .float32),
                        .dn_s_enb = dummyTensor(&.{ 256, 2048, 2 }, .float32),
                    } },
                    .shared_gate = hv2Lin(ptc.trunk_ef, tbits, 512, 2048),
                    .shared_up = hv2Lin(ptc.trunk_ef, tbits, 512, 2048),
                    .shared_gate_up = hv2Lin(ptc.trunk_ef, tbits, 1024, 2048),
                    .shared_down = hv2Lin(ptc.trunk_ef, tbits, 2048, 512),
                    .shared_expert_gate = bf16Lin(1, 2048),
                },
                .ple = .{
                    .key_proj = hv2Lin(ptc.trunk_ef, tbits, 8192, 2048),
                    .value_proj = hv2Lin(ptc.trunk_ef, tbits, 2048, 2048),
                    .joined_kv = hv2Lin(ptc.trunk_ef, tbits, 10240, 2048),
                    .norm_key = dummyTensor(&.{128}, .bfloat16),
                    .norm_query = dummyTensor(&.{128}, .bfloat16),
                    .norm_conv = dummyTensor(&.{128}, .bfloat16),
                    .conv_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
                },
            },
            .{
                .hc_attn = hv2Hc(ptc.trunk_ef, tbits),
                .hc_mlp = hv2Hc(ptc.trunk_ef, tbits),
                .attn = .{ .full = .{
                    .q_proj = hv2Lin(ptc.trunk_ef, tbits, 8192, 2048),
                    .k_proj = hv2Lin(ptc.trunk_ef, tbits, 512, 2048),
                    .v_proj = hv2Lin(ptc.trunk_ef, tbits, 512, 2048),
                    .o_proj = hv2Lin(ptc.trunk_ef, tbits, 2048, 4096),
                    .q_norm = dummyTensor(&.{256}, .bfloat16),
                    .k_norm = dummyTensor(&.{256}, .bfloat16),
                    .idx_qk = hv2Lin(ptc.trunk_ef, tbits, 640, 2048),
                    .idx_q_norm = dummyTensor(&.{128}, .bfloat16),
                    .idx_k_norm = dummyTensor(&.{128}, .bfloat16),
                    .joined_qkvi = hv2Lin(ptc.trunk_ef, tbits, 9856, 2048),
                } },
                .moe = .{
                    .router = bf16Lin(256, 2048),
                    .experts = .{ .hint_v2 = .{
                        .format = ptc.expert_ef,
                        .gu_w = dummyTensor(&.{ 256, 1024, @divExact(2048 * ebits, 8) }, .uint8),
                        .gu_m = dummyTensor(&.{ 256, 1024, 8 * em_b }, .uint8),
                        .gu_s = dummyTensor(&.{ 256, 8, 1024 }, .float32),
                        .gu_s_enb = dummyTensor(&.{ 256, 1024, 8 }, .float32),
                        .dn_w = dummyTensor(&.{ 256, 2048, @divExact(512 * ebits, 8) }, .uint8),
                        .dn_m = dummyTensor(&.{ 256, 2048, 2 * em_b }, .uint8),
                        .dn_s = dummyTensor(&.{ 256, 2, 2048 }, .float32),
                        .dn_s_enb = dummyTensor(&.{ 256, 2048, 2 }, .float32),
                    } },
                    .shared_gate = hv2Lin(ptc.trunk_ef, tbits, 512, 2048),
                    .shared_up = hv2Lin(ptc.trunk_ef, tbits, 512, 2048),
                    .shared_gate_up = hv2Lin(ptc.trunk_ef, tbits, 1024, 2048),
                    .shared_down = hv2Lin(ptc.trunk_ef, tbits, 2048, 512),
                    .shared_expert_gate = bf16Lin(1, 2048),
                },
                .ple = null,
            },
        };
        var w: model_weights.LoadedQwen4Weights = .forTest(.hint8);
        w.final_mixer = hv2Hc(ptc.trunk_ef, tbits);
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = hv2Lin(ptc.trunk_ef, tbits, 248320, 2048);
        w.lm_head_q2 = .{
            .wq_q2 = dummyTensor(&.{ 248320, 128 }, .uint32),
            .ws_q2 = dummyTensor(&.{ 248320, 32 }, .bfloat16),
            .wb_q2 = dummyTensor(&.{ 248320, 32 }, .bfloat16),
            .suppress_mask = dummyTensor(&.{248320}, .uint8),
            .vocab = 248320,
            .k_dim = 2048,
        };

        const rt0 = runtimeCompileCount(ctx.dev);
        const miss0 = catalog.precompiled_catalog.missCount();
        const t0 = gpu_step.monotonicNowNs();
        const n_pt = try warmModelFixedFcPipelines(ctx.dev, &pcache, cfg, &w, null);
        const t1 = gpu_step.monotonicNowNs();
        const rt1 = runtimeCompileCount(ctx.dev);
        const miss1 = catalog.precompiled_catalog.missCount();
        const count_after_pt = pcache.count();

        var moe_spec_pt = moe_spec;
        moe_spec_pt.max_m = forward_dataflow.MoeServingPolicy.maxUnifiedM(upack);
        moe_spec_pt.shared_format = tfmt;
        const pt_moe_warmed = try turbonax_nax_int8.prewarmMoeUnifiedPack(ctx.dev, &pcache, upack, moe_spec_pt);
        // The row counts whose stage 2 rotates the activations itself.
        var pt_mid_fused: u32 = 0;
        for (1..moe_spec_pt.max_m + 1) |m| {
            if (turbonax_nax_int8.useFusedMidS2(upack, tfmt, @intCast(m), moe_spec_pt.inter, moe_spec_pt.ns)) pt_mid_fused += 1;
        }
        try testing.expect(pt_mid_fused >= 1);
        try testing.expectEqual(1 + 3 * forward_dataflow.MoeServingPolicy.maxUnifiedM(upack) + pt_mid_fused, pt_moe_warmed);
        try turbonax_nax_int8.prewarmHintPrompt(ctx.dev, &pcache, efmt);
        try turbonax_nax_int8.prewarmHintTrunkUnpack(ctx.dev, &pcache, tfmt);
        _ = try turbonax_nax_int8.prewarmHintGemvFc(ctx.dev, &pcache, tfmt, 1, 12288, 2048, .bfloat16);
        _ = try turbonax_nax_int8.prewarmHintGemvFc(ctx.dev, &pcache, tfmt, 1, 248320, 2048, .bfloat16);
        _ = try turbonax_nax_int8.prewarmHintGemvFc(ctx.dev, &pcache, tfmt, 4, 248320, 2048, .float32);
        if (forward_dataflow.q2RerankK32Enabled()) {
            const nt_gemv = turbonax_nax_int8.q2_lm_head.numTgsForGemv(248320);
            const nt_nax = turbonax_nax_int8.q2_lm_head.numTgsForNaxSmallM(248320);
            _ = try turbonax_nax_int8.q2_lm_head.prewarmQ2RerankBlkHintV2LseFc(ctx.dev, &pcache, tfmt, .float16, .{ .vocab = 248320, .num_tgs = nt_gemv, .n_tot = 248320, .k_dim = 2048, .topk = 1 });
            _ = try turbonax_nax_int8.q2_lm_head.prewarmQ2RerankBlkHintV2LseFc(ctx.dev, &pcache, tfmt, .float16, .{ .vocab = 248320, .num_tgs = nt_nax, .n_tot = 248320, .k_dim = 2048, .topk = 1 });
        }
        var m_hc: u32 = 1;
        while (m_hc <= turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) : (m_hc += 1) {
            for ([_]bool{ false, true }) |wi| {
                for ([_]bool{ false, true }) |ww| {
                    _ = try turbonax_hc.prewarmHcL1UnifiedFc(ctx.dev, &pcache, ptc.hc_quant, ww, wi, m_hc);
                }
            }
        }
        var m_l2: u32 = 1;
        while (m_l2 <= turbonax_hc.hc_unified.l2MaxKernelRows(ptc.hc_quant)) : (m_l2 += 1) {
            for ([_]bool{ false, true }) |wi| {
                _ = try turbonax_hc.prewarmHcL2UnifiedFc(ctx.dev, &pcache, ptc.hc_quant, wi, m_l2);
            }
        }
        _ = try turbonax_qsa.prewarmPrefillNaxI8PairedFc(ctx.dev, &pcache, .{});
        // One row of the GDN input: the rotation and the gate inputs beside the matrix. The matrix itself is counted
        // with the other GEMV kernels.
        try testing.expectEqual(.rot_first_m1, try forward_dataflow.gdnInRoute(&layers[0].attn.linear, 1));
        try turbonax_gdn.prewarmGdnInRotFirstM1Fc(ctx.dev, &pcache, tfmt, 12288, 2048);
        const gdn_in_kernels: usize = 2;
        try assertQ2WideCached(ctx.dev, &pcache, tfmt, 248320, 2048);
        try testing.expectEqual(count_after_pt, pcache.count());
        const hc_l2_16_pipelines: usize = @as(usize, turbonax_hc.hc_unified.l2MaxKernelRows(ptc.hc_quant) - turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) * 2;
        const v2_base: usize = if (forward_dataflow.q2RerankK32Enabled()) 244 else 242;
        const expected_pt: usize = v2_base + hc_l2_16_pipelines + LM_HEAD_BATCH_PIPELINES + QSA_MANY_REQUESTS_PIPELINES + GDN_ROUNDS_PIPELINES + 1 + pt_mid_fused + gdn_in_kernels +
            q2WidePrewarmCount(248320) +
            @as(usize, 1 + 3 * forward_dataflow.MoeServingPolicy.maxUnifiedM(upack)) +
            hintPromptPackCount(efmt) +
            forward_dataflow.QsaServingPolicy.gateEpiloguePrewarmSpecs(true).len;
        try testing.expectEqual(expected_pt, n_pt);
        if (served_aot.enabled) {
            try testing.expectEqual(rt0, rt1);
            try testing.expectEqual(miss0, miss1);
        }
        std.debug.print("[qwen4-208-warm] {s}: fc_warmed={d} (moe_max_m={d}) fc_warm_ms={d:.2} rt_jit={d} catalog_miss_count={d}\n", .{
            ptc.label, n_pt, moe_spec_pt.max_m, gpu_step.elapsedMs(t0, t1), rt1 -| rt0, miss1 -| miss0,
        });
    }

    // 3. oQ4e synthetic Qwen4-35B-A3B real-pack layout (Q4-G64 experts + Q8-G128 shared + Q8-G64 HC/attn + BF16 router)
    {
        var pcache = qs.PipelineCache.init(alloc);
        defer pcache.deinit();
        var oq_cfg = cfg;
        oq_cfg.gdn_state_f32 = true;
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
                    .router = bf16Lin(256, 2048),
                    .experts = .{ .q4_g64 = .{
                        .gu_w = dummyTensor(&.{ 256, 1024, 256 }, .uint32),
                        .gu_s = dummyTensor(&.{ 256, 1024, 32 }, .bfloat16),
                        .gu_b = dummyTensor(&.{ 256, 1024, 32 }, .bfloat16),
                        .dn_w = dummyTensor(&.{ 256, 2048, 64 }, .uint32),
                        .dn_s = dummyTensor(&.{ 256, 2048, 8 }, .bfloat16),
                        .dn_b = dummyTensor(&.{ 256, 2048, 8 }, .bfloat16),
                    } },
                    .shared_gate = q8g128Lin(512, 2048),
                    .shared_up = q8g128Lin(512, 2048),
                    .shared_down = q8g128Lin(2048, 512),
                    .shared_expert_gate = q8Lin(1, 2048),
                },
                .ple = .{
                    .key_proj = q8Lin(8192, 2048),
                    .value_proj = q8Lin(2048, 2048),
                    .norm_key = dummyTensor(&.{128}, .bfloat16),
                    .norm_query = dummyTensor(&.{128}, .bfloat16),
                    .norm_conv = dummyTensor(&.{128}, .bfloat16),
                    .conv_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
                },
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
                    .router = bf16Lin(256, 2048),
                    .experts = .{ .q4_g64 = .{
                        .gu_w = dummyTensor(&.{ 256, 1024, 256 }, .uint32),
                        .gu_s = dummyTensor(&.{ 256, 1024, 32 }, .bfloat16),
                        .gu_b = dummyTensor(&.{ 256, 1024, 32 }, .bfloat16),
                        .dn_w = dummyTensor(&.{ 256, 2048, 64 }, .uint32),
                        .dn_s = dummyTensor(&.{ 256, 2048, 8 }, .bfloat16),
                        .dn_b = dummyTensor(&.{ 256, 2048, 8 }, .bfloat16),
                    } },
                    .shared_gate = q8g128Lin(512, 2048),
                    .shared_up = q8g128Lin(512, 2048),
                    .shared_down = q8g128Lin(2048, 512),
                    .shared_expert_gate = q8Lin(1, 2048),
                },
                .ple = null,
            },
        };
        var w: model_weights.LoadedQwen4Weights = .forTest(.oq4e);
        w.final_mixer = q8Hc();
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = q8Lin(248320, 2048);
        w.lm_head_q2 = null;

        const rt0 = runtimeCompileCount(ctx.dev);
        const miss0 = catalog.precompiled_catalog.missCount();
        const t0 = gpu_step.monotonicNowNs();
        const n_oq = try warmModelFixedFcPipelines(ctx.dev, &pcache, oq_cfg, &w, null);
        const t1 = gpu_step.monotonicNowNs();
        const rt1 = runtimeCompileCount(ctx.dev);
        const miss1 = catalog.precompiled_catalog.missCount();
        // Verify every active unified oQ4e graph across MoE (9, incl. #250 Router-in-S1 & _m4 GateUp PSOs), GDN (2), QSA (9),
        // and HC (L1+L2 .q8g64 M=1..8) is ALREADY cached with zero additional PSO creations.
        const count_after_oq = pcache.count();
        const expected_oq_moe: u32 = comptime blk: {
            var n: u32 = 0;
            for (turbonax_nax_int8.MOE_UNIFIED_PREWARM_LIST) |entry| {
                if (entry.pack == .oq4e and entry.m_rows <= forward_dataflow.MoeServingPolicy.maxUnifiedM(.oq4e)) n += 1;
            }
            break :blk n;
        };
        try testing.expectEqual(@as(u32, 3 * forward_dataflow.MoeServingPolicy.maxUnifiedM(.oq4e) + 6), expected_oq_moe);
        var moe_spec_oq = moe_spec;
        moe_spec_oq.max_m = forward_dataflow.MoeServingPolicy.maxUnifiedM(.oq4e);
        const oq_moe_warmed = try turbonax_nax_int8.prewarmMoeUnifiedPack(ctx.dev, &pcache, .oq4e, moe_spec_oq);
        try testing.expectEqual(expected_oq_moe, oq_moe_warmed);
        // Explicitly confirm both `_m4` GateUp PSOs (M=4..16) are already cached with zero new entries.
        _ = try pcache.getOrCompileBundle(ctx.dev, turbonax_nax_bf16.moe_decode.bundle_gu_q8g128_g_q8g64_m4);
        _ = try pcache.getOrCompileBundle(ctx.dev, turbonax_nax_bf16.moe_decode.bundle_gu_q8g128_g_bf16_m4);
        _ = try turbonax_gdn.prewarmNormGateUnifiedBf16Fc(ctx.dev, &pcache, .{ .hv = 32, .head_dim = 128, .z_off = 0, .z_stride = 4096, .eps_bits = eps_bits });
        _ = try turbonax_gdn.prewarmNormGateUnifiedBf16Fc(ctx.dev, &pcache, .{ .hv = 32, .head_dim = 128, .z_off = 8192, .z_stride = 12288, .eps_bits = eps_bits });
        try warmOq4eFullAttn(ctx.dev, &pcache);
        var m_hc: u32 = 1;
        while (m_hc <= 8) : (m_hc += 1) {
            for ([_]bool{ false, true }) |wi| {
                for ([_]bool{ false, true }) |ww| {
                    _ = try turbonax_hc.prewarmHcL1UnifiedFc(ctx.dev, &pcache, .q8g64, ww, wi, m_hc);
                }
                _ = try turbonax_hc.prewarmHcL2UnifiedFc(ctx.dev, &pcache, .q8g64, wi, m_hc);
            }
        }
        for (turbonax_nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS) |m_rep| {
            _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &pcache, m_rep, 2048, 4096);
            _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &pcache, m_rep, 8192, 2048);
            _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &pcache, m_rep, 2048, 2048);
        }
        try testing.expectEqual(count_after_oq, pcache.count());
        // Derive expected oQ4e prewarm count from single-owner lists and serving policy helpers:
        // non-q8_single non-HC-L2 base = 37 (2 q4_moe + 2 q8_group4_m1 + 1 qsa_decode_parts
        // + 1 qsa_prefill_nax_i8_paired + 1 qsa_prep_idx_q + 4 qsa_select_packed
        // + 2 gdn_norm_gate_u_bf16 + 8 other qsa_unified incl. turbonax#264 PoolKPrepWithTailDyn + 16 hc_l1_unified),
        // q8_single = 3 unique shapes ((2048,4096) out/o_proj + (8192,2048) ple.key_proj
        // + (2048,2048) ple.value_proj) * Q8G64_KERNEL_ROWS.len (=21, the kernels of 1, 2, 4, 5, 6, 7 and 8 rows),
        // HC L2 .q8g64 = 6 (1 unspecialized kernel, and those of 3 and 6 rows from turbonax#272, x 2 inj),
        // MoE Form 1 = expected_oq_moe (=9, incl. #250 Router-in-S1 & both _m4 GateUp PSOs),
        // QSA gate epi = gateEpiloguePrewarmSpecs(false).len (=2).
        const q8_single_count: usize = 3 * turbonax_nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS.len;
        const hc_l2_q8_count: usize = 6;
        const expected_oq: usize = 37 + q8_single_count + hc_l2_q8_count + QSA_MANY_REQUESTS_PIPELINES +
            @as(usize, expected_oq_moe) +
            forward_dataflow.QsaServingPolicy.gateEpiloguePrewarmSpecs(false).len;
        try testing.expectEqual(expected_oq, n_oq);
        if (served_aot.enabled) {
            try testing.expectEqual(rt0, rt1);
            try testing.expectEqual(miss0, miss1);
        }
        std.debug.print("[qwen4-208-warm] oQ4e: fc_warmed={d} (moe_max_m={d}) fc_warm_ms={d:.2} rt_jit={d} catalog_miss_count={d}\n", .{
            n_oq, moe_spec_oq.max_m, gpu_step.elapsedMs(t0, t1), rt1 -| rt0, miss1 -| miss0,
        });
    }
    _ = q4Lin;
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
        const cfg = qwen4.served_model.withServedSizes(.{});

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
        var w: model_weights.LoadedQwen4Weights = .forTest(.hint8);
        w.final_mixer = h8Hc;
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = .{ .bf16 = dummyTensor(&.{ 4, 4 }, .bfloat16) };
        w.lm_head_q2 = null;

        var fc_cache = qs.PipelineCache.init(alloc);
        defer fc_cache.deinit();

        // 1a. Before prewarm: lower-level encode*Fc dispatchers refuse unprewarmed cache with PipelineNotPrepared.
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try testing.expectError(error.PipelineNotPrepared, turbonax_quant.encodeHint8RotFc(ctx.dev, &fc_cache, &enc, .{
                .x = x_512,
                .x_rot = rot_512,
            }));
            try testing.expectError(error.PipelineNotPrepared, turbonax_nax_int8.encodeGemvFc(ctx.dev, &fc_cache, &enc, .{
                .x_in = rot_512,
                .w_q = wq_sdn,
                .w_s = ws_sdn,
                .y_out = y_sdn_fc,
            }));
            try testing.expectError(error.PipelineNotPrepared, turbonax_quant.encodeQuantB256Fc(ctx.dev, &fc_cache, &enc, .{
                .x = x_2x512,
                .q = q512_fc,
                .s = s512_fc,
                .variant = .auto,
                .floor_s = 1e-20,
            }));
            enc.end();
        }

        // 1b. Load-time prewarm populates all needed FC pipelines.
        const n_warmed = try warmModelFixedFcPipelines(ctx.dev, &fc_cache, cfg, &w, null);
        try testing.expect(n_warmed > 0);
        const count_after_warm = fc_cache.count();

        // 1c. Runtime baseline (separate cache, runtimeOnly).
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var ac: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x_512, sdn_lin, y_sdn_rt, &ac, .{
                .rot_bf16 = rot_512,
            });
            _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
                .x = x_2x512,
                .q = q512_rt,
                .s = s512_rt,
                .variant = .auto,
                .floor_s = 1e-20,
            });
            _ = try turbonax_gdn.encodeNormGateUnifiedRot(ctx.dev, &ctx.pipelines, &enc, .{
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
            try linear_dispatch.encodeLinear(ctx.dev, fc_dispatch.FcCache.prewarmed(&fc_cache), &enc, x_512, sdn_lin, y_sdn_fc, &ac, .{
                .rot_bf16 = rot_512,
            });
            _ = try turbonax_quant.encodeQuantB256Fc(ctx.dev, &fc_cache, &enc, .{
                .x = x_2x512,
                .q = q512_fc,
                .s = s512_fc,
                .variant = .auto,
                .floor_s = 1e-20,
            });
            _ = try turbonax_gdn.encodeNormGateUnifiedRotFc(ctx.dev, &fc_cache, &enc, .{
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
        const cfg = qwen4.served_model.withServedSizes(.{});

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
        var w: model_weights.LoadedQwen4Weights = .forTest(.oq4e);
        w.final_mixer = oqHc;
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = bf_lin;
        w.lm_head_q2 = null;

        var fc_cache = qs.PipelineCache.init(alloc);
        defer fc_cache.deinit();

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try testing.expectError(error.PipelineNotPrepared, turbonax_nax_bf16.q4_row_inv.encodeFc(ctx.dev, &fc_cache, &enc, .{
                .x_in = x_q4,
                .w_q = wq_q4,
                .scales = sc_q4,
                .biases = bi_q4,
                .y_out = y_q4_fc,
            }));
            enc.end();
        }

        const n_warmed = try warmModelFixedFcPipelines(ctx.dev, &fc_cache, cfg, &w, null);
        // 1 q4_row_inv + 2 unified gdn_norm_gate_u_bf16 (z_off=0 & 8192)
        try testing.expectEqual(@as(usize, 3), n_warmed);
        const count_after_warm = fc_cache.count();

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var ac: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x_q4, q4_lin, y_q4_rt, &ac, .{});
            _ = try turbonax_gdn.encodeNormGateUnifiedBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .y_in = gdn_y,
                .z_buf = gdn_z,
                .norm_w = gdn_nw,
                .y_out = gdn_out_rt,
                .z_off = 0,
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
            try linear_dispatch.encodeLinear(ctx.dev, fc_dispatch.FcCache.prewarmed(&fc_cache), &enc, x_q4, q4_lin, y_q4_fc, &ac, .{});
            _ = try turbonax_gdn.encodeNormGateUnifiedBf16Fc(ctx.dev, &fc_cache, &enc, .{
                .y_in = gdn_y,
                .z_buf = gdn_z,
                .norm_w = gdn_nw,
                .y_out = gdn_out_fc,
                .z_off = 0,
                .eps = cfg.rms_norm_eps,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try testing.expectEqual(count_after_warm, fc_cache.count());
        try testing.expectEqualSlices(u16, y_q4_rt.hostSlice(u16).?, y_q4_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, gdn_out_rt.hostSlice(u16).?, gdn_out_fc.hostSlice(u16).?);
    }

    // ── Part 3: Remaining HINT8 served FC dispatchers (GDN StepSplit4 tl=1 + Unified HC L2 no_inj/inj + QsaDecodeParts + Q2RerankBlkLse) ──
    {
        try arena.reset();
        // GDN StepSplit4 tl=1 (joined qkvz=12288, z_off=8192, ab_stride=32)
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

        // Unified HC L2 bm=1 (no_inj + inj)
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
        const cfg = qwen4.served_model.withServedSizes(.{});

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
        var w: model_weights.LoadedQwen4Weights = .forTest(.hint8);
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

        var fc_cache = qs.PipelineCache.init(alloc);
        defer fc_cache.deinit();

        const d1_y_rt = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);
        const d1_y_fc = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);
        const d1_spec_fc: turbonax_gdn.StepSplit4Decode2DispSpec = .{
            .step = .{
                .qkv = d1_qkvz, .a_in = d1_a, .b_in = d1_b, .conv_state = d1_cs, .state_in = d1_st,
                .conv_w = d1_cw, .a_log = d1_al, .dt_bias = d1_dt, .q_scale = d1_qs, .k_scale = d1_ks,
                .y_out = d1_y_fc, .conv_out = d1_co_fc, .state_out = d1_so_fc,
                .a_off = 0, .b_off = 0,
            },
            .z_buf = d1_qkvz,
            .norm_w = d1_nw,
            .out = d1_xr_fc,
            .epilogue = .fwht256_rot,
            .z_off = 8192,
            .eps = cfg.rms_norm_eps,
        };
        const hc0_spec_fc: turbonax_hc.HcL2UnifiedSpec = .{
            .quant = .hint8, .down_part = hc_dp, .up_w = hc_uq, .up_s = hc_us, .n4 = hc_n4, .mixed = hc_mx0_fc,
        };
        const hc1_spec_fc: turbonax_hc.HcL2UnifiedSpec = .{
            .quant = .hint8, .down_part = hc_dp, .up_w = hc_uq, .up_s = hc_us, .n4 = hc_n4, .inj_part = hc_ip, .mixed = hc_mx1_fc, .inj = hc_ij1_fc,
        };
        const qsa_spec_fc: turbonax_qsa.decode.DecodePartsSpec = .{
            .q = qsa_q, .k = qsa_k, .v = qsa_v, .blocks = qsa_bl, .pacc = qsa_pa_fc, .pml = qsa_ml_fc,
            .scale = 1.0 / 16.0, .plan = qsa_plan,
        };
        const q2_spec: turbonax_nax_int8.q2_lm_head.Q2RerankBlkSpec = .{
            .m_rows = 1, .k_dim = q2_k, .n_tot = q2_vocab, .vocab = q2_vocab, .num_tgs = q2_tgs, .topk = 1, .need_lse = true,
        };

        // 3a. Before prewarm: fail-closed FC dispatchers refuse with PipelineNotPrepared.
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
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

        // 3b. Runtime baseline vs fail-closed / prewarmed unified FC path.
        {
            var d1_spec_rt = d1_spec_fc;
            d1_spec_rt.step.y_out = d1_y_rt;
            d1_spec_rt.out = d1_xr_rt;
            d1_spec_rt.step.conv_out = d1_co_rt;
            d1_spec_rt.step.state_out = d1_so_rt;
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
            _ = try fc_dispatch.encodeGdnStepSplit4Decode2Disp(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, d1_spec_rt);
            _ = try fc_dispatch.encodeHcL2Unified(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, hc0_spec_rt);
            _ = try fc_dispatch.encodeHcL2Unified(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, hc1_spec_rt);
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
            // One row takes one launch here; the baseline above takes two.
            _ = try fc_dispatch.encodeGdnDecodeStep(ctx.dev, fc_dispatch.FcCache.prewarmed(&fc_cache), &enc, d1_spec_fc);
            _ = try fc_dispatch.encodeHcL2Unified(ctx.dev, fc_dispatch.FcCache.prewarmed(&fc_cache), &enc, hc0_spec_fc);
            _ = try fc_dispatch.encodeHcL2Unified(ctx.dev, fc_dispatch.FcCache.prewarmed(&fc_cache), &enc, hc1_spec_fc);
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
        const cfg = qwen4.served_model.withServedSizes(.{});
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
        var w: model_weights.LoadedQwen4Weights = .forTest(.oq4e);
        w.final_mixer = oqHc;
        w.layers = &layers;
        w.mtp = null;
        w.lm_head = bf_lin;
        w.lm_head_q2 = null;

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
        const count_after_warm = fc_cache.count();
        try testing.expectEqual(count_after_warm, n_warmed);
        try expectQ8FullAttnWarmed(ctx.dev, &fc_cache, k_q8, n0, .{ n0, n1, n2, n3 });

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

test "fc_dispatch: late specialization on prewarm miss succeeds from metallib with rt_jit == 0, caches, and matches runtime 0-ULP" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const alloc = testing.allocator;

    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try registerServedMetallib(ctx.dev);

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var seed: u64 = 0x82_1a7e_fc01;
    const fill = struct {
        fn u(s: *u64) u32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @truncate(s.* >> 32);
        }
        fn bf(s: *u64) u16 {
            const v: f32 = (@as(f32, @floatFromInt(u(s) & 0xFFFF)) / 32768.0 - 1.0) * 0.3;
            return qs.f32ToBf16(v);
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

    const x_512 = try arena.allocTensor(&.{ 1, 512 }, .bfloat16);
    const rot_512 = try arena.allocTensor(&.{ 1, 512 }, .bfloat16);
    const wq_sdn = try arena.allocTensor(&.{ 2048, 512 }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ 2, 2048 }, .float32);
    const y_sdn_rt = try arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
    const y_sdn_fc = try arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
    const x_q4 = try arena.allocTensor(&.{ 1, 512 }, .bfloat16);
    const wq_q4 = try arena.allocTensor(&.{ 256, 64 }, .uint32);
    const sc_q4 = try arena.allocTensor(&.{ 256, 8 }, .bfloat16);
    const bi_q4 = try arena.allocTensor(&.{ 256, 8 }, .bfloat16);
    const y_q4_rt = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
    const y_q4_fc = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
    const x_2x512 = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
    const q512_rt = try arena.allocTensor(&.{ 2, 512 }, .int8);
    const s512_rt = try arena.allocTensor(&.{ 2, 2 }, .float32);
    const q512_fc = try arena.allocTensor(&.{ 2, 512 }, .int8);
    const s512_fc = try arena.allocTensor(&.{ 2, 2 }, .float32);
    const gdn_y = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);
    const gdn_z = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);
    const gdn_nw = try arena.allocTensor(&.{128}, .bfloat16);
    const gdn_out_rt = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);
    const gdn_out_fc = try arena.allocTensor(&.{ 1, 32, 128 }, .bfloat16);
    const x_bad_k = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);

    fill.bfSlice(&seed, x_512);
    fill.i8Slice(&seed, wq_sdn);
    fill.f32Slice(&seed, ws_sdn);
    fill.bfSlice(&seed, x_q4);
    fill.u32Slice(&seed, wq_q4);
    fill.bfSlice(&seed, sc_q4);
    fill.bfSlice(&seed, bi_q4);
    fill.bfSlice(&seed, x_2x512);
    fill.bfSlice(&seed, gdn_y);
    fill.bfSlice(&seed, gdn_z);
    fill.bfSlice(&seed, gdn_nw);

    const sdn_lin: model_weights.LinearTensor = .{ .hint8 = .{ .w_q = wq_sdn, .w_s = ws_sdn } };
    const q4_lin: model_weights.LinearTensor = .{ .q4_g64 = .{ .w_q = wq_q4, .scales = sc_q4, .biases = bi_q4 } };

    // 1. Runtime reference (`FcCache.runtimeOnly`).
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        var ac_h8: linear_dispatch.ActCache = .{};
        var ac_q4: linear_dispatch.ActCache = .{};
        const rt_fc = fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines);
        try linear_dispatch.encodeLinear(ctx.dev, rt_fc, &enc, x_512, sdn_lin, y_sdn_rt, &ac_h8, .{
            .rot_bf16 = rot_512,
        });
        try linear_dispatch.encodeLinear(ctx.dev, rt_fc, &enc, x_q4, q4_lin, y_q4_rt, &ac_q4, .{});
        _ = try fc_dispatch.encodeQuantB256(ctx.dev, rt_fc, &enc, .{
            .x = x_2x512,
            .q = q512_rt,
            .s = s512_rt,
            .variant = .auto,
            .floor_s = 1e-20,
        });
        _ = try fc_dispatch.encodeGdnNormGateUnifiedBf16(ctx.dev, rt_fc, &enc, .{
            .y_in = gdn_y,
            .z_buf = gdn_z,
            .norm_w = gdn_nw,
            .y_out = gdn_out_rt,
            .z_off = 0,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 2. Empty unprewarmed cache: `fc_dispatch` specializes once per missed key from prebuilt `.metallib`
    //    (rt_jit == 0), caches every PSO, and matches runtime 0-ULP without returning PipelineNotPrepared.
    var fc_cache = qs.PipelineCache.init(alloc);
    defer fc_cache.deinit();
    const pre_fc = fc_dispatch.FcCache.prewarmed(&fc_cache);

    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(ctx.dev);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        var ac_h8: linear_dispatch.ActCache = .{};
        var ac_q4: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(ctx.dev, pre_fc, &enc, x_512, sdn_lin, y_sdn_fc, &ac_h8, .{
            .rot_bf16 = rot_512,
        });
        try linear_dispatch.encodeLinear(ctx.dev, pre_fc, &enc, x_q4, q4_lin, y_q4_fc, &ac_q4, .{});
        _ = try fc_dispatch.encodeQuantB256(ctx.dev, pre_fc, &enc, .{
            .x = x_2x512,
            .q = q512_fc,
            .s = s512_fc,
            .variant = .auto,
            .floor_s = 1e-20,
        });
        _ = try fc_dispatch.encodeGdnNormGateUnifiedBf16(ctx.dev, pre_fc, &enc, .{
            .y_in = gdn_y,
            .z_buf = gdn_z,
            .norm_w = gdn_nw,
            .y_out = gdn_out_fc,
            .z_off = 0,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(ctx.dev);
    const cache_count_1 = fc_cache.count();
    // 5 distinct FC PSOs: Hint8RotGeneric(K=512), Gemv(1,2048,512), Q4RowInv(256,512), QuantB256Generic(K=512), GdnBf16NormGate(32,128).
    try testing.expectEqual(@as(u64, 5), late1 - late0);
    try testing.expectEqual(@as(usize, 5), cache_count_1);
    if (served_aot.enabled) try testing.expectEqual(rt0, rt1);
    try testing.expectEqualSlices(u16, y_sdn_rt.hostSlice(u16).?, y_sdn_fc.hostSlice(u16).?);
    try testing.expectEqualSlices(u16, y_q4_rt.hostSlice(u16).?, y_q4_fc.hostSlice(u16).?);
    try testing.expectEqualSlices(i8, q512_rt.hostSlice(i8).?, q512_fc.hostSlice(i8).?);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(s512_rt.hostSlice(f32).?), std.mem.sliceAsBytes(s512_fc.hostSlice(f32).?));
    try testing.expectEqualSlices(u16, gdn_out_rt.hostSlice(u16).?, gdn_out_fc.hostSlice(u16).?);

    // 3. Second invocation on the same cache hits 0 late specializations and 0 new cache entries.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        var ac_h8: linear_dispatch.ActCache = .{};
        var ac_q4: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(ctx.dev, pre_fc, &enc, x_512, sdn_lin, y_sdn_fc, &ac_h8, .{
            .rot_bf16 = rot_512,
        });
        try linear_dispatch.encodeLinear(ctx.dev, pre_fc, &enc, x_q4, q4_lin, y_q4_fc, &ac_q4, .{});
        _ = try fc_dispatch.encodeQuantB256(ctx.dev, pre_fc, &enc, .{
            .x = x_2x512,
            .q = q512_fc,
            .s = s512_fc,
            .variant = .auto,
            .floor_s = 1e-20,
        });
        _ = try fc_dispatch.encodeGdnNormGateUnifiedBf16(ctx.dev, pre_fc, &enc, .{
            .y_in = gdn_y,
            .z_buf = gdn_z,
            .norm_w = gdn_nw,
            .y_out = gdn_out_fc,
            .z_off = 0,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try testing.expectEqual(late1, fc_dispatch.lateFcSpecializations());
    try testing.expectEqual(cache_count_1, fc_cache.count());

    // 4. Real contract errors (wrong tensor shape) still fail closed and do NOT increment lateFcSpecializations.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try testing.expectError(error.InvalidShape, fc_dispatch.encodeGemv(ctx.dev, pre_fc, &enc, .{
            .x_in = x_bad_k,
            .w_q = wq_sdn,
            .w_s = ws_sdn,
            .y_out = y_sdn_fc,
        }));
        enc.end();
    }
    try testing.expectEqual(late1, fc_dispatch.lateFcSpecializations());

    // 5. Direct late-path proof for QsaDecodeParts, Q2RerankBlkLse, and Q4G64 MoE S1+S2 with 2D `[1, topk]` inds
    //    (proves `inds.elemCount()` key match and exercises the remaining families not hit at ctx=256/vocab=512).
    {
        try arena.reset();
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

        // Q4G64 MoE S1+S2 with 2D `[1, topk]` inds (`e=4, i=128, h=256, topk=2`)
        const moe_e: i32 = 4;
        const moe_i: i32 = 128;
        const moe_h: i32 = 256;
        const moe_tk: i32 = 2;
        const m_gu_w = try arena.allocTensor(&.{ moe_e, 2 * moe_i, @divExact(moe_h, 8) }, .uint32);
        const m_gu_s = try arena.allocTensor(&.{ moe_e, 2 * moe_i, @divExact(moe_h, 64) }, .bfloat16);
        const m_gu_b = try arena.allocTensor(&.{ moe_e, 2 * moe_i, @divExact(moe_h, 64) }, .bfloat16);
        const m_dn_w = try arena.allocTensor(&.{ moe_e, moe_h, @divExact(moe_i, 8) }, .uint32);
        const m_dn_s = try arena.allocTensor(&.{ moe_e, moe_h, @divExact(moe_i, 64) }, .bfloat16);
        const m_dn_b = try arena.allocTensor(&.{ moe_e, moe_h, @divExact(moe_i, 64) }, .bfloat16);
        const m_x = try arena.allocTensor(&.{ 1, moe_h }, .bfloat16);
        const m_inds = try arena.allocTensor(&.{ 1, moe_tk }, .uint32);
        const m_scores = try arena.allocTensor(&.{ 1, moe_tk }, .bfloat16);
        const m_shared = try arena.allocTensor(&.{ 1, moe_h }, .bfloat16);
        const m_sg_logit = try arena.allocTensor(&.{1}, .bfloat16);
        const m_act_rt = try arena.allocTensor(&.{ moe_tk, moe_i }, .bfloat16);
        const m_act_fc = try arena.allocTensor(&.{ moe_tk, moe_i }, .bfloat16);
        const m_y_rt = try arena.allocTensor(&.{ 1, moe_h }, .bfloat16);
        const m_y_fc = try arena.allocTensor(&.{ 1, moe_h }, .bfloat16);
        fill.u32Slice(&seed, m_gu_w);
        fill.bfSlice(&seed, m_gu_s);
        fill.bfSlice(&seed, m_gu_b);
        fill.u32Slice(&seed, m_dn_w);
        fill.bfSlice(&seed, m_dn_s);
        fill.bfSlice(&seed, m_dn_b);
        fill.bfSlice(&seed, m_x);
        m_inds.hostSlice(u32).?[0] = 1;
        m_inds.hostSlice(u32).?[1] = 3;
        fill.bfSlice(&seed, m_scores);
        fill.bfSlice(&seed, m_shared);
        fill.bfSlice(&seed, m_sg_logit);

        const qsa_spec_rt: turbonax_qsa.decode.DecodePartsSpec = .{
            .q = qsa_q, .k = qsa_k, .v = qsa_v, .blocks = qsa_bl, .pacc = qsa_pa_rt, .pml = qsa_ml_rt,
            .scale = 1.0 / 16.0, .plan = qsa_plan,
        };
        const q2_spec: turbonax_nax_int8.q2_lm_head.Q2RerankBlkSpec = .{
            .m_rows = 1, .k_dim = q2_k, .n_tot = q2_vocab, .vocab = q2_vocab, .num_tgs = q2_tgs, .topk = 1, .need_lse = true,
        };
        const s1_rt: qwen4_model.dispatch.Q4G64MoeDecodeS1SwigluSpec = .{
            .w_q = m_gu_w, .x_in = m_x, .scales = m_gu_s, .biases = m_gu_b, .inds = m_inds, .act_out = m_act_rt,
        };
        const s2_rt: qwen4_model.dispatch.Q4G64MoeDecodeS2SumSharedSpec = .{
            .w_q = m_dn_w, .act_in = m_act_rt, .scales = m_dn_s, .biases = m_dn_b, .inds = m_inds, .scores = m_scores, .sh_down = m_shared, .sg_logit = m_sg_logit, .y_out = m_y_rt,
        };

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            const rt_fc = fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines);
            _ = try fc_dispatch.encodeQsaDecodeParts(ctx.dev, rt_fc, &enc, qsa_spec_rt);
            try fc_dispatch.encodeQ2RerankBlkLse(ctx.dev, rt_fc, &enc, q2_spec, q2_x, q2_wq, q2_ws, q2_ov, q2_oi, q2_om, q2_os, q2_id_rt, q2_lp_rt);
            _ = try fc_dispatch.encodeQ4G64MoeDecodeS1Swiglu(ctx.dev, rt_fc, &enc, s1_rt);
            enc.memoryBarrierBuffers();
            _ = try fc_dispatch.encodeQ4G64MoeDecodeS2SumShared(ctx.dev, rt_fc, &enc, s2_rt);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const late_b = fc_dispatch.lateFcSpecializations();
        const rt_b = runtimeCompileCount(ctx.dev);
        {
            var qsa_spec_fc = qsa_spec_rt;
            qsa_spec_fc.pacc = qsa_pa_fc;
            qsa_spec_fc.pml = qsa_ml_fc;
            var s1_fc = s1_rt;
            s1_fc.act_out = m_act_fc;
            var s2_fc = s2_rt;
            s2_fc.act_in = m_act_fc;
            s2_fc.y_out = m_y_fc;

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try fc_dispatch.encodeQsaDecodeParts(ctx.dev, pre_fc, &enc, qsa_spec_fc);
            try fc_dispatch.encodeQ2RerankBlkLse(ctx.dev, pre_fc, &enc, q2_spec, q2_x, q2_wq, q2_ws, q2_ov, q2_oi, q2_om, q2_os, q2_id_fc, q2_lp_fc);
            _ = try fc_dispatch.encodeQ4G64MoeDecodeS1Swiglu(ctx.dev, pre_fc, &enc, s1_fc);
            enc.memoryBarrierBuffers();
            _ = try fc_dispatch.encodeQ4G64MoeDecodeS2SumShared(ctx.dev, pre_fc, &enc, s2_fc);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try testing.expectEqual(@as(u64, 4), fc_dispatch.lateFcSpecializations() - late_b);
        if (served_aot.enabled) try testing.expectEqual(rt_b, runtimeCompileCount(ctx.dev));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(qsa_pa_rt.hostSlice(f32).?), std.mem.sliceAsBytes(qsa_pa_fc.hostSlice(f32).?));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(qsa_ml_rt.hostSlice(f32).?), std.mem.sliceAsBytes(qsa_ml_fc.hostSlice(f32).?));
        try testing.expectEqualSlices(i32, q2_id_rt.hostSlice(i32).?, q2_id_fc.hostSlice(i32).?);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(q2_lp_rt.hostSlice(f32).?), std.mem.sliceAsBytes(q2_lp_fc.hostSlice(f32).?));
        try testing.expectEqualSlices(u16, m_y_rt.hostSlice(u16).?, m_y_fc.hostSlice(u16).?);
    }

    // ── qwen4#73 winners: HcSiluQuantRfPartCore (no_inj & inj), QsaPrepIdxQCore, QsaSelectPackedCore (all 4 policies + auto) ──
    {
        try arena.reset();
        var hc_cache = qs.PipelineCache.init(alloc);
        defer hc_cache.deinit();

        const SK: i32 = @intCast(turbonax_hc.graphs.SUPPORTED_PREFILL_SPLIT_K);
        const M_HC: i32 = 64;
        const down_part = try arena.allocTensor(&.{ SK, M_HC, 256 }, .float16);
        const inj_part = try arena.allocTensor(&.{ SK, M_HC, 4 }, .float32);
        const aq0_rt = try arena.allocTensor(&.{ M_HC, 256 }, .int8);
        const as0_rt = try arena.allocTensor(&.{M_HC}, .float32);
        const aq0_fc = try arena.allocTensor(&.{ M_HC, 256 }, .int8);
        const as0_fc = try arena.allocTensor(&.{M_HC}, .float32);
        const aq1_rt = try arena.allocTensor(&.{ M_HC, 256 }, .int8);
        const as1_rt = try arena.allocTensor(&.{M_HC}, .float32);
        const ij1_rt = try arena.allocTensor(&.{ M_HC, 4 }, .bfloat16);
        const aq1_fc = try arena.allocTensor(&.{ M_HC, 256 }, .int8);
        const as1_fc = try arena.allocTensor(&.{M_HC}, .float32);
        const ij1_fc = try arena.allocTensor(&.{ M_HC, 4 }, .bfloat16);
        for (down_part.hostSlice(u16).?) |*v| v.* = @bitCast(@as(f16, @floatCast((@as(f32, @floatFromInt(fill.u(&seed) & 0xFFFF)) / 32768.0 - 1.0) * 0.6)));
        fill.f32Slice(&seed, inj_part);

        const qk_in = try arena.allocTensor(&.{ 1, 4, 640 }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{128}, .bfloat16);
        const pos = try arena.allocTensor(&.{1}, .int32);
        const iq_rt = try arena.allocTensor(&.{ 1, 4, 4, 128 }, .bfloat16);
        const iq_fc = try arena.allocTensor(&.{ 1, 4, 4, 128 }, .bfloat16);
        fill.bfSlice(&seed, qk_in);
        fill.bfSlice(&seed, q_norm);
        pos.hostSlice(i32).?[0] = 0;

        const sc_f16 = try arena.allocTensor(&.{ 1, 4, 1024 }, .float16);
        const sc_f32 = try arena.allocTensor(&.{ 1, 4, 1024 }, .float32);
        const ids_rt = try arena.allocTensor(&.{ 1, 4, 512 }, .int32);
        const ids_fc = try arena.allocTensor(&.{ 1, 4, 512 }, .int32);
        const ids_auto_fc = try arena.allocTensor(&.{ 1, 4, 512 }, .int32);
        for (sc_f16.hostSlice(u16).?) |*v| v.* = @bitCast(@as(f16, @floatCast((@as(f32, @floatFromInt(fill.u(&seed) & 0xFFFF)) / 32768.0 - 1.0) * 8.0)));
        fill.f32Slice(&seed, sc_f32);

        // Rank 11: QsaPrefillNaxI8PairedCore tensors (`q_len=8`, `offset=2048`, `k_len=2056`, `kb=512`).
        const pf_q_len: i32 = 8;
        const pf_k_len: u32 = 2056;
        const pf_l_pad: i32 = 2056;
        const pf_qq = try arena.allocTensor(&.{ 1, 16, pf_q_len, 256 }, .int8);
        const pf_qs = try arena.allocTensor(&.{ 16 * pf_q_len }, .float32);
        const pf_kq = try arena.allocTensor(&.{ 1, 2, pf_l_pad, 256 }, .int8);
        const pf_ks = try arena.allocTensor(&.{ 2 * pf_l_pad }, .float32);
        const pf_vq = try arena.allocTensor(&.{ 1, 2, pf_l_pad, 256 }, .int8);
        const pf_vm = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const pf_bl = try arena.allocTensor(&.{ 1, pf_q_len, 512 }, .int32);
        const pf_out_rt = try arena.allocTensor(&.{ 1, 16, pf_q_len, 256 }, .bfloat16);
        const pf_out_fc = try arena.allocTensor(&.{ 1, 16, pf_q_len, 256 }, .bfloat16);
        for (pf_qq.hostSlice(i8).?) |*v| v.* = @as(i8, @intCast(@as(i32, @intCast(fill.u(&seed) & 63)) - 32));
        for (pf_kq.hostSlice(i8).?) |*v| v.* = @as(i8, @intCast(@as(i32, @intCast(fill.u(&seed) & 63)) - 32));
        for (pf_vq.hostSlice(i8).?) |*v| v.* = @as(i8, @intCast(@as(i32, @intCast(fill.u(&seed) & 63)) - 32));
        for (pf_qs.hostSlice(f32).?) |*v| v.* = 0.02 + @as(f32, @floatFromInt(fill.u(&seed) & 15)) * 0.002;
        for (pf_ks.hostSlice(f32).?) |*v| v.* = 0.02 + @as(f32, @floatFromInt(fill.u(&seed) & 15)) * 0.002;
        fill.f32Slice(&seed, pf_vm);
        {
            const bl = pf_bl.hostSlice(i32).?;
            var r: usize = 0;
            while (r < @as(usize, @intCast(pf_q_len))) : (r += 1) {
                var bi: usize = 0;
                while (bi < 512) : (bi += 1) bl[r * 512 + bi] = @intCast(bi);
            }
        }
        const pf_spec_rt: turbonax_qsa.prefill.PrefillNaxI8PairedSpec = .{
            .q_q = pf_qq,
            .q_s = pf_qs,
            .k_q = pf_kq,
            .k_s = pf_ks,
            .v_q = pf_vq,
            .vm = pf_vm,
            .blocks = pf_bl,
            .out = pf_out_rt,
            .offset = 2048,
            .k_len = pf_k_len,
            .scale = 1.0 / 16.0,
        };

        const sq0_rt: turbonax_hc.silu_quant_rf_part.HcSiluQuantRfPartSpec = .{
            .down_part = down_part,
            .inj_part = null,
            .act_q = aq0_rt,
            .act_s = as0_rt,
            .inj = null,
        };
        const sq1_rt: turbonax_hc.silu_quant_rf_part.HcSiluQuantRfPartSpec = .{
            .down_part = down_part,
            .inj_part = inj_part,
            .act_q = aq1_rt,
            .act_s = as1_rt,
            .inj = ij1_rt,
        };
        const iq_spec_rt: turbonax_qsa.prep.PrepIdxQSpec = .{
            .qk = qk_in,
            .q_norm = q_norm,
            .pos = pos,
            .out = iq_rt,
            .rope_dims = 64,
            .use_offset = true,
            .offset = 1024,
        };

        // 1. Fail-closed refusal before prewarm at the lower turbonax FC layer.
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try testing.expectError(error.PipelineNotPrepared, turbonax_hc.encodeHcSiluQuantRfPartFc(ctx.dev, &hc_cache, &enc, sq0_rt));
            try testing.expectError(error.PipelineNotPrepared, turbonax_hc.encodeHcSiluQuantRfPartFc(ctx.dev, &hc_cache, &enc, sq1_rt));
            try testing.expectError(error.PipelineNotPrepared, turbonax_qsa.encodePrepIdxQFc(ctx.dev, &hc_cache, &enc, iq_spec_rt));
            try testing.expectError(error.PipelineNotPrepared, turbonax_qsa.encodePrefillNaxI8PairedFc(ctx.dev, &hc_cache, &enc, pf_spec_rt));
            try testing.expectError(error.PipelineNotPrepared, turbonax_qsa.encodeSelectPackedFc(ctx.dev, &hc_cache, &enc, .{
                .scores = sc_f16,
                .ids = ids_fc,
                .q_offset = 2048,
                .ratio = 4,
                .policy = .f16_t512_k512_d8,
            }));
            enc.end();
        }

        // 2. Unprewarmed `fc_dispatch` triggers late specialization (8 distinct PSOs: 2 HC + 1 PrepIdxQ + 1 PrefillNaxI8Paired + 4 SelectPacked)
        //    with `rt_jit == 0` and 0-ULP bit-exact parity vs runtime.
        const late_w0 = fc_dispatch.lateFcSpecializations();
        const rt_w0 = runtimeCompileCount(ctx.dev);
        {
            var sq0_fc = sq0_rt;
            sq0_fc.act_q = aq0_fc;
            sq0_fc.act_s = as0_fc;
            var sq1_fc = sq1_rt;
            sq1_fc.act_q = aq1_fc;
            sq1_fc.act_s = as1_fc;
            sq1_fc.inj = ij1_fc;
            var iq_spec_fc = iq_spec_rt;
            iq_spec_fc.out = iq_fc;
            var pf_spec_fc = pf_spec_rt;
            pf_spec_fc.out = pf_out_fc;

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            const rt_fc = fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines);
            const hc_fc = fc_dispatch.FcCache.prewarmed(&hc_cache);
            _ = try fc_dispatch.encodeHcSiluQuantRfPart(ctx.dev, rt_fc, &enc, sq0_rt);
            _ = try fc_dispatch.encodeHcSiluQuantRfPart(ctx.dev, rt_fc, &enc, sq1_rt);
            _ = try fc_dispatch.encodeQsaPrepIdxQ(ctx.dev, rt_fc, &enc, iq_spec_rt);
            _ = try fc_dispatch.encodeQsaPrefillNaxI8Paired(ctx.dev, rt_fc, &enc, pf_spec_rt);
            _ = try fc_dispatch.encodeHcSiluQuantRfPart(ctx.dev, hc_fc, &enc, sq0_fc);
            _ = try fc_dispatch.encodeHcSiluQuantRfPart(ctx.dev, hc_fc, &enc, sq1_fc);
            _ = try fc_dispatch.encodeQsaPrepIdxQ(ctx.dev, hc_fc, &enc, iq_spec_fc);
            _ = try fc_dispatch.encodeQsaPrefillNaxI8Paired(ctx.dev, hc_fc, &enc, pf_spec_fc);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try testing.expectEqual(@as(u64, 4), fc_dispatch.lateFcSpecializations() - late_w0);
        try testing.expectEqualSlices(i8, aq0_rt.hostSlice(i8).?, aq0_fc.hostSlice(i8).?);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(as0_rt.hostSlice(f32).?), std.mem.sliceAsBytes(as0_fc.hostSlice(f32).?));
        try testing.expectEqualSlices(i8, aq1_rt.hostSlice(i8).?, aq1_fc.hostSlice(i8).?);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(as1_rt.hostSlice(f32).?), std.mem.sliceAsBytes(as1_fc.hostSlice(f32).?));
        try testing.expectEqualSlices(u16, ij1_rt.hostSlice(u16).?, ij1_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, iq_rt.hostSlice(u16).?, iq_fc.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, pf_out_rt.hostSlice(u16).?, pf_out_fc.hostSlice(u16).?);

        for ([_]turbonax_qsa.SelectPackedPolicy{
            .f16_t512_k512_d8,
            .f32_t512_k512_d11,
            .f16_t128_k512_d8,
            .f16_t512_k512_d11,
        }) |policy| {
            const sc = if (policy.dtype() == .float16) sc_f16 else sc_f32;
            const late_p0 = fc_dispatch.lateFcSpecializations();
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            const rt_fc = fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines);
            const hc_fc = fc_dispatch.FcCache.prewarmed(&hc_cache);
            _ = try fc_dispatch.encodeQsaSelectPacked(ctx.dev, rt_fc, &enc, .{
                .scores = sc,
                .ids = ids_rt,
                .q_offset = 2048,
                .ratio = 4,
                .policy = policy,
            });
            _ = try fc_dispatch.encodeQsaSelectPacked(ctx.dev, hc_fc, &enc, .{
                .scores = sc,
                .ids = ids_fc,
                .q_offset = 2048,
                .ratio = 4,
                .policy = policy,
            });
            const auto_res = try fc_dispatch.encodeQsaSelectAuto(ctx.dev, hc_fc, &enc, .{
                .scores = sc,
                .ids = ids_auto_fc,
                .q_offset = 2048,
                .ratio = 4,
                .policy = policy,
            });
            try testing.expect(!auto_res.used_split);
            enc.end();
            _ = try cb.commitAndWait();
            try testing.expectEqual(@as(u64, 1), fc_dispatch.lateFcSpecializations() - late_p0);
            try testing.expectEqualSlices(i32, ids_rt.hostSlice(i32).?, ids_fc.hostSlice(i32).?);
            try testing.expectEqualSlices(i32, ids_rt.hostSlice(i32).?, ids_auto_fc.hostSlice(i32).?);
        }
        try testing.expectEqual(@as(u64, 8), fc_dispatch.lateFcSpecializations() - late_w0);
        if (served_aot.enabled) try testing.expectEqual(rt_w0, runtimeCompileCount(ctx.dev));

        // 3. Re-running against the now-warm cache hits 0 late specializations and 0 new PSOs.
        const count_warm = hc_cache.count();
        const late_w1 = fc_dispatch.lateFcSpecializations();
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            const hc_fc = fc_dispatch.FcCache.prewarmed(&hc_cache);
            _ = try fc_dispatch.encodeHcSiluQuantRfPart(ctx.dev, hc_fc, &enc, sq0_rt);
            _ = try fc_dispatch.encodeHcSiluQuantRfPart(ctx.dev, hc_fc, &enc, sq1_rt);
            _ = try fc_dispatch.encodeQsaPrepIdxQ(ctx.dev, hc_fc, &enc, iq_spec_rt);
            _ = try fc_dispatch.encodeQsaPrefillNaxI8Paired(ctx.dev, hc_fc, &enc, pf_spec_rt);
            _ = try fc_dispatch.encodeQsaSelectAuto(ctx.dev, hc_fc, &enc, .{
                .scores = sc_f32,
                .ids = ids_auto_fc,
                .q_offset = 2048,
                .ratio = 4,
                .policy = .f32_t512_k512_d11,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try testing.expectEqual(count_warm, hc_cache.count());
        try testing.expectEqual(late_w1, fc_dispatch.lateFcSpecializations());
    }
}

const SERVED_TEST_VOCAB: usize = 512;
const SERVED_TEST_CTX: u32 = 384;
const SERVED_TEST_CHUNK: u32 = 64;
const HINT8_SERVED_CTX: u32 = 2304;
const HINT8_SERVED_CHUNK: u32 = 72;
const SERVED_TEST_DF2_WIN: u32 = 64;

fn viewTensorAt(t: qs.Tensor, byte_off: usize, dims: []const i32, dt: qs.DType) !qs.Tensor {
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + byte_off, t.hostPtr().? + byte_off, dims, dt);
    v.owner = t.owner;
    return v;
}

const Hint8ServedBuilder = struct {
    a: *qs.Arena,
    r: std.Random,

    fn bf16(self: Hint8ServedBuilder, dims: []const i32, center: f32, amp: f32) !qs.Tensor {
        const t = try self.a.allocTensor(dims, .bfloat16);
        for (t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(center + (self.r.float(f32) - 0.5) * 2.0 * amp);
        return t;
    }

    fn i8Rand(self: Hint8ServedBuilder, dims: []const i32) !qs.Tensor {
        const t = try self.a.allocTensor(dims, .int8);
        self.r.bytes(t.hostSlice(u8).?);
        return t;
    }

    fn f32Const(self: Hint8ServedBuilder, dims: []const i32, v: f32) !qs.Tensor {
        const t = try self.a.allocTensor(dims, .float32);
        @memset(t.hostSlice(f32).?, v);
        return t;
    }

    fn h8(self: Hint8ServedBuilder, n: i32, k: i32, scale: f32) !model_weights.LinearTensor {
        return .{ .hint8 = .{ .w_q = try self.i8Rand(&.{ n, k }), .w_s = try self.f32Const(&.{ @divExact(k, 256), n }, scale) } };
    }

    fn part(self: Hint8ServedBuilder, joined: model_weights.LinearTensor, first: usize, n: i32) !model_weights.LinearTensor {
        const w = joined.hint8;
        const k = w.w_q.shape[1];
        return .{ .hint8 = .{
            .w_q = try viewTensorAt(w.w_q, first * @as(usize, @intCast(k)), &.{ n, k }, .int8),
            .w_s = try self.f32Const(&.{ @divExact(k, 256), n }, w.w_s.hostSlice(f32).?[0]),
        } };
    }

    fn transposed(self: Hint8ServedBuilder, t: qs.Tensor) !qs.Tensor {
        const n: usize = @intCast(t.shape[0]);
        const k: usize = @intCast(t.shape[1]);
        const o = try self.a.allocTensor(&.{ t.shape[1], t.shape[0] }, .bfloat16);
        const s = t.hostSlice(u16).?;
        const d = o.hostSlice(u16).?;
        for (0..n) |i| {
            for (0..k) |j| d[j * n + i] = s[i * k + j];
        }
        return o;
    }

    fn hc(self: Hint8ServedBuilder, with_inject: bool) !model_weights.HcTensorBlock {
        const up = try self.h8(8192, 256, 0.002);
        const jhs_q = try self.a.allocTensor(&.{ 2048, 4, 256 }, .int8);
        const s = up.hint8.w_q.hostSlice(u8).?;
        const d = jhs_q.hostSlice(u8).?;
        for (0..4) |i| {
            for (0..2048) |j| @memcpy(d[(j * 4 + i) * 256 ..][0..256], s[(i * 2048 + j) * 256 ..][0..256]);
        }
        const inject = try self.bf16(&.{ 4, 8192 }, 0, 0.02);
        return .{
            .hc_norm = try self.bf16(&.{ 4, 2048 }, 1.0, 0.2),
            .down = try self.h8(256, 8192, 0.0005),
            .up = up,
            .inject = if (with_inject) .{ .bf16 = inject } else null,
            .up_jhs_q = jhs_q,
            .up_jhs_s = try self.f32Const(&.{ 2048, 4 }, 0.002),
            .inject_t = if (with_inject) .{ .raw = try self.transposed(inject) } else null,
        };
    }

    fn gdn(self: Hint8ServedBuilder) !model_weights.GdnTensorBlock {
        const qkvz = try self.h8(12288, 2048, 0.0006);
        const ab = try self.bf16(&.{ 64, 2048 }, 0, 0.04);
        const a_log = try self.bf16(&.{32}, -2.0, 1.0);
        const a_log_f32 = try self.a.allocTensor(&.{32}, .float32);
        for (a_log_f32.hostSlice(f32).?, a_log.hostSlice(u16).?) |*f, b| f.* = qs.bf16ToF32(b);
        return .{
            .in_proj_qkv = try self.part(qkvz, 0, 8192),
            .in_proj_z = try self.part(qkvz, 8192, 4096),
            .in_proj_a = .{ .bf16 = try viewTensorAt(ab, 0, &.{ 32, 2048 }, .bfloat16) },
            .in_proj_b = .{ .bf16 = try viewTensorAt(ab, 32 * 2048 * 2, &.{ 32, 2048 }, .bfloat16) },
            .in_proj_qkvz = qkvz,
            .in_proj_ab = .{ .bf16 = ab },
            .in_proj_ab_t = .{ .raw = try self.transposed(ab) },
            .out_proj = try self.h8(2048, 4096, 0.0006),
            .conv1d_w = try self.bf16(&.{ 8192, 4 }, 0, 0.2),
            .a_log = a_log_f32,
            .a_log_bf16 = a_log,
            .dt_bias = try self.bf16(&.{32}, 0, 0.25),
            .norm_w = try self.bf16(&.{128}, 1.0, 0.2),
        };
    }

    fn full(self: Hint8ServedBuilder) !model_weights.FullAttnTensorBlock {
        const j = try self.h8(9856, 2048, 0.0006);
        return .{
            .q_proj = try self.part(j, 0, 8192),
            .k_proj = try self.part(j, 8192, 512),
            .v_proj = try self.part(j, 8704, 512),
            .o_proj = try self.h8(2048, 4096, 0.0006),
            .q_norm = try self.bf16(&.{256}, 1.0, 0.2),
            .k_norm = try self.bf16(&.{256}, 1.0, 0.2),
            .idx_qk = try self.part(j, 9216, 640),
            .idx_q_norm = try self.bf16(&.{128}, 1.0, 0.2),
            .idx_k_norm = try self.bf16(&.{128}, 1.0, 0.2),
            .joined_qkvi = j,
        };
    }

    fn moeHint8(self: Hint8ServedBuilder, ctx: *qs.Context) !model_weights.MoeTensorBlock {
        const a = self.a;
        const router = try self.bf16(&.{ 256, 2048 }, 0, 0.15);
        const sg = try self.bf16(&.{ 1, 2048 }, 0, 0.04);
        const router_q = try a.allocTensor(&.{ 256, 2048 }, .int8);
        const router_s = try a.allocTensor(&.{ 8, 256 }, .float32);
        const sg_rot = try a.allocTensor(&.{2048}, .float32);
        var s = try gpu_step.StepScope.begin(ctx, null);
        errdefer s.abort();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &s.enc, .{ .x = router, .q = router_q, .s = router_s, .variant = .r1 });
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &s.enc, .{ .x = sg, .x_rot = try viewTensorAt(sg_rot, 0, &.{ 1, 2048 }, .float32) });
        _ = try s.commitAndWait();

        const gu = try self.h8(1024, 2048, 0.0006);
        return .{
            .router = .{ .bf16 = router },
            .router_q = router_q,
            .router_s = router_s,
            .sg_rot_f32 = sg_rot,
            .experts = .{ .hint8 = .{
                .gu_w = try self.i8Rand(&.{ 256, 1024, 2048 }),
                .gu_s = try self.f32Const(&.{ 256, 8, 1024 }, 0.0015),
                .dn_w = try self.i8Rand(&.{ 256, 2048, 512 }),
                .dn_s = try self.f32Const(&.{ 256, 2, 2048 }, 0.0015),
            } },
            .shared_gate = try self.part(gu, 0, 512),
            .shared_up = try self.part(gu, 512, 512),
            .shared_gate_up = gu,
            .shared_down = try self.h8(2048, 512, 0.0006),
            .shared_expert_gate = .{ .bf16 = sg },
        };
    }

    fn moeHint4l(self: Hint8ServedBuilder, ctx: *qs.Context) !model_weights.MoeTensorBlock {
        const a = self.a;
        const router = try self.bf16(&.{ 256, 2048 }, 0, 0.15);
        const sg = try self.bf16(&.{ 1, 2048 }, 0, 0.04);
        const router_q = try a.allocTensor(&.{ 256, 2048 }, .int8);
        const router_s = try a.allocTensor(&.{ 8, 256 }, .float32);
        const sg_rot = try a.allocTensor(&.{2048}, .float32);
        var s = try gpu_step.StepScope.begin(ctx, null);
        errdefer s.abort();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &s.enc, .{ .x = router, .q = router_q, .s = router_s, .variant = .r1 });
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &s.enc, .{ .x = sg, .x_rot = try viewTensorAt(sg_rot, 0, &.{ 1, 2048 }, .float32) });
        _ = try s.commitAndWait();

        const gu_w = try a.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
        self.r.bytes(gu_w.hostSlice(u8).?);
        const gu_m = try a.allocTensor(&.{ 256, 1024, 8 }, .uint64);
        @memset(gu_m.hostSlice(u64).?, 0x1111_1111_1111_1111);
        const dn_w = try a.allocTensor(&.{ 256, 2048, 256 }, .uint8);
        self.r.bytes(dn_w.hostSlice(u8).?);
        const dn_m = try a.allocTensor(&.{ 256, 2048, 2 }, .uint64);
        @memset(dn_m.hostSlice(u64).?, 0x1111_1111_1111_1111);

        const gu = try self.h8(1024, 2048, 0.0006);
        return .{
            .router = .{ .bf16 = router },
            .router_q = router_q,
            .router_s = router_s,
            .sg_rot_f32 = sg_rot,
            .experts = .{ .hint4l = .{
                .gu_w = gu_w,
                .gu_m = gu_m,
                .gu_s = try self.f32Const(&.{ 256, 8, 1024 }, 0.0015),
                .gu_s_enb = try self.f32Const(&.{ 256, 1024, 8 }, 0.0015),
                .dn_w = dn_w,
                .dn_m = dn_m,
                .dn_s = try self.f32Const(&.{ 256, 2, 2048 }, 0.0015),
                .dn_s_enb = try self.f32Const(&.{ 256, 2048, 2 }, 0.0015),
            } },
            .shared_gate = try self.part(gu, 0, 512),
            .shared_up = try self.part(gu, 512, 512),
            .shared_gate_up = gu,
            .shared_down = try self.h8(2048, 512, 0.0006),
            .shared_expert_gate = .{ .bf16 = sg },
        };
    }
};

const SynthTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    bytes: []const u8,
};

fn writeSynthSafetensors(
    alloc: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sub_path: []const u8,
    tensors: []const SynthTensor,
) !void {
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
            const p = try std.fmt.bufPrint(sb[s_len..], "{s}{d}", .{ if (di > 0) "," else "", d });
            s_len += p.len;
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
    const f = try dir.createFile(io, sub_path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, buf);
}

test "MetalExecutor: served steps (M=1..16, M=64, MTP observe+draft, DFlash2) on HINT8, HINT4L, and oQ4e hit late_fc_specializations == 0 and rt_jit == 0" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const alloc = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    // ── Parts A & B: HINT8 and HINT4L MetalExecutor (GDN + FullAttn + Unified MoE + MTP + DFlash2) ──
    inline for (.{ false, true }) |is_hint4l| {
        const route_label = if (is_hint4l) "HINT4L" else "HINT8";
        var owns_raw = true;
        var ctx = try qs.Context.init(alloc);
        errdefer if (owns_raw) ctx.deinit();
        if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) {
            ctx.deinit();
            return error.SkipZigTest;
        }
        try registerServedMetallib(ctx.dev);

        var w_arena = try ctx.createArena(1400 * 1024 * 1024);
        errdefer if (owns_raw) w_arena.deinit();
        var prng = std.Random.DefaultPrng.init(if (is_hint4l) 0x82_5e7f_0002 else 0x82_5e7f_0001);
        const m: Hint8ServedBuilder = .{ .a = &w_arena, .r = prng.random() };

        const cfg = qwen4.served_model.withServedSizes(.{
            .vocab_size = SERVED_TEST_VOCAB,
            .num_hidden_layers = 4,
            .max_position_embeddings = SERVED_TEST_CTX,
            .full_attention_interval = 4,
            .has_ple = false,
            .gdn_state_f32 = false,
            .hint8 = .{ .is_hint4l_experts = is_hint4l, .block_size = 256, .hadamard = 256 },
        });

        const embed = try m.bf16(&.{ SERVED_TEST_VOCAB, 2048 }, 0, 0.25);
        const lm_head = try m.h8(SERVED_TEST_VOCAB, 2048, 0.008);
        const hc_attn = try m.hc(true);
        const hc_mlp = try m.hc(true);
        const mixer = try m.hc(false);
        const gdn_blk = try m.gdn();
        const full_blk = try m.full();
        const moe_blk = if (is_hint4l) try m.moeHint4l(&ctx) else try m.moeHint8(&ctx);
        const q_scale = try m.bf16(&.{1}, 1.0 / 128.0, 0);
        const k_scale = try m.bf16(&.{1}, 1.0 / @sqrt(128.0), 0);

        const mtp_attn = full_blk;
        const mtp_idx_k = try m.part(mtp_attn.joined_qkvi.?, 9216 + 512, 128);
        const mtp_blk: model_weights.MtpTensorBlock = .{
            .prefix = "mtp",
            .pre_norm_emb = try m.bf16(&.{2048}, 1.0, 0.1),
            .pre_norm_hid = try m.bf16(&.{8192}, 1.0, 0.1),
            .fc_emb = try m.h8(2048, 2048, 0.0006),
            .fc_hid = try m.h8(2048, 2048, 0.0006),
            .fc_hid_flat = false,
            .hc_attn = hc_attn,
            .self_attn = mtp_attn,
            .idx_k = mtp_idx_k,
            .hc_mlp = hc_mlp,
            .moe = moe_blk,
            .mixer = mixer,
        };

        const layers = try alloc.alloc(model_weights.LayerTensors, 4);
        errdefer if (owns_raw) alloc.free(layers);
        layers[0] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_blk }, .moe = moe_blk };
        layers[1] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_blk }, .moe = moe_blk };
        layers[2] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_blk }, .moe = moe_blk };
        layers[3] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .full = full_blk }, .moe = moe_blk };

        var weights: model_weights.LoadedQwen4Weights = .{
            .allocator = alloc,
            .prefix = "model",
            .active_route = .hint8,
            .embed_tokens = .{ .bf16 = embed },
            .lm_head = lm_head,
            .final_mixer = mixer,
            .layers = layers,
            .mtp = mtp_blk,
            .gdn_q_scale_bf16 = q_scale,
            .gdn_k_scale_bf16 = k_scale,
        };

        const df2 = qwen4.drafter_dflash2;
        var df2_cfg = df2.withServedSizes(.{
            .vocab_size = SERVED_TEST_VOCAB,
            .num_hidden_layers = 1,
            .sliding_window = SERVED_TEST_DF2_WIN,
            .block_size = 8,
            .mask_token_id = 0,
            .num_target_layers = 2,
        });
        df2_cfg.target_layer_ids = @splat(0);
        df2_cfg.target_layer_ids[0] = 0;
        df2_cfg.target_layer_ids[1] = 2;

        const df2_ln = try m.bf16(&.{2048}, 1.0, 0.1);
        const df2_qk_n = try m.bf16(&.{128}, 1.0, 0.1);
        const df2_cbase = try m.bf16(&.{ 2, 2, 2048 }, 0, 0.1);
        const df2_cproj = try m.bf16(&.{ 512, 2048 }, 0, 0.05);
        const df2_layers = try alloc.alloc(df2.DFlash2LayerWeights, 1);
        errdefer if (owns_raw) alloc.free(df2_layers);
        df2_layers[0] = .{
            .input_layernorm = df2_ln,
            .post_attention_layernorm = df2_ln,
            .qkv_proj = .{ .bf16 = try m.bf16(&.{ 2560, 2048 }, 0, 0.04) },
            .kv_proj = .{ .bf16 = try m.bf16(&.{ 512, 2048 }, 0, 0.04) },
            .o_proj = .{ .bf16 = try m.bf16(&.{ 2048, 2048 }, 0, 0.04) },
            .q_norm = df2_qk_n,
            .k_norm = df2_qk_n,
            .attention_conv = .{ .base_kernel = df2_cbase, .kernel_projection = .{ .bf16 = df2_cproj } },
            .gate_up_proj = .{ .bf16 = try m.bf16(&.{ 12288, 2048 }, 0, 0.04) },
            .mlp_down = .{ .bf16 = try m.bf16(&.{ 2048, 6144 }, 0, 0.04) },
            .mlp_conv = .{ .base_kernel = df2_cbase, .kernel_projection = .{ .bf16 = df2_cproj } },
        };
        const df2_w: df2.DFlash2Weights = .{
            .allocator = alloc,
            .config = df2_cfg,
            .fc = .{ .bf16 = try m.bf16(&.{ 2048, 4096 }, 0, 0.04) },
            .hidden_norm = df2_ln,
            .norm = df2_ln,
            .layers = df2_layers,
        };

        const fast_caps = forward_dataflow.FastWeightCaps.fromWeights(&weights, true);
        const base_scratch = forward_dataflow.computeExecutorScratchBytesWithCaps(
            cfg,
            .hint8,
            HINT8_SERVED_CTX,
            HINT8_SERVED_CHUNK,
            metal_executor.MAX_STEP_TOKENS,
            32,
            16,
            128,
            512,
            0,
            0,
            false,
            0,
            fast_caps,
        );
        const df2_scratch = df2.maxDraftScratchBytes(df2_cfg, .of(&df2_w), cfg.vocab_size) + 32 * 1024 * 1024;
        const mtp_scratch = qwen4.drafter_mtp.requiredChainedScratchBytes(.{
            .cfg = cfg,
            .active_route = .hint8,
            .max_prefill_chunk = HINT8_SERVED_CHUNK,
            .context_window = HINT8_SERVED_CTX,
            .sh_inter = 512,
            .fc_hid_flat = false,
        }) + 32 * 1024 * 1024;
        var state_arena = try ctx.createArena(160 * 1024 * 1024);
        const scratch_arena = try ctx.createArena(@intCast(@max(base_scratch, @max(df2_scratch, mtp_scratch))));

        const slot_states = try alloc.alloc(forward_dataflow.SlotDataflowState, 1);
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
        kvk[0] = try state_arena.allocTensor(&.{ 1, 2, @intCast(HINT8_SERVED_CTX), 256 }, .bfloat16);
        kvv[0] = try state_arena.allocTensor(&.{ 1, 2, @intCast(HINT8_SERVED_CTX), 256 }, .bfloat16);
        qkp[0] = try state_arena.allocTensor(&.{ @intCast(HINT8_SERVED_CTX / 4), 128 }, .bfloat16);
        @memset(kvk[0].hostSlice(u16).?, 0);
        @memset(kvv[0].hostSlice(u16).?, 0);
        @memset(qkp[0].hostSlice(u16).?, 0);
        qkt[0] = try state_arena.allocTensor(&.{ 4, 128 }, .bfloat16);
        qtl[0] = 0;
        qnb[0] = 0;
        ck[0] = try state_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16);
        cv[0] = try state_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16);
        ckr[0] = try state_arena.allocTensor(&.{ 8, 128 }, .bfloat16);

        const logits_t = try state_arena.allocTensor(&.{ metal_executor.MAX_STEP_TOKENS, SERVED_TEST_VOCAB }, .float32);
        @memset(logits_t.hostSlice(f32).?, 0.0);
        const vh_stream = try state_arena.allocTensor(&.{ 8, 8192 }, .bfloat16);
        var vc_df2_taps: [qwen4.spec_decode.MAX_DFLASH2_TAPS]qs.Tensor = undefined;
        for (0..df2_cfg.num_target_layers) |ti| {
            vc_df2_taps[ti] = try state_arena.allocTensor(&.{ 8, 2048 }, .bfloat16);
        }
        const dmax: i32 = @intCast(qwen4.spec_decode.MAX_DRAFT_TOKENS);
        const mtp_st: qwen4.spec_decode.MtpSlotState = .{
            .k_cache = try state_arena.allocTensor(&.{ 1, 2, @intCast(HINT8_SERVED_CTX), 256 }, .bfloat16),
            .v_cache = try state_arena.allocTensor(&.{ 1, 2, @intCast(HINT8_SERVED_CTX), 256 }, .bfloat16),
            .qsa_k_pool = try state_arena.allocTensor(&.{ @intCast(HINT8_SERVED_CTX / 4), 128 }, .bfloat16),
            .qsa_k_raw_tail = try state_arena.allocTensor(&.{ 4, 128 }, .bfloat16),
            .last_stream = try state_arena.allocTensor(&.{ 1, 8192 }, .bfloat16),
            .draft_k = try state_arena.allocTensor(&.{ 1, 2, dmax, 256 }, .bfloat16),
            .draft_v = try state_arena.allocTensor(&.{ 1, 2, dmax, 256 }, .bfloat16),
            .draft_kraw = try state_arena.allocTensor(&.{ dmax, 128 }, .bfloat16),
            .draft_stream = try state_arena.allocTensor(&.{ 1, 8192 }, .bfloat16),
        };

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
                .verify_h_stream = vh_stream,
                .has_verify_h_stream = true,
                .dflash2_taps = vc_df2_taps,
                .dflash2_num_taps = df2_cfg.num_target_layers,
            },
            .mtp = mtp_st,
        };

        const df2_slots = try alloc.alloc(df2.DFlash2SlotState, 1);
        const k_rings = try alloc.alloc(qs.Tensor, 1);
        const v_rings = try alloc.alloc(qs.Tensor, 1);
        const pf_taps = try alloc.alloc(qs.Tensor, df2_cfg.num_target_layers);
        k_rings[0] = try state_arena.allocTensor(&.{ 2, @intCast(SERVED_TEST_DF2_WIN), 128 }, .bfloat16);
        v_rings[0] = try state_arena.allocTensor(&.{ 2, @intCast(SERVED_TEST_DF2_WIN), 128 }, .bfloat16);
        for (0..df2_cfg.num_target_layers) |ti| {
            pf_taps[ti] = try state_arena.allocTensor(&.{ @intCast(SERVED_TEST_DF2_WIN), 2048 }, .bfloat16);
        }
        df2_slots[0] = .{
            .k_rings = k_rings,
            .v_rings = v_rings,
            .prefill_taps = pf_taps,
            .ring_cap = SERVED_TEST_DF2_WIN,
            .sliding_window = SERVED_TEST_DF2_WIN,
        };

        // Prewarm model-fixed FC pipelines once at load, then enable FC dispatch on the single owner (`exec`).
        const n_warm = try warmModelFixedFcPipelines(ctx.dev, &ctx.pipelines, cfg, &weights, &df2_w);
        try testing.expect(n_warm > 0);

        var exec: metal_executor.MetalExecutor = .{
            .allocator = alloc,
            .cfg = cfg,
            .active_route = .hint8,
            .context_window = HINT8_SERVED_CTX,
            .prefill_chunk = HINT8_SERVED_CHUNK,
            .max_concurrent = 1,
            .ctx = ctx,
            .memory = try .init(16384, true),
            .weights_arena = w_arena,
            .ple_arena = null,
            .state_arena = state_arena,
            .scratch_arena = scratch_arena,
            .weights = weights,
            .slot_states = slot_states,
            .fc_pipelines_prewarmed = true,
            .dflash2 = null,
            .dflash2_slots = &.{},
            .dflash2_layer_shift = 0,
            .last_runtime_compile_count = runtimeCompileCount(ctx.dev),
            .verify_ready = true,
        };
        owns_raw = false;
        defer {
            exec.dflash2 = df2_w;
            exec.dflash2_slots = df2_slots;
            exec.deinit();
        }

        const RunHint8 = struct {
            logits_m12: [SERVED_TEST_VOCAB]f32,
            logits_verify_lt800: [SERVED_TEST_VOCAB]f32,
            logits_verify_ge800: [SERVED_TEST_VOCAB]f32,
            logits_df2: [SERVED_TEST_VOCAB]f32,
            logits_sparse: [SERVED_TEST_VOCAB]f32,
            mtp_draft: [4]u32,
            df2_draft: [4]u32,

            fn execWorkload(
                ex: *metal_executor.MetalExecutor,
                dw_val: df2.DFlash2Weights,
                ds_val: []df2.DFlash2SlotState,
            ) !@This() {
                var out: @This() = .{
                    .logits_m12 = undefined,
                    .logits_verify_lt800 = undefined,
                    .logits_verify_ge800 = undefined,
                    .logits_df2 = undefined,
                    .logits_sparse = undefined,
                    .mtp_draft = @splat(0),
                    .df2_draft = @splat(0),
                };
                var tel: qwen4.call_telemetry.CallTelemetry = .{};
                var toks64: [64]u32 = undefined;
                for (&toks64, 0..) |*t, i| t.* = @intCast((i % 250) + 1);
                const verify_draft = [_]u32{ 31, 37, 41, 43, 47, 53, 59 };

                ex.dflash2 = null;
                ex.dflash2_slots = &.{};
                ex.resetSlotStateForce(0);

                // 1. M = 64 prefill (exercises GdnNormGateUnifiedQuant, encodeAttnGateMulQuantPrefill, QuantB256, MTP observe).
                _ = try ex.runForwardStep(0, &toks64, .prefill, true, null, &tel);

                // 2. Every width M = 1..16 (covers M=1 decode, M=2..8 unified verify/HC/MoE, M=9..12 GEMV+sliced unified,
                //    M=13..16 sliced unified MoE/HC + GDN quant/norm-gate + encodeAttnGateMulQuantPrefill).
                var width: usize = 1;
                while (width <= 16) : (width += 1) {
                    _ = try ex.runForwardStep(0, toks64[0..width], if (width == 1) .decode_batch else .prefill, true, null, &tel);
                }
                const r_m12 = @as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..SERVED_TEST_VOCAB];
                @memcpy(&out.logits_m12, r_m12);

                // 2b. Real read-only `.tree_verify` (`verifyLinearChain`) across ALL verify widths M = 2..8
                //     at `kv_pos < 800` (hits HINT8 MoE 4/5 policy boundary + legacy dense SDPA for M=2..5 + unified dense M=6..8).
                for (1..verify_draft.len + 1) |d_len| {
                    _ = try ex.verifyLinearChain(0, 11, verify_draft[0..d_len], null, &tel);
                    if (d_len == 4) {
                        const r_v = @as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 4).?)))[0..SERVED_TEST_VOCAB];
                        @memcpy(&out.logits_verify_lt800, r_v);
                    }
                }

                // 2c. Real read-only `.tree_verify` (`verifyLinearChain`) across ALL verify widths M = 2..8
                //     at `kv_pos == 800` (crosses the QSA dense 799/800 cutoff: M=2..4 & 6..8 unified dense SDPA,
                //     M=5 legacy dense SDPA + HINT8 small-M MoE).
                ex.resetSlotStateForce(0);
                @memset(ex.slot_states[0].kv_k_caches[0].hostSlice(u16).?, 0);
                @memset(ex.slot_states[0].kv_v_caches[0].hostSlice(u16).?, 0);
                @memset(ex.slot_states[0].qsa_k_pools[0].hostSlice(u16).?, 0);
                ex.slot_states[0].kv_pos = forward_dataflow.QsaServingPolicy.HINT_DENSE_KV_CUTOFF;
                ex.slot_states[0].qsa_nb_cached[0] = forward_dataflow.QsaServingPolicy.HINT_DENSE_KV_CUTOFF / 4;
                for (1..verify_draft.len + 1) |d_len| {
                    _ = try ex.verifyLinearChain(0, 13, verify_draft[0..d_len], null, &tel);
                    if (d_len == 3) {
                        const r_v = @as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 3).?)))[0..SERVED_TEST_VOCAB];
                        @memcpy(&out.logits_verify_ge800, r_v);
                    }
                }

                // Restore clean post-prefill state for MTP speculative round.
                ex.resetSlotStateForce(0);
                _ = try ex.runForwardStep(0, &toks64, .prefill, true, null, &tel);

                // 3. MTP greedy speculative round (MTP observe + MTP draft chain + verify + commit).
                var verify_toks: [5]u32 = @splat(0);
                const mtp_res = try ex.runGreedySpeculativeRound(0, 17, 4, &out.mtp_draft, &verify_toks, null, &tel);
                try testing.expect(mtp_res.n_draft > 0);
                const mtp_commit = [_]u32{ 17, out.mtp_draft[0] };
                try ex.commitSpeculativeRound(0, 1, &mtp_commit, null, &tel);

                // 4. DFlash2 round on the same executor (reset slot -> prefill -> decode -> DFlash2 verify + commit).
                ex.dflash2 = dw_val;
                ex.dflash2_slots = ds_val;
                ex.resetSlotStateForce(0);
                _ = try ex.runForwardStep(0, toks64[0..12], .prefill, true, null, &tel);
                _ = try ex.runForwardStep(0, &.{19}, .decode_batch, true, null, &tel);
                const r_df2 = @as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..SERVED_TEST_VOCAB];
                @memcpy(&out.logits_df2, r_df2);
                const df2_res = try ex.runGreedySpeculativeRound(0, 23, 4, &out.df2_draft, &verify_toks, null, &tel);
                try testing.expect(df2_res.n_draft > 0);
                const df2_commit = [_]u32{ 23, out.df2_draft[0] };
                try ex.commitSpeculativeRound(0, 1, &df2_commit, null, &tel);

                // 5. Sparse prefill M=16 (prompt tail) + M=66 (prefill_1a m=65 > HC_DEC_MAX_M=64, kv_pos=2052 >= budget+ratio)
                //    + sparse decode M=1 + sparse verify M=4 & M=5 (across HINT8 MoE 4/5 boundary in sparse QSA regime):
                //    exercises HcSiluQuantRfPartCore (both with_inj=true & with_inj=false),
                //    QsaPrepIdxQCore (qk_s1=640, pos_s0=1), QsaSelectPackedCore, QsaPrefillNaxI8PairedCore, and QsaDecodeMergeGate.
                ex.dflash2 = null;
                ex.dflash2_slots = &.{};
                ex.resetSlotStateForce(0);
                @memset(ex.slot_states[0].kv_k_caches[0].hostSlice(u16).?, 0);
                @memset(ex.slot_states[0].kv_v_caches[0].hostSlice(u16).?, 0);
                @memset(ex.slot_states[0].qsa_k_pools[0].hostSlice(u16).?, 0);
                ex.slot_states[0].kv_pos = 2052;
                ex.slot_states[0].qsa_nb_cached[0] = 2052 / 4;
                var toks66: [66]u32 = undefined;
                for (&toks66, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % SERVED_TEST_VOCAB);
                _ = try ex.runForwardStep(0, toks66[0..16], .prefill, true, null, &tel);
                _ = try ex.runForwardStep(0, &toks66, .prefill, true, null, &tel);
                _ = try ex.verifyLinearChain(0, 29, verify_draft[0..3], null, &tel); // M=4 sparse verify
                _ = try ex.verifyLinearChain(0, 29, verify_draft[0..4], null, &tel); // M=5 sparse verify
                _ = try ex.runForwardStep(0, &.{29}, .decode_batch, true, null, &tel);
                _ = try ex.runForwardStep(0, &.{31}, .decode_batch, true, null, &tel);
                const r_sp = @as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..SERVED_TEST_VOCAB];
                @memcpy(&out.logits_sparse, r_sp);
                return out;
            }
        };

        // Pass 1: prewarmed executor -> 0 late FC specializations, rt_jit == 0.
        const late0 = fc_dispatch.lateFcSpecializations();
        const rt0 = runtimeCompileCount(exec.ctx.dev);
        const warm_out = try RunHint8.execWorkload(&exec, df2_w, df2_slots);
        const late1 = fc_dispatch.lateFcSpecializations();
        const rt1 = runtimeCompileCount(exec.ctx.dev);
        try testing.expectEqual(late0, late1);
        if (served_aot.enabled) try testing.expectEqual(rt0, rt1);

        // Pass 2: unprewarmed cache with `fc_pipelines_prewarmed = true` (no warmModelFixedFcPipelines call)
        // exercises EVERY reached HINT/MTP/DFlash2 family's late retry key copy -> late > 0, rt_jit == 0,
        // and 0-ULP bit-identical logits & draft tokens vs Pass 1.
        exec.ctx.pipelines.deinit();
        exec.ctx.pipelines = qs.PipelineCache.init(alloc);
        const late2_start = fc_dispatch.lateFcSpecializations();
        const rt2_start = runtimeCompileCount(exec.ctx.dev);
        const cold_out = try RunHint8.execWorkload(&exec, df2_w, df2_slots);
        const late2_end = fc_dispatch.lateFcSpecializations();
        const rt2_end = runtimeCompileCount(exec.ctx.dev);
        try testing.expect(late2_end > late2_start);
        if (served_aot.enabled) try testing.expectEqual(rt2_start, rt2_end);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&warm_out.logits_m12), std.mem.sliceAsBytes(&cold_out.logits_m12));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&warm_out.logits_verify_lt800), std.mem.sliceAsBytes(&cold_out.logits_verify_lt800));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&warm_out.logits_verify_ge800), std.mem.sliceAsBytes(&cold_out.logits_verify_ge800));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&warm_out.logits_df2), std.mem.sliceAsBytes(&cold_out.logits_df2));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&warm_out.logits_sparse), std.mem.sliceAsBytes(&cold_out.logits_sparse));
        try testing.expectEqualSlices(u32, &warm_out.mtp_draft, &cold_out.mtp_draft);
        try testing.expectEqualSlices(u32, &warm_out.df2_draft, &cold_out.df2_draft);
        std.debug.print("[qwen4-208-served] {s} (M=1..16,64 + verify M=2..8@<800/>=800/sparse + MTP + DFlash2): fc_warmed={d} prewarm_late_fc={d} unprewarmed_late_fc={d} rt_jit={d} parity_0ulp=true\n", .{
            route_label, n_warm, late1 - late0, late2_end - late2_start, rt2_end -| rt0,
        });
    }

    // ── Part B: oQ4e + MTP MetalExecutor via real `MetalExecutor.init` on `oq4e_pack_layout` ──
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();

        var build_arena = std.heap.ArenaAllocator.init(alloc);
        defer build_arena.deinit();
        const ba = build_arena.allocator();
        const OQ_VOCAB: usize = 512;
        const PLE_BASE: u32 = 61;
        const hash = try qwen4.ple_hash.NgramHash.init(OQ_VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
        const pack = try oq4e_pack_layout.build(ba, .{
            .layers = 4,
            .vocab = OQ_VOCAB,
            .experts = 16,
            .ple_shards = 2,
            .ple_shard_rows = @divExact(hash.total_rows, 2),
            .ple_base = PLE_BASE,
        });
        var out_t: std.ArrayList(SynthTensor) = .empty;
        for (pack.tensors, 0..) |t, ti| {
            var elems: usize = 1;
            for (t.shape) |d| elems *= @intCast(d);
            const is_gate = std.mem.indexOf(u8, t.name, ".shared_expert_gate.") != null;
            var rng = std.Random.DefaultPrng.init(0x8204_0000 + ti);
            const r = rng.random();
            if (std.mem.eql(u8, t.dtype, "U32")) {
                const bytes = try ba.alloc(u8, elems * 4);
                r.bytes(bytes);
                try out_t.append(ba, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = bytes });
            } else if (std.mem.eql(u8, t.dtype, "I64")) {
                const v = try ba.alloc(i64, elems);
                const from: []const i64 = if (std.mem.endsWith(u8, t.name, "vocab_sizes"))
                    &hash.vocab
                else if (std.mem.endsWith(u8, t.name, "offsets"))
                    &hash.offsets
                else
                    &hash.multipliers;
                @memcpy(v, from[0..v.len]);
                try out_t.append(ba, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
            } else {
                const v = try ba.alloc(u16, elems);
                const af = t.affine;
                for (v) |*e| e.* = qs.f32ToBf16(if (af) |q| blk: {
                    if (is_gate) break :blk if (q.field == .scales) 1.0 / 1024.0 else 0.0;
                    const k_f: f32 = @floatFromInt(t.shape[t.shape.len - 1] * q.group);
                    const top: f32 = @floatFromInt((@as(u32, 1) << @intCast(q.bits)) - 1);
                    const step = @sqrt(12.0 / k_f) / top;
                    break :blk if (q.field == .scales) step else -step * top / 2.0;
                } else if (std.mem.endsWith(u8, t.name, "linear_attn.norm.weight"))
                    1.0
                else if (std.mem.endsWith(u8, t.name, ".weight_scale"))
                    0.5
                else if (std.mem.indexOf(u8, t.name, "norm") != null)
                    0.0
                else
                    r.floatNorm(f32) * 0.05);
                try out_t.append(ba, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
            }
        }
        const cf = try tmp.dir.createFile(io, "config.json", .{ .truncate = true });
        try cf.writeStreamingAll(io, pack.config_json);
        cf.close(io);
        try writeSynthSafetensors(ba, io, tmp.dir, "model.safetensors", out_t.items);
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(model_dir);

        const parsed_cfg = try config.parseConfigJson(alloc, pack.config_json);
        var ple_ng = hash;
        var exec = try metal_executor.MetalExecutor.init(
            alloc,
            model_dir,
            parsed_cfg,
            .oq4e,
            HINT8_SERVED_CTX,
            HINT8_SERVED_CHUNK,
            1,
            8 * 1024 * 1024 * 1024,
            &ple_ng,
            null,
        );
        defer exec.deinit();
        try testing.expect(exec.fc_pipelines_prewarmed);

        const RunOq4e = struct {
            logits_m12: [OQ_VOCAB]f32,
            logits_plan2: [OQ_VOCAB]f32,
            logits_sparse: [OQ_VOCAB]f32,
            mtp_draft: [4]u32,

            fn execWorkload(ex: *metal_executor.MetalExecutor, ng: *const qwen4.ple_hash.NgramHash) !@This() {
                var out: @This() = .{
                    .logits_m12 = undefined,
                    .logits_plan2 = undefined,
                    .logits_sparse = undefined,
                    .mtp_draft = @splat(0),
                };
                var tel: qwen4.call_telemetry.CallTelemetry = .{};
                var toks64: [64]u32 = undefined;
                for (&toks64, 0..) |*t, i| t.* = @intCast((i % 250) + 3);
                ex.resetSlotStateForce(0);
                _ = try ex.runForwardStep(0, &toks64, .prefill, true, ng, &tel);
                var width: usize = 1;
                while (width <= 16) : (width += 1) {
                    _ = try ex.runForwardStep(0, toks64[0..width], if (width == 1) .decode_batch else .prefill, true, ng, &tel);
                }
                const r_m12 = @as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..OQ_VOCAB];
                @memcpy(&out.logits_m12, r_m12);
                var verify_toks: [5]u32 = @splat(0);
                const mtp_res = try ex.runGreedySpeculativeRound(0, 61, 4, &out.mtp_draft, &verify_toks, ng, &tel);
                try testing.expect(mtp_res.n_draft > 0);
                const mtp_commit = [_]u32{ 61, out.mtp_draft[0] };
                try ex.commitSpeculativeRound(0, 1, &mtp_commit, ng, &tel);

                // 3. oQ4e Plan-2 & split_p1_p2 dense SDPA: kv_pos=1022 with M=4 straddles
                //    DENSE_SDPA_TWO_PASS_KEYS=1024 (`split_p1_p2`) and exercises non-zero tail_len=2
                //    in `PoolKPrepWithTail`; follow-up M=1 decode hits pure `plan2`.
                ex.resetSlotStateForce(0);
                @memset(ex.slot_states[0].kv_k_caches[0].hostSlice(u16).?, 0);
                @memset(ex.slot_states[0].kv_v_caches[0].hostSlice(u16).?, 0);
                @memset(ex.slot_states[0].qsa_k_pools[0].hostSlice(u16).?, 0);
                @memset(ex.slot_states[0].qsa_k_raw_tails[0].hostSlice(u16).?, 0);
                ex.slot_states[0].kv_pos = 1022;
                ex.slot_states[0].qsa_nb_cached[0] = 1022 / 4;
                ex.slot_states[0].qsa_k_tail_lens[0] = 1022 % 4;
                _ = try ex.runForwardStep(0, toks64[0..4], .prefill, true, ng, &tel);
                _ = try ex.runForwardStep(0, &.{23}, .decode_batch, true, ng, &tel);
                const r_p2 = @as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..OQ_VOCAB];
                @memcpy(&out.logits_plan2, r_p2);

                // 4. oQ4e sparse prefill M=16 + M=66 (kv_pos=2052 >= budget+ratio) + sparse decode M=1:
                //    exercises QsaPrepIdxQ, QsaSelectPacked, QsaPrefillNaxI8Paired, QsaDecodeParts, QsaDecodeMergeGate(.bf16),
                //    QsaAttnGateEpilogue(.bf16), and HcAffineQ8G64PrefillNorm/UpMix.
                ex.resetSlotStateForce(0);
                @memset(ex.slot_states[0].kv_k_caches[0].hostSlice(u16).?, 0);
                @memset(ex.slot_states[0].kv_v_caches[0].hostSlice(u16).?, 0);
                @memset(ex.slot_states[0].qsa_k_pools[0].hostSlice(u16).?, 0);
                @memset(ex.slot_states[0].qsa_k_raw_tails[0].hostSlice(u16).?, 0);
                ex.slot_states[0].kv_pos = 2052;
                ex.slot_states[0].qsa_nb_cached[0] = 2052 / 4;
                ex.slot_states[0].qsa_k_tail_lens[0] = 0;
                var toks66: [66]u32 = undefined;
                for (&toks66, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % OQ_VOCAB);
                _ = try ex.runForwardStep(0, toks66[0..16], .prefill, true, ng, &tel);
                _ = try ex.runForwardStep(0, &toks66, .prefill, true, ng, &tel);
                _ = try ex.runForwardStep(0, &.{29}, .decode_batch, true, ng, &tel);
                const r_sp = @as([*]const f32, @ptrCast(@alignCast(ex.logitsRowPtr(0, 0).?)))[0..OQ_VOCAB];
                @memcpy(&out.logits_sparse, r_sp);
                return out;
            }
        };

        // Pass 1: prewarmed by `MetalExecutor.init` -> 0 late FC specializations, rt_jit == 0.
        const late0 = fc_dispatch.lateFcSpecializations();
        const rt0 = runtimeCompileCount(exec.ctx.dev);
        const warm_out = try RunOq4e.execWorkload(&exec, &ple_ng);
        const late1 = fc_dispatch.lateFcSpecializations();
        const rt1 = runtimeCompileCount(exec.ctx.dev);
        try testing.expectEqual(late0, late1);
        if (served_aot.enabled) try testing.expectEqual(rt0, rt1);

        // Pass 2: empty `PipelineCache` with `fc_pipelines_prewarmed = true` -> exercises every reached
        // oQ4e/MTP/Plan-2/sparse late retry key copy (Q8G64, Group4, Q4RowInv, Unified MoE/GDN/QSA/HC)
        // with late > 0, rt_jit == 0, and 0-ULP bit-identical logits & draft tokens.
        exec.ctx.pipelines.deinit();
        exec.ctx.pipelines = qs.PipelineCache.init(alloc);
        const late2_start = fc_dispatch.lateFcSpecializations();
        const rt2_start = runtimeCompileCount(exec.ctx.dev);
        const cold_out = try RunOq4e.execWorkload(&exec, &ple_ng);
        const late2_end = fc_dispatch.lateFcSpecializations();
        const rt2_end = runtimeCompileCount(exec.ctx.dev);
        try testing.expect(late2_end > late2_start);
        if (served_aot.enabled) try testing.expectEqual(rt2_start, rt2_end);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&warm_out.logits_m12), std.mem.sliceAsBytes(&cold_out.logits_m12));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&warm_out.logits_plan2), std.mem.sliceAsBytes(&cold_out.logits_plan2));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&warm_out.logits_sparse), std.mem.sliceAsBytes(&cold_out.logits_sparse));
        try testing.expectEqualSlices(u32, &warm_out.mtp_draft, &cold_out.mtp_draft);
        std.debug.print("[qwen4-208-served] oQ4e (M=1..16,64 + MTP + Plan2 + Sparse): prewarm_late_fc={d} unprewarmed_late_fc={d} rt_jit={d} parity_0ulp=true\n", .{
            late1 - late0, late2_end - late2_start, rt2_end -| rt0,
        });
    }
}

test "qwen4 #208: MTP commit encodeQsaAppendRawKeys tracks late FC specializations via FcCache one-owner" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const alloc = testing.allocator;

    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try registerServedMetallib(ctx.dev);

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();
    var rng = std.Random.DefaultPrng.init(0x208C_0001);
    const rand = rng.random();

    const cfg = qwen4.served_model.withServedSizes(.{ .vocab_size = 512, .num_hidden_layers = 4 });

    const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
    for (norm_w.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16(1.0 + rand.floatNorm(f32) * 0.05);
    const k_raw = try arena.allocTensor(&.{ 1, 128 }, .bfloat16);
    for (k_raw.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16(rand.floatNorm(f32) * 0.25);
    const tail_init = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
    for (tail_init.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16(rand.floatNorm(f32) * 0.25);

    const tail_rt = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
    const tail_fc = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
    @memcpy(tail_rt.hostSlice(u16).?, tail_init.hostSlice(u16).?);
    @memcpy(tail_fc.hostSlice(u16).?, tail_init.hostSlice(u16).?);

    const pool_rt = try arena.allocTensor(&.{ 16, 128 }, .bfloat16);
    const pool_fc = try arena.allocTensor(&.{ 16, 128 }, .bfloat16);
    @memset(pool_rt.hostSlice(u16).?, 0);
    @memset(pool_fc.hostSlice(u16).?, 0);

    // 1. Runtime-only cache (`is_prewarmed == false`): completing a QSA block does NOT count as late FC.
    const late_rt0 = fc_dispatch.lateFcSpecializations();
    var nb_rt: u32 = 2;
    var tl_rt: u32 = 3; // tail_len=3 + n_rows=1 == ratio=4 -> completes a block via PoolKPrepWithTail!
    {
        var sc_cur = qwen4.drafter_mtp.ScratchCursor.fromArena(&arena);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.drafter_mtp.encodeQsaAppendRawKeys(
            ctx.dev,
            fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            &sc_cur,
            norm_w,
            k_raw,
            pool_rt,
            tail_rt,
            &nb_rt,
            &tl_rt,
            1,
            1,
            cfg,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    try testing.expectEqual(@as(u32, 3), nb_rt);
    try testing.expectEqual(@as(u32, 0), tl_rt);
    try testing.expectEqual(late_rt0, fc_dispatch.lateFcSpecializations());

    // 2. Prewarmed-flagged empty cache (`is_prewarmed == true` without prewarm): MUST record +1 late FC
    //    (proves MTP commit QSA block completion is no longer blind on `lateFcSpecializations()`).
    var fc_cache = qs.PipelineCache.init(alloc);
    defer fc_cache.deinit();
    const late_fc0 = fc_dispatch.lateFcSpecializations();
    var nb_fc: u32 = 2;
    var tl_fc: u32 = 3;
    {
        var sc_cur = qwen4.drafter_mtp.ScratchCursor.fromArena(&arena);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.drafter_mtp.encodeQsaAppendRawKeys(
            ctx.dev,
            fc_dispatch.FcCache.prewarmed(&fc_cache),
            &enc,
            &sc_cur,
            norm_w,
            k_raw,
            pool_fc,
            tail_fc,
            &nb_fc,
            &tl_fc,
            1,
            1,
            cfg,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    try testing.expectEqual(@as(u32, 3), nb_fc);
    try testing.expectEqual(@as(u32, 0), tl_fc);
    try testing.expectEqual(@as(u64, 1), fc_dispatch.lateFcSpecializations() - late_fc0);
    try testing.expectEqualSlices(u16, pool_rt.hostSlice(u16).?, pool_fc.hostSlice(u16).?);

    // 3. Second call against the now-populated cache records 0 late FC specializations.
    const late_fc1 = fc_dispatch.lateFcSpecializations();
    var nb_fc2: u32 = 2;
    var tl_fc2: u32 = 3;
    {
        var sc_cur = qwen4.drafter_mtp.ScratchCursor.fromArena(&arena);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.drafter_mtp.encodeQsaAppendRawKeys(
            ctx.dev,
            fc_dispatch.FcCache.prewarmed(&fc_cache),
            &enc,
            &sc_cur,
            norm_w,
            k_raw,
            pool_fc,
            tail_fc,
            &nb_fc2,
            &tl_fc2,
            1,
            1,
            cfg,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    try testing.expectEqual(late_fc1, fc_dispatch.lateFcSpecializations());
}

test "metal_executor: warmModelFixedFcPipelines covers Q8G64_KERNEL_ROWS (M=1,2,4,5,6,7,8 and 3,9..16) with rt_jit == 0, prewarm_late_fc == 0, and 0-ULP parity" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const alloc = testing.allocator;

    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try registerServedMetallib(ctx.dev);

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var seed: u64 = 0x248_0864_5678;
    const fill = struct {
        fn u(s: *u64) u32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @truncate(s.* >> 32);
        }
        fn bf(s: *u64) u16 {
            const v: f32 = (@as(f32, @floatFromInt(u(s) & 0xFFFF)) / 32768.0 - 1.0) * 0.25;
            return qs.f32ToBf16(v);
        }
        fn bfSlice(s: *u64, t: qs.Tensor) void {
            for (t.hostSlice(u16).?) |*v| v.* = bf(s);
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

    const k_q8: i32 = 1024;
    const n_q8: i32 = 512;
    const wq = try arena.allocTensor(&.{ n_q8, @divExact(k_q8, 4) }, .uint32);
    const sc = try arena.allocTensor(&.{ n_q8, @divExact(k_q8, 64) }, .bfloat16);
    const bi = try arena.allocTensor(&.{ n_q8, @divExact(k_q8, 64) }, .bfloat16);
    fill.u32Slice(&seed, wq);
    fill.bfSlice(&seed, sc);
    fill.bfSlice(&seed, bi);
    const q8_lin: model_weights.LinearTensor = .{ .affine = .{
        .w_q = wq,
        .scales = sc,
        .biases = bi,
        .bits = 8,
        .group_size = 64,
    } };
    const bf_lin: model_weights.LinearTensor = .{ .bf16 = dummyTensor(&.{ 4, 4 }, .bfloat16) };
    const oq_hc: model_weights.HcTensorBlock = .{ .hc_norm = dummyTensor(&.{2048}, .bfloat16), .down = bf_lin, .up = bf_lin };

    const cfg = qwen4.served_model.withServedSizes(.{});
    var layers = [_]model_weights.LayerTensors{.{
        .hc_attn = oq_hc,
        .hc_mlp = oq_hc,
        .attn = .{ .full = .{
            .q_proj = q8_lin,
            .k_proj = q8_lin,
            .v_proj = q8_lin,
            .o_proj = q8_lin,
            .idx_qk = q8_lin,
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
    var w: model_weights.LoadedQwen4Weights = .forTest(.oq4e);
    w.final_mixer = oq_hc;
    w.layers = &layers;
    w.mtp = null;
    w.lm_head = bf_lin;
    w.lm_head_q2 = null;

    var fc_cache = qs.PipelineCache.init(alloc);
    defer fc_cache.deinit();

    // 1. Before load-time prewarm: every kernel row width in Q8G64_KERNEL_ROWS (incl. M=5..8)
    //    must fail closed with PipelineNotPrepared.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        for (turbonax_nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS) |m_rows| {
            const mi: i32 = @intCast(m_rows);
            const x = try arena.allocTensor(&.{ mi, k_q8 }, .bfloat16);
            const y = try arena.allocTensor(&.{ mi, n_q8 }, .bfloat16);
            try testing.expectError(error.PipelineNotPrepared, turbonax_nax_bf16.row_exact_qmv.encodeQ8G64Fc(ctx.dev, &fc_cache, &enc, .{
                .x_in = x,
                .w_q = wq,
                .scales = sc,
                .biases = bi,
                .y_out = y,
            }));
        }
        enc.end();
    }

    // 2. Load-time prewarm must populate every Q8G64_KERNEL_ROWS specialization in one pass.
    const rt_warm0 = runtimeCompileCount(ctx.dev);
    const n_warmed = try warmModelFixedFcPipelines(ctx.dev, &fc_cache, cfg, &w, null);
    const rt_warm1 = runtimeCompileCount(ctx.dev);
    if (served_aot.enabled) try testing.expectEqual(rt_warm0, rt_warm1);
    try testing.expectEqual(fc_cache.count(), n_warmed);
    try expectQ8FullAttnWarmed(ctx.dev, &fc_cache, k_q8, n_q8, .{ n_q8, n_q8, n_q8, n_q8 });

    // 3. Served `fc_dispatch.encodeQ8G64` across M=1,2,4,5,6,7,8 (and padded/2-pass 3,9,10,12,16)
    //    must hit 0 late FC specializations, 0 new cache entries, rt_jit == 0, and 0-ULP parity
    //    against runtime `encodeQ8G64`.
    const count_after_warm = fc_cache.count();
    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(ctx.dev);
    const miss0 = catalog.precompiled_catalog.missCount();
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16 }) |m_rows| {
        const mi: i32 = @intCast(m_rows);
        const x = try arena.allocTensor(&.{ mi, k_q8 }, .bfloat16);
        const y_rt = try arena.allocTensor(&.{ mi, n_q8 }, .bfloat16);
        const y_fc = try arena.allocTensor(&.{ mi, n_q8 }, .bfloat16);
        fill.bfSlice(&seed, x);
        @memset(y_rt.hostSlice(u16).?, 0x7fc0);
        @memset(y_fc.hostSlice(u16).?, 0x7fc0);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x,
                .w_q = wq,
                .scales = sc,
                .biases = bi,
                .y_out = y_rt,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try fc_dispatch.encodeQ8G64(ctx.dev, fc_dispatch.FcCache.prewarmed(&fc_cache), &enc, .{
                .x_in = x,
                .w_q = wq,
                .scales = sc,
                .biases = bi,
                .y_out = y_fc,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try testing.expectEqualSlices(u16, y_rt.hostSlice(u16).?, y_fc.hostSlice(u16).?);
    }
    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(ctx.dev);
    const miss1 = catalog.precompiled_catalog.missCount();
    try testing.expectEqual(late0, late1);
    try testing.expectEqual(count_after_warm, fc_cache.count());
    if (served_aot.enabled) {
        try testing.expectEqual(rt0, rt1);
        try testing.expectEqual(miss0, miss1);
    }
    std.debug.print("[qwen4-248-q8g64] M=1..16 (Q8G64_KERNEL_ROWS len={d}): prewarm_late_fc={d} cache_delta={d} rt_jit={d} catalog_miss_count={d} parity_0ulp=true\n", .{
        turbonax_nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS.len,
        late1 - late0,
        fc_cache.count() - count_after_warm,
        rt1 -| rt0,
        miss1 -| miss0,
    });

    // 4. All 4 served oQ4e PLE Q8-G64 shapes {(8192,2048), (2048,2048), (8192,512), (2048,512)}
    //    across every M=1..16 with canceling-sums rows (x[r, k/2..k] == -x[r, 0..k/2]):
    //    warmModelFixedFcPipelines must prewarm every shape from lw.ple.{key_proj,value_proj},
    //    with 0-ULP FC-vs-runtime parity, prewarm_late_fc == 0, cache_delta == 0, and rt_jit == 0.
    const PleShape = struct { n: i32, k: i32 };
    const ple_shapes = [_]PleShape{
        .{ .n = 8192, .k = 2048 },
        .{ .n = 2048, .k = 2048 },
        .{ .n = 8192, .k = 512 },
        .{ .n = 2048, .k = 512 },
    };
    const dummyQ8 = struct {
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

    var ple_fc_cache = qs.PipelineCache.init(alloc);
    defer ple_fc_cache.deinit();

    var ple_layers = [_]model_weights.LayerTensors{
        .{
            .hc_attn = oq_hc,
            .hc_mlp = oq_hc,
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
                .shared_down = bf_lin,
                .shared_expert_gate = bf_lin,
            },
            .ple = .{
                .key_proj = dummyQ8(8192, 2048),
                .value_proj = dummyQ8(2048, 2048),
                .norm_key = dummyTensor(&.{128}, .bfloat16),
                .norm_query = dummyTensor(&.{128}, .bfloat16),
                .norm_conv = dummyTensor(&.{128}, .bfloat16),
                .conv_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
            },
        },
        .{
            .hc_attn = oq_hc,
            .hc_mlp = oq_hc,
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
                .shared_down = bf_lin,
                .shared_expert_gate = bf_lin,
            },
            .ple = .{
                .key_proj = dummyQ8(8192, 512),
                .value_proj = dummyQ8(2048, 512),
                .norm_key = dummyTensor(&.{128}, .bfloat16),
                .norm_query = dummyTensor(&.{128}, .bfloat16),
                .norm_conv = dummyTensor(&.{128}, .bfloat16),
                .conv_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
            },
        },
    };
    var ple_w: model_weights.LoadedQwen4Weights = .forTest(.oq4e);
    ple_w.final_mixer = oq_hc;
    ple_w.layers = &ple_layers;
    ple_w.mtp = null;
    ple_w.lm_head = bf_lin;
    ple_w.lm_head_q2 = null;

    const ple_rt_warm0 = runtimeCompileCount(ctx.dev);
    const ple_warmed = try warmModelFixedFcPipelines(ctx.dev, &ple_fc_cache, cfg, &ple_w, null);
    const ple_rt_warm1 = runtimeCompileCount(ctx.dev);
    // 2 GDN norm-gate BF16 + 4 PLE shapes * Q8G64_KERNEL_ROWS.len
    try testing.expectEqual(@as(usize, 2 + ple_shapes.len * turbonax_nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS.len), ple_warmed);
    if (served_aot.enabled) try testing.expectEqual(ple_rt_warm0, ple_rt_warm1);

    const ple_count_after_warm = ple_fc_cache.count();
    const ple_late0 = fc_dispatch.lateFcSpecializations();
    const ple_rt0 = runtimeCompileCount(ctx.dev);
    var ple_cases_checked: usize = 0;

    for (ple_shapes) |sh| {
        try arena.reset();
        const pwq = try arena.allocTensor(&.{ sh.n, @divExact(sh.k, 4) }, .uint32);
        const psc = try arena.allocTensor(&.{ sh.n, @divExact(sh.k, 64) }, .bfloat16);
        const pbi = try arena.allocTensor(&.{ sh.n, @divExact(sh.k, 64) }, .bfloat16);
        const x_buf = try arena.allocTensor(&.{ 16, sh.k }, .bfloat16);
        const y_rt_buf = try arena.allocTensor(&.{ 16, sh.n }, .bfloat16);
        const y_fc_buf = try arena.allocTensor(&.{ 16, sh.n }, .bfloat16);
        fill.u32Slice(&seed, pwq);
        fill.bfSlice(&seed, psc);
        fill.bfSlice(&seed, pbi);

        const n_u: usize = @intCast(sh.n);
        const k_u: usize = @intCast(sh.k);
        const half_k: usize = k_u / 2;
        // Mirror each weight row's second half from its first half so canceling rows
        // (x[r, k/2..k] == -x[r, 0..k/2]) have exact dot product 0 for every output,
        // making the output sensitive purely to K-reduction order between FC and runtime.
        const wq_row_words: usize = k_u / 4;
        const half_wq_words: usize = wq_row_words / 2;
        const grp_row: usize = k_u / 64;
        const half_grp: usize = grp_row / 2;
        const pwq_s = pwq.hostSlice(u32).?;
        const psc_s = psc.hostSlice(u16).?;
        const pbi_s = pbi.hostSlice(u16).?;
        for (0..n_u) |r| {
            const wbase = r * wq_row_words;
            @memcpy(pwq_s[wbase + half_wq_words .. wbase + wq_row_words], pwq_s[wbase .. wbase + half_wq_words]);
            const gbase = r * grp_row;
            @memcpy(psc_s[gbase + half_grp .. gbase + grp_row], psc_s[gbase .. gbase + half_grp]);
            @memcpy(pbi_s[gbase + half_grp .. gbase + grp_row], pbi_s[gbase .. gbase + half_grp]);
        }

        var m_rows: u32 = 1;
        while (m_rows <= 16) : (m_rows += 1) {
            const mi: i32 = @intCast(m_rows);
            // At M=1 run both a random row (pass 0) and a canceling-sums row (pass 1).
            // At M=2..16 run one pass with rows 0..M-2 random and row M-1 canceling-sums.
            const n_passes: u32 = if (m_rows == 1) 2 else 1;
            var pass: u32 = 0;
            while (pass < n_passes) : (pass += 1) {
                var xv = try qs.Tensor.initContiguous(x_buf.mtlBuf(), x_buf.byteOffset(), x_buf.hostPtr(), &.{ mi, sh.k }, .bfloat16);
                xv.owner = x_buf.owner;
                var y_rt = try qs.Tensor.initContiguous(y_rt_buf.mtlBuf(), y_rt_buf.byteOffset(), y_rt_buf.hostPtr(), &.{ mi, sh.n }, .bfloat16);
                y_rt.owner = y_rt_buf.owner;
                var y_fc = try qs.Tensor.initContiguous(y_fc_buf.mtlBuf(), y_fc_buf.byteOffset(), y_fc_buf.hostPtr(), &.{ mi, sh.n }, .bfloat16);
                y_fc.owner = y_fc_buf.owner;

                fill.bfSlice(&seed, xv);
                if (m_rows >= 2 or pass == 1) {
                    const cancel_row: usize = @intCast(m_rows - 1);
                    const row_slice = xv.hostSlice(u16).?[cancel_row * k_u .. (cancel_row + 1) * k_u];
                    for (0..half_k) |j| {
                        row_slice[half_k + j] = row_slice[j] ^ 0x8000;
                    }
                }
                @memset(y_rt.hostSlice(u16).?, 0x7fc0);
                @memset(y_fc.hostSlice(u16).?, 0x7fc0);

                {
                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginComputeConcurrent();
                    _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_in = xv,
                        .w_q = pwq,
                        .scales = psc,
                        .biases = pbi,
                        .y_out = y_rt,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginComputeConcurrent();
                    _ = try fc_dispatch.encodeQ8G64(ctx.dev, fc_dispatch.FcCache.prewarmed(&ple_fc_cache), &enc, .{
                        .x_in = xv,
                        .w_q = pwq,
                        .scales = psc,
                        .biases = pbi,
                        .y_out = y_fc,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try testing.expectEqualSlices(u16, y_rt.hostSlice(u16).?, y_fc.hostSlice(u16).?);
                ple_cases_checked += 1;
            }
        }
    }
    const ple_late1 = fc_dispatch.lateFcSpecializations();
    const ple_rt1 = runtimeCompileCount(ctx.dev);
    try testing.expectEqual(@as(usize, 4 * 17), ple_cases_checked);
    try testing.expectEqual(ple_late0, ple_late1);
    try testing.expectEqual(ple_count_after_warm, ple_fc_cache.count());
    if (served_aot.enabled) try testing.expectEqual(ple_rt0, ple_rt1);
    std.debug.print("[qwen4-267-ple-q8g64] 4 PLE shapes x M=1..16 (+M=1 canceling={d} passes): prewarm_late_fc={d} cache_delta={d} rt_jit={d} parity_0ulp=true\n", .{
        ple_cases_checked,
        ple_late1 - ple_late0,
        ple_fc_cache.count() - ple_count_after_warm,
        ple_rt1 -| ple_rt0,
    });
}

test "qwen4 #536: failed warmServedPipelines refuses open with ServedPipelinePrewarmFailed and valid max_concurrent=1 keeps rt_jit == 0" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const alloc = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var build_arena = std.heap.ArenaAllocator.init(alloc);
    defer build_arena.deinit();
    const ba = build_arena.allocator();
    const OQ_VOCAB: usize = 512;
    const PLE_BASE: u32 = 61;
    const hash = try qwen4.ple_hash.NgramHash.init(OQ_VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const pack = try oq4e_pack_layout.build(ba, .{
        .layers = 4,
        .vocab = OQ_VOCAB,
        .experts = 16,
        .ple_shards = 2,
        .ple_shard_rows = @divExact(hash.total_rows, 2),
        .ple_base = PLE_BASE,
    });
    var out_t: std.ArrayList(SynthTensor) = .empty;
    for (pack.tensors, 0..) |t, ti| {
        var elems: usize = 1;
        for (t.shape) |d| elems *= @intCast(d);
        const is_gate = std.mem.indexOf(u8, t.name, ".shared_expert_gate.") != null;
        var rng = std.Random.DefaultPrng.init(0x5360_0000 + ti);
        const r = rng.random();
        if (std.mem.eql(u8, t.dtype, "U32")) {
            const bytes = try ba.alloc(u8, elems * 4);
            r.bytes(bytes);
            try out_t.append(ba, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = bytes });
        } else if (std.mem.eql(u8, t.dtype, "I64")) {
            const v = try ba.alloc(i64, elems);
            const from: []const i64 = if (std.mem.endsWith(u8, t.name, "vocab_sizes"))
                &hash.vocab
            else if (std.mem.endsWith(u8, t.name, "offsets"))
                &hash.offsets
            else
                &hash.multipliers;
            @memcpy(v, from[0..v.len]);
            try out_t.append(ba, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
        } else {
            const v = try ba.alloc(u16, elems);
            const af = t.affine;
            for (v) |*e| e.* = qs.f32ToBf16(if (af) |q| blk: {
                if (is_gate) break :blk if (q.field == .scales) 1.0 / 1024.0 else 0.0;
                const k_f: f32 = @floatFromInt(t.shape[t.shape.len - 1] * q.group);
                const top: f32 = @floatFromInt((@as(u32, 1) << @intCast(q.bits)) - 1);
                const step = @sqrt(12.0 / k_f) / top;
                break :blk if (q.field == .scales) step else -step * top / 2.0;
            } else if (std.mem.endsWith(u8, t.name, "linear_attn.norm.weight"))
                1.0
            else if (std.mem.endsWith(u8, t.name, ".weight_scale"))
                0.5
            else if (std.mem.indexOf(u8, t.name, "norm") != null)
                0.0
            else
                r.floatNorm(f32) * 0.05);
            try out_t.append(ba, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
        }
    }
    const cf = try tmp.dir.createFile(io, "config.json", .{ .truncate = true });
    try cf.writeStreamingAll(io, pack.config_json);
    cf.close(io);
    try writeSynthSafetensors(ba, io, tmp.dir, "model.safetensors", out_t.items);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);

    const parsed_cfg = try config.parseConfigJson(alloc, pack.config_json);

    var fail_refusal: model_weights.Refusal = .{};
    // 1. Injected `warmServedPipelines` failure MUST refuse open with `error.ServedPipelinePrewarmFailed`
    //    and populate an actionable refusal (including macOS version + chip) + failed Verdict.
    {
        var ple_ng = hash;
        qwen4.served_capture.fail_warm_for_test = error.PipelineCompileFailed;
        defer qwen4.served_capture.fail_warm_for_test = null;

        const open_res = metal_executor.MetalExecutor.initWithOptions(
            alloc,
            model_dir,
            parsed_cfg,
            .oq4e,
            .auto,
            null,
            HINT8_SERVED_CTX,
            HINT8_SERVED_CHUNK,
            qwen4.route.DEFAULT_PREFILL_ROUTER,
            true,
            1,
            8 * 1024 * 1024 * 1024,
            &ple_ng,
            null,
            null,
            &fail_refusal,
        );
        if (open_res) |ex_ok| {
            var ex = ex_ok;
            ex.deinit();
            return error.TestUnexpectedResult;
        } else |err| {
            try testing.expectEqual(error.ServedPipelinePrewarmFailed, err);
        }
        try testing.expect(std.mem.indexOf(u8, fail_refusal.slice(), "served pipeline prewarm failed") != null);
        try testing.expect(std.mem.indexOf(u8, fail_refusal.slice(), "PipelineCompileFailed") != null);
        try testing.expect(std.mem.indexOf(u8, fail_refusal.slice(), "macOS ") != null);
        try testing.expect(std.mem.indexOf(u8, fail_refusal.slice(), "qpk install") != null);
        try testing.expect(std.mem.indexOf(u8, fail_refusal.slice(), "report this line") != null);
        const verdict = qwen4.vtable.verdictFromOpenError(error.ServedPipelinePrewarmFailed, &fail_refusal);
        try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, verdict.code);
        try testing.expectEqualStrings(fail_refusal.slice(), verdict.whySlice());
    }

    // 2. Valid single-stream open (`max_concurrent=1`) succeeds with `rt_jit == 0` and `late_fc == 0`.
    {
        var ple_ng = hash;
        var refusal: model_weights.Refusal = .{};
        var exec = try metal_executor.MetalExecutor.initWithOptions(
            alloc,
            model_dir,
            parsed_cfg,
            .oq4e,
            .auto,
            null,
            HINT8_SERVED_CTX,
            HINT8_SERVED_CHUNK,
            qwen4.route.DEFAULT_PREFILL_ROUTER,
            true,
            1,
            8 * 1024 * 1024 * 1024,
            &ple_ng,
            null,
            null,
            &refusal,
        );
        defer exec.deinit();
        try testing.expectEqual(@as(usize, 0), refusal.slice().len);
        if (exec.ctx.dev.info.name().len > 0) {
            try testing.expect(std.mem.indexOf(u8, fail_refusal.slice(), exec.ctx.dev.info.name()) != null);
        }
        try testing.expect(exec.fc_pipelines_prewarmed);

        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        var toks: [16]u32 = undefined;
        for (&toks, 0..) |*t, i| t.* = @intCast((i % 250) + 3);
        const late0 = fc_dispatch.lateFcSpecializations();
        const rt0 = runtimeCompileCount(exec.ctx.dev);
        _ = try exec.runForwardStep(0, &toks, .prefill, true, &ple_ng, &tel);
        _ = try exec.runForwardStep(0, &.{17}, .decode_batch, true, &ple_ng, &tel);
        const late1 = fc_dispatch.lateFcSpecializations();
        const rt1 = runtimeCompileCount(exec.ctx.dev);
        try testing.expectEqual(late0, late1);
        if (served_aot.enabled) try testing.expectEqual(rt0, rt1);
    }
}
