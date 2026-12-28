// SPDX-License-Identifier: Apache-2.0
//! Issue #70 GPU Parity & Reset Safety Tests:
//! 1. Fused `encodeDflash2DynConvRmsNorm` (`Dflash2DynConvRmsNormCore`) is 0-ULP bit-exact with
//!    unfused `turbonax_dflash2.encodeDynConvWithPso(stage=1)` + `qs.ops.rmsNorm(..., .mlx)`
//!    across every served `q_len` in `2..MAX_BLOCK_SIZE` (`H=2048, KS=4, GS=128`).
//! 2. Reset safety (`resetSlotStateImpl` skipped alt/logits memsets): dirty a slot, poison
//!    `gdn_states_alt`, `gdn_conv_states_alt`, and `logits_f32` with NaN, set `gdn_buf_idx = 1`
//!    on alternating layers, leave pending DFlash2 rows, call `rewindSlotState(0, 0)`, then run
//!    prefill + decode + one verify round + commit. Tokens, logits, and primary states must match
//!    a fresh executor bit-for-bit.

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");
const turbonax_dflash2 = @import("turbonax_dflash2");
const turbonax_quant = @import("turbonax_quant");
const slot_poison = @import("support/slot_state_poison.zig");

const fd = qwen4.routes.forward_dataflow;
const mw = qwen4.model_weights;
const df2 = qwen4.drafter_dflash2;

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| v.* = qs.f32ToBf16((r.float(f32) * 2.0 - 1.0) * scale);
}

test "qwen4 #70 GPU: fused Dflash2DynConvRmsNorm matches unfused stage-1 DynConv + rmsNorm 0-ULP" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    const rt_before = ctx.dev.runtimeCompileCount();

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const h: i32 = @intCast(turbonax_dflash2.graphs.SUPPORTED_HIDDEN);
    const ks: u32 = turbonax_dflash2.graphs.SUPPORTED_CONV_KS;
    const gs: u32 = turbonax_dflash2.graphs.SUPPORTED_CONV_GS;
    const g_cnt: i32 = @intCast(turbonax_dflash2.graphs.SUPPORTED_CONV_GROUPS);
    const eps: f32 = 1e-6;

    var q_len: u32 = 2;
    while (q_len <= df2.MAX_BLOCK_SIZE) : (q_len += 1) {
        try arena.reset();
        const m: i32 = @intCast(q_len);
        const x_in = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const res = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const base_w = try arena.allocTensor(&.{ @intCast(2 * ks), h }, .bfloat16);
        const dyn_flat = try arena.allocTensor(&.{ m, @intCast(2 * ks * @as(u32, @intCast(g_cnt))) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{h}, .bfloat16);

        fillBf16(x_in.hostSlice(u16).?, 0x7001_0000 + q_len, 0.5);
        fillBf16(res.hostSlice(u16).?, 0x7002_0000 + q_len, 0.7);
        fillBf16(base_w.hostSlice(u16).?, 0x7003_0000 + q_len, 0.3);
        fillBf16(dyn_flat.hostSlice(u16).?, 0x7004_0000 + q_len, 0.2);
        fillBf16(norm_w.hostSlice(u16).?, 0x7005_0000 + q_len, 1.0);

        const ref_res = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const ref_norm = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const fus_res = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const fus_norm = try arena.allocTensor(&.{ m, h }, .bfloat16);
        @memset(ref_res.hostSlice(u16).?, 0xDEAD);
        @memset(ref_norm.hostSlice(u16).?, 0xDEAD);
        @memset(fus_res.hostSlice(u16).?, 0xBEEF);
        @memset(fus_norm.hostSlice(u16).?, 0xBEEF);

        const conv_s1_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, try turbonax_dflash2.dynConvBundleFor(1, q_len));
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();

        // Unfused reference: turbonax_dflash2 stage-1 DynConv -> barrier -> qs.ops.rmsNorm(.mlx)
        try turbonax_dflash2.encodeDynConvWithPso(
            &enc,
            conv_s1_pso,
            .{ .l_len = q_len, .lb_len = q_len, .stage = 1 },
            x_in,
            dyn_flat,
            base_w,
            res,
            ref_res,
        );
        enc.memoryBarrierBuffers();
        try qs_ops.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, ref_res, norm_w, ref_norm, eps, .mlx);

        // Fused single-dispatch KGDAG: Dflash2DynConvRmsNormCore
        _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNorm(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .base_w = base_w,
            .dyn_flat = dyn_flat,
            .res = res,
            .norm_w = norm_w,
            .res_out = fus_res,
            .norm_out = fus_norm,
        }, .{
            .b_dim = 1,
            .lb_dim = q_len,
            .h_dim = @intCast(h),
            .ks_dim = ks,
            .gs_dim = gs,
            .eps = eps,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, ref_res.hostSlice(u16).?, fus_res.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, ref_norm.hostSlice(u16).?, fus_norm.hostSlice(u16).?);
    }
    if (qwen4.metal_executor.served_aot.enabled) {
        try std.testing.expectEqual(@as(u64, 0), ctx.dev.runtimeCompileCount() - rt_before);
    }
    std.debug.print("[issue70-dflash2] Dflash2DynConvRmsNormCore PASS (0-ULP across q_len=2..{d}, rt_jit={d})\n", .{
        df2.MAX_BLOCK_SIZE,
        ctx.dev.runtimeCompileCount() - rt_before,
    });
}

const RESET_VOCAB: usize = 512;
const RESET_CTX_WIN: u32 = 256;
const RESET_CHUNK: u32 = 32;
const RESET_DF2_WIN: u32 = 64;

fn viewTensor(t: qs.Tensor, byte_off: usize, dims: []const i32, dt: qs.DType) !qs.Tensor {
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + byte_off, t.hostPtr().? + byte_off, dims, dt);
    v.owner = t.owner;
    return v;
}

const SynthBuilder = struct {
    a: *qs.Arena,
    r: std.Random,

    fn bf16(self: SynthBuilder, dims: []const i32, center: f32, amp: f32) !qs.Tensor {
        const t = try self.a.allocTensor(dims, .bfloat16);
        for (t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(center + (self.r.float(f32) - 0.5) * 2.0 * amp);
        return t;
    }

    fn i8Rand(self: SynthBuilder, dims: []const i32) !qs.Tensor {
        const t = try self.a.allocTensor(dims, .int8);
        self.r.bytes(t.hostSlice(u8).?);
        return t;
    }

    fn f32Const(self: SynthBuilder, dims: []const i32, v: f32) !qs.Tensor {
        const t = try self.a.allocTensor(dims, .float32);
        @memset(t.hostSlice(f32).?, v);
        return t;
    }

    fn h8(self: SynthBuilder, n: i32, k: i32, scale: f32) !mw.LinearTensor {
        return .{ .hint8 = .{ .w_q = try self.i8Rand(&.{ n, k }), .w_s = try self.f32Const(&.{ @divExact(k, 256), n }, scale) } };
    }

    fn part(self: SynthBuilder, joined: mw.LinearTensor, first: usize, n: i32) !mw.LinearTensor {
        const w = joined.hint8;
        const k = w.w_q.shape[1];
        return .{ .hint8 = .{
            .w_q = try viewTensor(w.w_q, first * @as(usize, @intCast(k)), &.{ n, k }, .int8),
            .w_s = try self.f32Const(&.{ @divExact(k, 256), n }, w.w_s.hostSlice(f32).?[0]),
        } };
    }

    fn transposed(self: SynthBuilder, t: qs.Tensor) !qs.Tensor {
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

    fn hc(self: SynthBuilder, with_inject: bool) !mw.HcTensorBlock {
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

    fn gdn(self: SynthBuilder) !mw.GdnTensorBlock {
        const qkvz = try self.h8(12288, 2048, 0.0006);
        const ab = try self.bf16(&.{ 64, 2048 }, 0, 0.04);
        const a_log = try self.bf16(&.{32}, -2.0, 1.0);
        const a_log_f32 = try self.a.allocTensor(&.{32}, .float32);
        for (a_log_f32.hostSlice(f32).?, a_log.hostSlice(u16).?) |*f, b| f.* = qs.bf16ToF32(b);
        return .{
            .in_proj_qkv = try self.part(qkvz, 0, 8192),
            .in_proj_z = try self.part(qkvz, 8192, 4096),
            .in_proj_a = .{ .bf16 = try viewTensor(ab, 0, &.{ 32, 2048 }, .bfloat16) },
            .in_proj_b = .{ .bf16 = try viewTensor(ab, 32 * 2048 * 2, &.{ 32, 2048 }, .bfloat16) },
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

    fn full(self: SynthBuilder) !mw.FullAttnTensorBlock {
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

    fn moeHint4l(self: SynthBuilder, ctx: *qs.Context) !mw.MoeTensorBlock {
        const a = self.a;
        const router = try self.bf16(&.{ 2048, 256 }, 0, 0.15);
        const router_ek = try self.transposed(router);
        const sg = try self.bf16(&.{ 1, 2048 }, 0, 0.04);
        const router_q = try a.allocTensor(&.{ 256, 2048 }, .int8);
        const router_s = try a.allocTensor(&.{ 8, 256 }, .float32);
        const sg_rot = try a.allocTensor(&.{2048}, .float32);
        var s = try qwen4.routes.gpu_step.StepScope.begin(ctx, null);
        errdefer s.abort();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &s.enc, .{ .x = router_ek, .q = router_q, .s = router_s, .variant = .r1 });
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &s.enc, .{ .x = sg, .x_rot = try viewTensor(sg_rot, 0, &.{ 1, 2048 }, .float32) });
        _ = try s.commitAndWait();

        const gu_w = try a.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
        const gu_m = try a.allocTensor(&.{ 256, 1024, 8 }, .uint64);
        const dn_w = try a.allocTensor(&.{ 256, 2048, 256 }, .uint8);
        const dn_m = try a.allocTensor(&.{ 256, 2048, 2 }, .uint64);
        self.r.bytes(gu_w.hostSlice(u8).?);
        self.r.bytes(std.mem.sliceAsBytes(gu_m.hostSlice(u64).?));
        self.r.bytes(dn_w.hostSlice(u8).?);
        self.r.bytes(std.mem.sliceAsBytes(dn_m.hostSlice(u64).?));
        const gu = try self.h8(1024, 2048, 0.0006);
        return .{
            .router = .{ .bf16 = router },
            .router_ek = router_ek,
            .router_q = router_q,
            .router_s = router_s,
            .sg_rot_f32 = sg_rot,
            .experts = .{ .hint4l = .{
                .gu_w = gu_w,
                .gu_m = gu_m,
                .gu_s = try self.f32Const(&.{ 256, 8, 1024 }, 0.0015),
                .gu_s_enb = try self.f32Const(&.{ 256, 1024, 8 }, 0.0015),
                .gu_w_i8 = null,
                .dn_w = dn_w,
                .dn_m = dn_m,
                .dn_s = try self.f32Const(&.{ 256, 2, 2048 }, 0.0015),
                .dn_s_enb = try self.f32Const(&.{ 256, 2048, 2 }, 0.0015),
                .dn_w_i8 = null,
            } },
            .shared_gate = try self.part(gu, 0, 512),
            .shared_up = try self.part(gu, 512, 512),
            .shared_gate_up = gu,
            .shared_down = try self.h8(2048, 512, 0.0006),
            .shared_expert_gate = .{ .bf16 = sg },
        };
    }
};

const SynthExecutorOpts = struct {
    prefill_chunk: u32 = RESET_CHUNK,
    df2_win: u32 = RESET_DF2_WIN,
    ple_dir_path: ?[]const u8 = null,
    ple_emb_dim: u32 = 1024,
    ple_conv_kernel: u32 = 4,
};

fn buildSynthExecutor(alloc: std.mem.Allocator, seed: u64) !qwen4.metal_executor.MetalExecutor {
    return buildSynthExecutorOpts(alloc, seed, .{});
}

fn buildSynthExecutorOpts(
    alloc: std.mem.Allocator,
    seed: u64,
    opts: SynthExecutorOpts,
) !qwen4.metal_executor.MetalExecutor {
    var ctx = try qs.Context.init(alloc);
    errdefer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    var w_arena = try ctx.createArena(860 * 1024 * 1024);
    errdefer w_arena.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const m: SynthBuilder = .{ .a = &w_arena, .r = prng.random() };

    const has_ple = opts.ple_dir_path != null;
    const ple_emb_dim: u32 = if (has_ple) opts.ple_emb_dim else 0;
    const ple_conv_k: u32 = if (has_ple) opts.ple_conv_kernel else 0;

    const cfg: qwen4.config.Config = .{
        .vocab_size = RESET_VOCAB,
        .hidden_size = 2048,
        .num_hidden_layers = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .max_position_embeddings = RESET_CTX_WIN,
        .full_attention_interval = 4,
        .rms_norm_eps = 1e-6,
        .ngram_eos = 0,
        .hc_count = 4,
        .hc_lowrank = 256,
        .ple = .{
            .ngram_size = 3,
            .heads_per_ngram = 4,
            .ngram_vocab_size_base = 256,
            .divisible_by = 64,
            .split_parts = 1,
            .seed = 1337,
        },
        .has_ple = has_ple,
        .ple_layer_idx = if (has_ple) 1 else null,
        .ple_conv_kernel = if (has_ple) opts.ple_conv_kernel else 4,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .gdn_state_f32 = false,
        .qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 },
        .hint8 = .{ .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
    };

    const embed = try m.bf16(&.{ RESET_VOCAB, 2048 }, 0, 0.25);
    const lm_head = try m.h8(RESET_VOCAB, 2048, 0.008);
    const hc_attn = try m.hc(true);
    const hc_mlp = try m.hc(true);
    const mixer = try m.hc(false);
    const gdn_blk = try m.gdn();
    const full_blk = try m.full();
    const moe_blk = try m.moeHint4l(&ctx);
    const q_scale = try m.bf16(&.{1}, 1.0 / 128.0, 0);
    const k_scale = try m.bf16(&.{1}, 1.0 / @sqrt(128.0), 0);

    const ple_layer: ?mw.PleLayerTensors = if (has_ple) blk_ple: {
        const k_dim: i32 = @intCast(ple_emb_dim);
        break :blk_ple .{
            .key_proj = try m.h8(8192, k_dim, 0.002),
            .value_proj = try m.h8(2048, k_dim, 0.002),
            .norm_key = try m.bf16(&.{8192}, 1.0, 0.1),
            .norm_query = try m.bf16(&.{8192}, 1.0, 0.1),
            .norm_conv = try m.bf16(&.{8192}, 1.0, 0.1),
            .conv_w = try m.bf16(&.{ 8192, @intCast(ple_conv_k) }, 0, 0.15),
        };
    } else null;

    var ple_disk_opt: ?*qwen4.ple_storage.PleDiskTable = null;
    errdefer if (ple_disk_opt) |pd| pd.destroy();
    var ple_prefetch_buf: []u16 = &.{};
    errdefer if (ple_prefetch_buf.len > 0) alloc.free(ple_prefetch_buf);
    var ple_table_bytes: u64 = 0;
    var ple_format: qwen4.metal_weights.WrappedPleFormat = .bf16;
    var ple_row_bytes: u64 = 0;
    if (opts.ple_dir_path) |pdir| {
        var idx = try qwen4.checkpoint_loader.indexCheckpointDir(alloc, pdir);
        defer idx.deinit();
        const pd = try qwen4.ple_storage.PleDiskTable.createWithCacheBytes(alloc, &idx, "model.layers.1", null, 2 * 1024 * 1024);
        ple_disk_opt = pd;
        ple_table_bytes = pd.total_rows * pd.row_bytes;
        ple_format = pd.format;
        ple_row_bytes = pd.row_bytes;
        ple_prefetch_buf = try alloc.alloc(u16, @as(usize, opts.prefill_chunk) * @as(usize, ple_emb_dim));
    }

    const layers = try alloc.alloc(mw.LayerTensors, 4);
    errdefer alloc.free(layers);
    layers[0] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_blk }, .moe = moe_blk };
    layers[1] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_blk }, .moe = moe_blk, .ple = ple_layer };
    layers[2] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_blk }, .moe = moe_blk };
    layers[3] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .full = full_blk }, .moe = moe_blk };

    const weights: mw.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = embed },
        .lm_head = lm_head,
        .final_mixer = mixer,
        .layers = layers,
        .ple_table = null,
        .ple_has_table = has_ple,
        .ple_table_bytes = ple_table_bytes,
        .ple_format = ple_format,
        .ple_row_bytes = ple_row_bytes,
        .gdn_q_scale_bf16 = q_scale,
        .gdn_k_scale_bf16 = k_scale,
    };

    var df2_cfg: df2.DFlash2Config = .{
        .hidden_size = 2048,
        .vocab_size = RESET_VOCAB,
        .num_hidden_layers = 1,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 128,
        .intermediate_size = 256,
        .sliding_window = opts.df2_win,
        .block_size = 8,
        .mask_token_id = 0,
        .num_target_layers = 2,
        .conv_kernel_size = 2,
        .conv_group_size = 16,
    };
    df2_cfg.target_layer_ids = @splat(0);
    df2_cfg.target_layer_ids[0] = 0;
    df2_cfg.target_layer_ids[1] = 2;

    const df2_ln = try m.bf16(&.{2048}, 1.0, 0.1);
    const df2_qk_n = try m.bf16(&.{128}, 1.0, 0.1);
    const df2_cbase = try m.bf16(&.{ 2, 2, 2048 }, 0, 0.1);
    const df2_cproj = try m.bf16(&.{ 512, 2048 }, 0, 0.05); // 2 * conv_kernel_size * (2048 / conv_group_size), as the loader demands
    const df2_layers = try alloc.alloc(df2.DFlash2LayerWeights, 1);
    df2_layers[0] = .{
        .input_layernorm = df2_ln,
        .post_attention_layernorm = df2_ln,
        .qkv_proj = .{ .bf16 = try m.bf16(&.{ 2560, 2048 }, 0, 0.04) },
        .kv_proj = .{ .bf16 = try m.bf16(&.{ 512, 2048 }, 0, 0.04) },
        .o_proj = .{ .bf16 = try m.bf16(&.{ 2048, 2048 }, 0, 0.04) },
        .q_norm = df2_qk_n,
        .k_norm = df2_qk_n,
        .attention_conv = .{ .base_kernel = df2_cbase, .kernel_projection = .{ .bf16 = df2_cproj } },
        .gate_up_proj = .{ .bf16 = try m.bf16(&.{ 512, 2048 }, 0, 0.04) },
        .mlp_down = .{ .bf16 = try m.bf16(&.{ 2048, 256 }, 0, 0.04) },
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

    const fast_caps = fd.FastWeightCaps.fromWeights(&weights, true);
    const base_scratch = fd.computeExecutorScratchBytesWithCaps(
        cfg,
        .hint8,
        RESET_CTX_WIN,
        opts.prefill_chunk,
        qwen4.metal_executor.MAX_STEP_TOKENS,
        32,
        16,
        128,
        512,
        ple_emb_dim,
        ple_conv_k,
        false,
        0,
        fast_caps,
    );
    const df2_scratch = df2.maxDraftScratchBytes(df2_cfg, .of(&df2_w), cfg.vocab_size) + 32 * 1024 * 1024;
    var state_arena = try ctx.createArena(128 * 1024 * 1024);
    const scratch_arena = try ctx.createArena(@intCast(@max(base_scratch, df2_scratch)));

    const slot_states = try alloc.alloc(fd.SlotDataflowState, 1);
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
    kvk[0] = try state_arena.allocTensor(&.{ 1, 2, @intCast(RESET_CTX_WIN), 256 }, .bfloat16);
    kvv[0] = try state_arena.allocTensor(&.{ 1, 2, @intCast(RESET_CTX_WIN), 256 }, .bfloat16);
    qkp[0] = try state_arena.allocTensor(&.{ @intCast(RESET_CTX_WIN / 4), 128 }, .bfloat16);
    qkt[0] = try state_arena.allocTensor(&.{ 4, 128 }, .bfloat16);
    qtl[0] = 0;
    qnb[0] = 0;
    ck[0] = try state_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16);
    cv[0] = try state_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16);
    ckr[0] = try state_arena.allocTensor(&.{ 8, 128 }, .bfloat16);

    const ple_conv_state: ?qs.Tensor = if (has_ple) blk_pcs: {
        const ple_state_len: i32 = @intCast(@max((ple_conv_k -| 1) * @max(cfg.ple.ngram_size, 1), 1));
        const pcs = try state_arena.allocTensor(&.{ 1, ple_state_len, 8192 }, .bfloat16);
        @memset(pcs.hostSlice(u16).?, 0);
        break :blk_pcs pcs;
    } else null;

    const logits_t = try state_arena.allocTensor(&.{ qwen4.metal_executor.MAX_STEP_TOKENS, RESET_VOCAB }, .float32);
    @memset(logits_t.hostSlice(f32).?, 0.0);
    const vh_stream = try state_arena.allocTensor(&.{ 8, 8192 }, .bfloat16);
    var vc_df2_taps: [qwen4.spec_decode.MAX_DFLASH2_TAPS]qs.Tensor = undefined;
    for (0..df2_cfg.num_target_layers) |ti| {
        vc_df2_taps[ti] = try state_arena.allocTensor(&.{ 8, 2048 }, .bfloat16);
    }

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
        .ple_conv_state = ple_conv_state,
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
    };

    const df2_slots = try alloc.alloc(df2.DFlash2SlotState, 1);
    const k_rings = try alloc.alloc(qs.Tensor, 1);
    const v_rings = try alloc.alloc(qs.Tensor, 1);
    const pf_taps = try alloc.alloc(qs.Tensor, df2_cfg.num_target_layers);
    k_rings[0] = try state_arena.allocTensor(&.{ 2, @intCast(opts.df2_win), 128 }, .bfloat16);
    v_rings[0] = try state_arena.allocTensor(&.{ 2, @intCast(opts.df2_win), 128 }, .bfloat16);
    for (0..df2_cfg.num_target_layers) |ti| {
        pf_taps[ti] = try state_arena.allocTensor(&.{ @intCast(opts.df2_win), 2048 }, .bfloat16);
    }
    df2_slots[0] = .{
        .k_rings = k_rings,
        .v_rings = v_rings,
        .prefill_taps = pf_taps,
        .ring_cap = opts.df2_win,
        .sliding_window = opts.df2_win,
    };

    try std.testing.expect(fd.verifyReady(.hint8, cfg, &weights, @divExact(RESET_CTX_WIN, 4)) == .ready);

    return .{
        .allocator = alloc,
        .cfg = cfg,
        .active_route = .hint8,
        .context_window = RESET_CTX_WIN,
        .prefill_chunk = opts.prefill_chunk,
        .max_concurrent = 1,
        .ctx = ctx,
        .memory = try .init(16384, true),
        .weights_arena = w_arena,
        .ple_arena = null,
        .ple_mode = .cached,
        .ple_disk = ple_disk_opt,
        .ple_prefetch_buf = ple_prefetch_buf,
        .ple_emb_dim = ple_emb_dim,
        .ple_table_bytes = ple_table_bytes,
        .state_arena = state_arena,
        .scratch_arena = scratch_arena,
        .weights = weights,
        .slot_states = slot_states,
        .dflash2 = df2_w,
        .dflash2_slots = df2_slots,
        .dflash2_layer_shift = 0,
        .last_runtime_compile_count = ctx.dev.runtimeCompileCount(),
        .verify_ready = true,
    };
}

fn argmaxF32(logits: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

const ResetRunCapture = struct {
    tokens: [7]u32,
    prefill_logits: [RESET_VOCAB]f32,
    decode1_logits: [RESET_VOCAB]f32,
    verify_logits: [4][RESET_VOCAB]f32,
    decode2_logits: [RESET_VOCAB]f32,
    state: slot_poison.PrimaryStateSnapshot,

    fn deinit(self: *ResetRunCapture) void {
        self.state.deinit();
    }
};

fn runPrefillDecodeVerifyWorkload(
    alloc: std.mem.Allocator,
    exec: *qwen4.metal_executor.MetalExecutor,
) !ResetRunCapture {
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    const prompt = [_]u32{ 11, 29, 47, 83, 101, 137, 173, 211, 251, 307, 353, 409 };
    var out: ResetRunCapture = .{
        .tokens = undefined,
        .prefill_logits = undefined,
        .decode1_logits = undefined,
        .verify_logits = undefined,
        .decode2_logits = undefined,
        .state = undefined,
    };

    // 1. Prefill (Phase 1A + Phase 1B, leaves DFlash2 deferred taps pending).
    _ = try exec.runForwardStep(0, &prompt, .prefill, true, null, &tel);
    const p_row = @as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..RESET_VOCAB];
    @memcpy(&out.prefill_logits, p_row);
    const tok0 = argmaxF32(&out.prefill_logits);
    out.tokens[0] = tok0;

    // 2. Decode step (flushes deferred DFlash2 append + flips GDN ping-pong buffers).
    _ = try exec.runForwardStep(0, &.{tok0}, .decode_batch, true, null, &tel);
    const d1_row = @as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..RESET_VOCAB];
    @memcpy(&out.decode1_logits, d1_row);
    const tok1 = argmaxF32(&out.decode1_logits);
    out.tokens[1] = tok1;

    // 3. One verify round (4-token linear chain) + partial-accept commit (`accepted = 1`, `k_commit = 2`)
    //    exercising GDN replay ping-pong write + KV/QSA copy + DFlash2 context append.
    const rv: u32 = @intCast(RESET_VOCAB);
    const draft_toks = [_]u32{ (tok1 + 7) % rv, (tok1 + 23) % rv, (tok1 + 59) % rv };
    const tree = try qwen4.spec_tree.SpecTree.fromLinearChain(tok1, &draft_toks);
    var out_v_ptrs: [4]?[]const f32 = @splat(null);
    _ = try exec.verifySpeculativeTreeLogits(0, &tree, &out_v_ptrs, null, &tel);

    for (0..4) |vi| {
        const vr = out_v_ptrs[vi].?;
        @memcpy(&out.verify_logits[vi], vr[0..RESET_VOCAB]);
        out.tokens[2 + vi] = argmaxF32(&out.verify_logits[vi]);
    }

    const commit_toks = [_]u32{ tok1, draft_toks[0] };
    try exec.commitSpeculativeRound(0, 1, &commit_toks, null, &tel);

    // 4. Post-commit decode step reading the post-replay active ping-pong side.
    const next_tok = out.tokens[3];
    _ = try exec.runForwardStep(0, &.{next_tok}, .decode_batch, true, null, &tel);
    const d2_row = @as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..RESET_VOCAB];
    @memcpy(&out.decode2_logits, d2_row);
    out.tokens[6] = argmaxF32(&out.decode2_logits);

    out.state = try slot_poison.PrimaryStateSnapshot.capture(alloc, &exec.slot_states[0], &exec.dflash2_slots[0]);
    return out;
}

test "qwen4 #70 GPU: NaN-poisoned alt/logits + pending DFlash2 rewindSlotState(0) matches fresh executor bit-for-bit" {
    const alloc = std.testing.allocator;
    const SEED: u64 = 0x70B3_0001;

    // 1. Fresh executor baseline.
    var fresh_cap = blk: {
        var exec_fresh = try buildSynthExecutor(alloc, SEED);
        defer exec_fresh.deinit();
        break :blk try runPrefillDecodeVerifyWorkload(alloc, &exec_fresh);
    };
    defer fresh_cap.deinit();

    // 2. Reused executor: run a prior request, poison alt/logits with NaN, set gdn_buf_idx = 1 on
    //    alternating layers, leave pending DFlash2 rows, rewindSlotState(0, 0), and run the exact
    //    same workload.
    var reused_cap = blk: {
        var exec_reused = try buildSynthExecutor(alloc, SEED);
        defer exec_reused.deinit();

        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        const prior_prompt = [_]u32{ 5, 17, 33, 65, 129, 257, 389, 501 };
        _ = try exec_reused.runForwardStep(0, &prior_prompt, .prefill, true, null, &tel);
        _ = try exec_reused.runForwardStep(0, &.{42}, .decode_batch, true, null, &tel);

        slot_poison.poisonUnreadBeforeRewind(&exec_reused.slot_states[0], &exec_reused.dflash2_slots[0]);
        try std.testing.expectEqual(@as(u1, 1), exec_reused.slot_states[0].gdn_buf_idx[0]);
        try std.testing.expectEqual(@as(u1, 0), exec_reused.slot_states[0].gdn_buf_idx[1]);
        try std.testing.expectEqual(@as(u1, 1), exec_reused.slot_states[0].gdn_buf_idx[2]);
        try std.testing.expect(exec_reused.dflash2_slots[0].pending_append_rows > 0);

        try exec_reused.rewindSlotState(0, 0);

        // Verify skipped-memset invariant: primary buffers and cursors reset, while alt/logits
        // remain NaN-poisoned so any unintended read immediately contaminates outputs.
        try std.testing.expectEqual(@as(u32, 0), exec_reused.slot_states[0].kv_pos);
        try std.testing.expectEqual(@as(u32, 0), exec_reused.dflash2_slots[0].pending_append_rows);
        for (0..3) |gi| try std.testing.expectEqual(@as(u1, 0), exec_reused.slot_states[0].gdn_buf_idx[gi]);
        try std.testing.expectEqual(slot_poison.BF16_QNAN, exec_reused.slot_states[0].gdn_states_alt.?[0].raw.hostSlice(u16).?[0]);
        try std.testing.expect(std.math.isNan(exec_reused.slot_states[0].logits_f32.hostSlice(f32).?[0]));

        break :blk try runPrefillDecodeVerifyWorkload(alloc, &exec_reused);
    };
    defer reused_cap.deinit();

    // 3. Bit-for-bit equality on tokens, every logits row, and every primary + DFlash2 state buffer.
    try std.testing.expectEqualSlices(u32, &fresh_cap.tokens, &reused_cap.tokens);
    try slot_poison.expectLogitsRowBitEqual(&fresh_cap.prefill_logits, &reused_cap.prefill_logits);
    try slot_poison.expectLogitsRowBitEqual(&fresh_cap.decode1_logits, &reused_cap.decode1_logits);
    for (0..4) |vi| {
        try slot_poison.expectLogitsRowBitEqual(&fresh_cap.verify_logits[vi], &reused_cap.verify_logits[vi]);
    }
    try slot_poison.expectLogitsRowBitEqual(&fresh_cap.decode2_logits, &reused_cap.decode2_logits);
    try fresh_cap.state.expectBitEqual(&reused_cap.state);

    std.debug.print("[issue70-reset] NaN-poisoned rewindSlotState(0) PASS (bit-exact vs fresh executor; kv_pos={d}, df2_ctx={d})\n", .{
        reused_cap.state.kv_pos,
        reused_cap.state.df2_ctx_len,
    });
}

fn writeSinglePleSafetensors(
    alloc: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    rows: usize,
    head_dim: usize,
    seed: u64,
) ![:0]u8 {
    const ple_u16 = try alloc.alloc(u16, rows * head_dim);
    defer alloc.free(ple_u16);
    fillBf16(ple_u16, seed, 0.35);
    const data_bytes = std.mem.sliceAsBytes(ple_u16);

    const hdr = try std.fmt.allocPrint(
        alloc,
        "{{\"model.layers.1.ple.ple_embedding.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ rows, head_dim, data_bytes.len },
    );
    defer alloc.free(hdr);

    const total = 8 + hdr.len + data_bytes.len;
    const buf = try alloc.alloc(u8, total);
    defer alloc.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    @memcpy(buf[8 + hdr.len ..], data_bytes);

    const f = try dir.createFile(io, "model.safetensors", .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, buf);
    return try dir.realPathFileAlloc(io, ".", alloc);
}

const Df2LogicalCtxCapture = struct {
    alloc: std.mem.Allocator,
    ctx_len: u32,
    base_pos: u32,
    k_logical: []u16, // [Hkv, ctx_len, D] ordered logically from oldest (`base_pos`) to newest
    v_logical: []u16,

    fn capture(alloc: std.mem.Allocator, ds: *const df2.DFlash2SlotState) !Df2LogicalCtxCapture {
        const hkv: usize = @intCast(ds.k_rings[0].shape[0]);
        const ring_cap: usize = ds.ring_cap;
        const d: usize = @intCast(ds.k_rings[0].shape[2]);
        const n: usize = ds.ctx_len;
        const k_out = try alloc.alloc(u16, hkv * n * d);
        errdefer alloc.free(k_out);
        const v_out = try alloc.alloc(u16, hkv * n * d);
        errdefer alloc.free(v_out);
        const k_src = ds.k_rings[0].hostSlice(u16).?;
        const v_src = ds.v_rings[0].hostSlice(u16).?;
        for (0..hkv) |hi| {
            for (0..n) |i| {
                const phys = (@as(usize, ds.head) + i) % ring_cap;
                const src_off = (hi * ring_cap + phys) * d;
                const dst_off = (hi * n + i) * d;
                @memcpy(k_out[dst_off .. dst_off + d], k_src[src_off .. src_off + d]);
                @memcpy(v_out[dst_off .. dst_off + d], v_src[src_off .. src_off + d]);
            }
        }
        return .{
            .alloc = alloc,
            .ctx_len = ds.ctx_len,
            .base_pos = ds.base_pos,
            .k_logical = k_out,
            .v_logical = v_out,
        };
    }

    fn deinit(self: *Df2LogicalCtxCapture) void {
        self.alloc.free(self.k_logical);
        self.alloc.free(self.v_logical);
    }

    fn expectBitEqual(self: *const Df2LogicalCtxCapture, other: *const Df2LogicalCtxCapture) !void {
        try std.testing.expectEqual(self.ctx_len, other.ctx_len);
        try std.testing.expectEqual(self.base_pos, other.base_pos);
        try std.testing.expectEqualSlices(u16, self.k_logical, other.k_logical);
        try std.testing.expectEqualSlices(u16, self.v_logical, other.v_logical);
    }

    /// The rows of absolute positions `first..last` (exclusive) must have the same bits in both.
    fn expectRowsBitEqual(self: *const Df2LogicalCtxCapture, other: *const Df2LogicalCtxCapture, first: u32, last: u32) !void {
        const d = 128;
        for (0..2) |head| {
            for (first..last) |pos| {
                const a = (head * self.ctx_len + pos - self.base_pos) * d;
                const b = (head * other.ctx_len + pos - other.base_pos) * d;
                try std.testing.expectEqualSlices(u16, self.k_logical[a..][0..d], other.k_logical[b..][0..d]);
                try std.testing.expectEqualSlices(u16, self.v_logical[a..][0..d], other.v_logical[b..][0..d]);
            }
        }
    }
};

/// Resets the ring of slot 0 and appends `rows` (`[len, 2048]` bf16 per target layer, from position 0) in batches.
fn appendInBatches(exec: *qwen4.metal_executor.MetalExecutor, rows: [2][]const u16, batches: []const u32) !void {
    const ds = &exec.dflash2_slots[0];
    ds.reset();
    var first: u32 = 0;
    for (batches) |n| {
        for (rows, 0..) |r, i| @memcpy(ds.prefill_taps[i].hostSlice(u16).?[0 .. n * 2048], r[first * 2048 ..][0 .. n * 2048]);
        try exec.scratch_arena.reset();
        const pos = try exec.scratch_arena.allocTensor(&.{2}, .int32);
        pos.hostSlice(i32).?[0..2].* = .{ @intCast(first), @intCast(n) };
        var sc = df2.ScratchCursor.fromArena(&exec.scratch_arena);
        var s = try qwen4.routes.gpu_step.StepScope.begin(&exec.ctx, null);
        errdefer s.abort();
        const plan = try df2.encodeAppendContext(exec.ctx.dev, exec.fcCache(), &s.enc, &sc, pos, &exec.dflash2.?, ds, ds.prefill_taps, n);
        _ = try s.commitAndWait();
        ds.commitAppendPlan(plan);
        first += n;
    }
}

test "qwen4 #208 GPU: multi-chunk cached-PLE + DFlash2 lookahead vs plain prefill 0-ULP parity (1A/1B split + 1-token tail)" {
    // With the second seed, appending with other row counts changes many ring values.
    for ([_]u64{ 0x208_F003, 0x208_F005 }) |seed| try checkChunkedPrefill(seed);
}

fn checkChunkedPrefill(seed: u64) !void {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const CHUNK: u32 = 8;
    const DF2_WIN: u32 = 24;
    const PLE_EMB_DIM: u32 = 1024;
    const PLE_HEAD_DIM: usize = 128;

    const nh = try qwen4.ple_hash.NgramHash.init(RESET_VOCAB, 3, 4, 256, 64, 1337, 0, 0);
    try std.testing.expectEqual(@as(u32, 8), nh.n_heads);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const ple_dir = try writeSinglePleSafetensors(alloc, io, tmp.dir, @intCast(nh.total_rows), PLE_HEAD_DIM, 0x208_0003);
    defer alloc.free(ple_dir);

    var exec = try buildSynthExecutorOpts(alloc, seed, .{
        .prefill_chunk = CHUNK,
        .df2_win = DF2_WIN,
        .ple_dir_path = ple_dir,
        .ple_emb_dim = PLE_EMB_DIM,
        .ple_conv_kernel = 4,
    });
    defer exec.deinit();
    try std.testing.expect(exec.usesCachedPle());
    try std.testing.expectEqual(qwen4.ple_storage.PleMode.cached, exec.ple_mode);
    try std.testing.expectEqual(DF2_WIN, exec.dflash2SlidingWindow());

    // Exercise BOTH within-window (`<= DF2_WIN=24`) and sliding-window-trimmed (`> DF2_WIN=24`) prompts,
    // each with BOTH a multi-token final chunk (`1A/1B` split) and a 1-token final chunk (`prefix_len == 0`).
    var prompt_buf: [36]u32 = undefined;
    for (&prompt_buf, 0..) |*tk, i| tk.* = @intCast((i * 29 + 13) % RESET_VOCAB);

    const cases = [_]struct {
        name: []const u8,
        len: usize,
        want_la_hits: u64,
        want_plain_full_hits: u64,
        expect_pending_after_penultimate: bool,
    }{
        .{
            .name = "in-window-multi-token-1A-1B",
            .len = 20, // chunks: 8, 8, 4 (1A=3, 1B=1) -> 3 prefetches (ch1, ch2_1a, ch2_1b)
            .want_la_hits = 3,
            .want_plain_full_hits = 3,
            .expect_pending_after_penultimate = true,
        },
        .{
            .name = "in-window-single-token-tail",
            .len = 17, // chunks: 8, 8, 1 -> 1 prefetch (ch1); ch1 skips 1-token tail!
            .want_la_hits = 1,
            .want_plain_full_hits = 2, // single-call full prompt runs 1A(16)=8+8 -> prefetches ch1 + 1B(1)
            .expect_pending_after_penultimate = false,
        },
        .{
            .name = "trimmed-multi-token-1A-1B",
            .len = 36, // chunks: 8, 8, 8, 8, 4 (> DF2_WIN=24) -> 5 prefetches (ch1, ch2, ch3, ch4_1a, ch4_1b)
            .want_la_hits = 5,
            .want_plain_full_hits = 5,
            .expect_pending_after_penultimate = true,
        },
        .{
            .name = "trimmed-single-token-tail",
            .len = 33, // chunks: 8, 8, 8, 8, 1 (> DF2_WIN=24) -> 3 prefetches (ch1, ch2, ch3); ch3 skips 1-token tail!
            .want_la_hits = 3,
            .want_plain_full_hits = 4, // single-call full prompt runs 1A(32)=8+8+8+8 -> prefetches ch1,ch2,ch3 + 1B(1)
            .expect_pending_after_penultimate = false,
        },
    };

    var tap_arena = std.heap.ArenaAllocator.init(alloc);
    defer tap_arena.deinit();
    for (cases) |c| {
        const prompt = prompt_buf[0..c.len];
        const expected_pending: u32 = @intCast(@min(c.len, DF2_WIN));
        const expected_first_pos: u32 = @intCast(c.len -| DF2_WIN);
        const expected_ctx_after_dec: u32 = @intCast(@min(c.len + 1, DF2_WIN));
        const expected_base_after_dec: u32 = @intCast((c.len + 1) -| DF2_WIN);
        const tap_elems: usize = @as(usize, expected_pending) * 2048;
        var tel: qwen4.call_telemetry.CallTelemetry = .{};

        // 1. Lookahead chunk-by-chunk path (passing plain unsplit next chunk, matching `engine_entry.zig`).
        exec.resetSlotState(0);
        const la_hits0 = exec.ple_prefetch_hits;
        {
            defer exec.discardPendingChunkPlePrefetch();
            var pos: usize = 0;
            while (pos < prompt.len) {
                const end = @min(pos + CHUNK, prompt.len);
                const is_last = (end == prompt.len);
                const rem_after_chunk = prompt.len - end;
                const next_end = @min(end + CHUNK, prompt.len);
                const lookahead: qwen4.metal_executor.MetalExecutor.ChunkPleLookahead = .{
                    .next_tokens = if (!is_last) prompt[end..next_end] else &.{},
                    .rem_after_chunk = rem_after_chunk,
                    .next_emit_logits = !is_last and (next_end == prompt.len),
                };
                _ = try exec.runForwardStepWithLookahead(0, prompt[pos..end], .prefill, is_last, lookahead, &nh, &tel);
                if (!is_last and next_end == prompt.len) {
                    try std.testing.expectEqual(c.expect_pending_after_penultimate, exec.pending_chunk_ple_prefetch != null);
                }
                pos = end;
            }
        }
        try std.testing.expectEqual(la_hits0 + c.want_la_hits, exec.ple_prefetch_hits);
        try std.testing.expect(exec.pending_chunk_ple_prefetch == null);
        try std.testing.expectEqual(expected_pending, exec.dflash2_slots[0].pending_append_rows);
        try std.testing.expectEqual(expected_first_pos, exec.dflash2_slots[0].pending_append_first_pos);
        try std.testing.expectEqual(@as(u32, 0), exec.dflash2_slots[0].ctx_len);

        var la_pf_logits: [RESET_VOCAB]u32 = undefined;
        @memcpy(&la_pf_logits, @as([*]const u32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..RESET_VOCAB]);
        const la_tap0 = try alloc.dupe(u16, exec.dflash2_slots[0].prefill_taps[0].hostSlice(u16).?[0..tap_elems]);
        defer alloc.free(la_tap0);
        const la_tap1 = try alloc.dupe(u16, exec.dflash2_slots[0].prefill_taps[1].hostSlice(u16).?[0..tap_elems]);
        defer alloc.free(la_tap1);

        // Flush deferred DFlash2 append via 1 decode step and capture decode logits + logical K/V ring rows.
        const dec_tok: u32 = argmaxF32(@as([*]const f32, @ptrCast(@alignCast(&la_pf_logits)))[0..RESET_VOCAB]);
        _ = try exec.runForwardStep(0, &.{dec_tok}, .decode_batch, true, &nh, &tel);
        var la_dec_logits: [RESET_VOCAB]u32 = undefined;
        @memcpy(&la_dec_logits, @as([*]const u32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..RESET_VOCAB]);
        var la_ctx = try Df2LogicalCtxCapture.capture(alloc, &exec.dflash2_slots[0]);
        defer la_ctx.deinit();
        try std.testing.expectEqual(expected_ctx_after_dec, la_ctx.ctx_len);
        try std.testing.expectEqual(expected_base_after_dec, la_ctx.base_pos);

        // 2. Plain single-call full-prompt path (`lookahead == null`): 0-ULP bit-exact on logits,
        //    DFlash2 `prefill_taps`, decode logits, and flushed DFlash2 K/V ring rows!
        exec.resetSlotState(0);
        const pf_hits0 = exec.ple_prefetch_hits;
        _ = try exec.runForwardStep(0, prompt, .prefill, true, &nh, &tel);
        try std.testing.expectEqual(pf_hits0 + c.want_plain_full_hits, exec.ple_prefetch_hits);
        try std.testing.expect(exec.pending_chunk_ple_prefetch == null);
        try std.testing.expectEqual(expected_pending, exec.dflash2_slots[0].pending_append_rows);
        try std.testing.expectEqual(expected_first_pos, exec.dflash2_slots[0].pending_append_first_pos);

        const full_pf_logits = @as([*]const u32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..RESET_VOCAB];
        try std.testing.expectEqualSlices(u32, &la_pf_logits, full_pf_logits);
        try std.testing.expectEqualSlices(u16, la_tap0, exec.dflash2_slots[0].prefill_taps[0].hostSlice(u16).?[0..tap_elems]);
        try std.testing.expectEqualSlices(u16, la_tap1, exec.dflash2_slots[0].prefill_taps[1].hostSlice(u16).?[0..tap_elems]);

        _ = try exec.runForwardStep(0, &.{dec_tok}, .decode_batch, true, &nh, &tel);
        const full_dec_logits = @as([*]const u32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..RESET_VOCAB];
        try std.testing.expectEqualSlices(u32, &la_dec_logits, full_dec_logits);
        var full_ctx = try Df2LogicalCtxCapture.capture(alloc, &exec.dflash2_slots[0]);
        defer full_ctx.deinit();
        try la_ctx.expectBitEqual(&full_ctx);

        // 3. Plain chunk-by-chunk path (`lookahead == null` on every chunk):
        //    - Always 0-ULP bit-exact on prefill logits and decode logits.
        //    - When `len <= DF2_WIN` (no mid-prefill overflow flush), 0-ULP bit-exact on `prefill_taps`
        //      and flushed K/V ring rows.
        //    - When `len > DF2_WIN`, verifies `deferredChunkDFlash2Policy` flushes into the ring
        //      instead of dropping live context rows: 24 rows, then 8, then the rest. Stock MLX picks
        //      its matmul kernel by row count, so these rows have other bits than one append of 24. A
        //      limit in steps cannot hold: where a sum almost cancels, 67 steps and another sign were
        //      seen. So the reference appends the same rows with the same row counts, and must match
        //      bit for bit.
        exec.resetSlotState(0);
        {
            var pos: usize = 0;
            while (pos < prompt.len) {
                const end = @min(pos + CHUNK, prompt.len);
                const is_last = (end == prompt.len);
                _ = try exec.runForwardStep(0, prompt[pos..end], .prefill, is_last, &nh, &tel);
                pos = end;
            }
        }
        try std.testing.expect(exec.pending_chunk_ple_prefetch == null);
        const plain_chunk_pf_logits = @as([*]const u32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..RESET_VOCAB];
        try std.testing.expectEqualSlices(u32, &la_pf_logits, plain_chunk_pf_logits);
        if (c.len <= DF2_WIN) {
            try std.testing.expectEqual(expected_pending, exec.dflash2_slots[0].pending_append_rows);
            try std.testing.expectEqualSlices(u16, la_tap0, exec.dflash2_slots[0].prefill_taps[0].hostSlice(u16).?[0..tap_elems]);
            try std.testing.expectEqualSlices(u16, la_tap1, exec.dflash2_slots[0].prefill_taps[1].hostSlice(u16).?[0..tap_elems]);
        }

        _ = try exec.runForwardStep(0, &.{dec_tok}, .decode_batch, true, &nh, &tel);
        const plain_chunk_dec_logits = @as([*]const u32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..RESET_VOCAB];
        try std.testing.expectEqualSlices(u32, &la_dec_logits, plain_chunk_dec_logits);
        var plain_chunk_ctx = try Df2LogicalCtxCapture.capture(alloc, &exec.dflash2_slots[0]);
        defer plain_chunk_ctx.deinit();
        if (c.len <= DF2_WIN) {
            try la_ctx.expectBitEqual(&plain_chunk_ctx);
        } else {
            const len: u32 = @intCast(c.len);
            try std.testing.expectEqual(la_ctx.ctx_len, plain_chunk_ctx.ctx_len);
            try std.testing.expectEqual(la_ctx.base_pos, plain_chunk_ctx.base_pos);

            // The target rows of the whole prompt: the first 24 from its first three chunks, the last 24 from above.
            exec.resetSlotState(0);
            for (0..DF2_WIN / CHUNK) |i| _ = try exec.runForwardStep(0, prompt[i * CHUNK ..][0..CHUNK], .prefill, false, &nh, &tel);
            try std.testing.expectEqual(DF2_WIN, exec.dflash2_slots[0].pending_append_rows);
            var rows: [2][]u16 = undefined;
            for (&rows, [_][]const u16{ la_tap0, la_tap1 }, 0..) |*r, last, i| {
                r.* = try tap_arena.allocator().alloc(u16, c.len * 2048);
                @memcpy(r.*[0 .. DF2_WIN * 2048], exec.dflash2_slots[0].prefill_taps[i].hostSlice(u16).?[0 .. DF2_WIN * 2048]);
                try std.testing.expectEqualSlices(u16, last[0 .. (2 * DF2_WIN - len) * 2048], r.*[(len - DF2_WIN) * 2048 .. DF2_WIN * 2048]);
                @memcpy(r.*[(len - DF2_WIN) * 2048 ..], last);
            }
            try appendInBatches(&exec, .{ rows[0], rows[1] }, &.{ DF2_WIN, CHUNK, len - DF2_WIN - CHUNK });
            var want = try Df2LogicalCtxCapture.capture(alloc, &exec.dflash2_slots[0]);
            defer want.deinit();
            try std.testing.expectEqual(len - DF2_WIN, want.base_pos);
            try plain_chunk_ctx.expectRowsBitEqual(&want, len + 1 - DF2_WIN, len);
            // The decode step appended the last row alone on both paths.
            try plain_chunk_ctx.expectRowsBitEqual(&la_ctx, len, len + 1);
        }

        std.debug.print("[issue208-lookahead] {s} (len={d}, chunk={d}, df2_win={d}) PASS: 0-ULP logits + DFlash2 context rows (la_hits={d})\n", .{
            c.name,
            c.len,
            CHUNK,
            DF2_WIN,
            c.want_la_hits,
        });
    }
}
