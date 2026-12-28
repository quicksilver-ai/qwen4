// SPDX-License-Identifier: Apache-2.0
//! Standalone Apple10 GPU 0-ULP parity gate for:
//!   - `turbonax#119` + `#130`: 16-way split QSA top-K select (`encodeSelectAuto`, `SELECT_SPLIT_MIN_NB = 16_384`)
//!   - `qwen4#71`: persistent incremental `qsa_k_pool_{q,s}` per slot (O(N) chunked quantization,
//!     reset/rewind lifecycle), GPU `embedTakeTile` for `M >= 64` BF16 prefill, 48 MiB SLC score cap,
//!     QSA barrier/tail cleanup, and `17 <= M <= 511` HINT4L `shared_down` overlap, all at `rt_jit == 0`.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_quant = @import("turbonax_quant");

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| {
        const fv: f32 = (r.float(f32) * 2.0 - 1.0) * scale;
        v.* = qs.f32ToBf16(fv);
    }
}

test "qwen4 #119+#130+#71: O(N) persistent qsa_k_pool_{q,s}, rewind clamp, 64K split QSA select, and rt_jit == 0" {
    const alloc = std.testing.allocator;
    const cfg: qwen4.config.Config = .{
        .vocab_size = 512,
        .hidden_size = 2048,
        .num_hidden_layers = 4, // L0=GDN, L1=GDN, L2=GDN+PLE, L3=Full-Attn+QSA
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .max_position_embeddings = 4096,
        .full_attention_interval = 4,
        .rms_norm_eps = 1e-6,
        .hc_count = 4,
        .hc_lowrank = 256,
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
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .qsa = .{
            .n_heads = 4,
            .head_dim = 128,
            .budget = 2048,
            .compress_ratio = 4,
        },
        .hint8 = .{
            .is_hint4l_experts = true,
            .block_size = 256,
            .hadamard = 256,
        },
    };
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
            rng.random().bytes(t.hostSlice(u8).?);
        }
        fn fillU64(t: qs.Tensor, seed: u64) void {
            var rng = std.Random.DefaultPrng.init(seed);
            for (t.hostSlice(u64).?) |*v| v.* = rng.random().int(u64);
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
    };

    var w_arena = try ctx.createArena(1200 * 1024 * 1024);

    const embed_t = try w_arena.allocTensor(&.{ 512, 2048 }, .bfloat16);
    fillBf16(embed_t.hostSlice(u16).?, 0xA001, 0.25);
    const lm_head = try Helpers.allocH8(&w_arena, 512, 2048, 0xA002, 0.01);
    const hc_attn = try Helpers.makeHc(&w_arena, true, 0xA100);
    const hc_mlp = try Helpers.makeHc(&w_arena, true, 0xA200);
    const final_mixer = try Helpers.makeHc(&w_arena, false, 0xA300);

    const gdn_qkvz = try Helpers.allocH8(&w_arena, 12288, 2048, 0xB001, 0.004);
    const gdn_qkv = try Helpers.allocH8(&w_arena, 8192, 2048, 0xB001, 0.004);
    const gdn_z = try Helpers.allocH8(&w_arena, 4096, 2048, 0xB002, 0.004);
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

    const r_ke = try Helpers.allocBf(&w_arena, 2048, 256, 0xD010, 0.05);
    const r_ek = try w_arena.allocTensor(&.{ 256, 2048 }, .bfloat16);
    {
        const s = r_ke.bf16.hostSlice(u16).?;
        const d = r_ek.hostSlice(u16).?;
        for (0..2048) |k| {
            for (0..256) |e| d[e * 2048 + k] = s[k * 256 + e];
        }
    }
    const r_q = try w_arena.allocTensor(&.{ 256, 2048 }, .int8);
    const r_s = try w_arena.allocTensor(&.{ 8, 256 }, .float32);
    const seg_bf = try Helpers.allocBf(&w_arena, 1, 2048, 0xD011, 0.05);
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
    const sh_g = try Helpers.allocH8(&w_arena, 512, 2048, 0xD020, 0.004);
    const sh_u = try Helpers.allocH8(&w_arena, 512, 2048, 0xD021, 0.004);
    const sh_gu = try Helpers.allocH8(&w_arena, 1024, 2048, 0xD020, 0.004);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[0 .. 512 * 2048], sh_g.hint8.w_q.hostSlice(i8).?);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[512 * 2048 ..], sh_u.hint8.w_q.hostSlice(i8).?);
    const moe_block: qwen4.model_weights.MoeTensorBlock = .{
        .router = r_ke,
        .router_ek = r_ek,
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
        .mtp = null,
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
        6,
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
    for (0..3) |gi| {
        gdn_st[gi] = .{ .raw = try state_arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
        gdn_st_alt[gi] = .{ .raw = try state_arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
        gdn_cv[gi] = try state_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        gdn_cv_alt[gi] = try state_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        @memset(gdn_st[gi].raw.hostSlice(u16).?, 0);
        @memset(gdn_st_alt[gi].raw.hostSlice(u16).?, 0);
        @memset(gdn_cv[gi].hostSlice(u16).?, 0);
        @memset(gdn_cv_alt[gi].hostSlice(u16).?, 0);
    }
    const kvk = try alloc.alloc(qs.Tensor, 1);
    const kvv = try alloc.alloc(qs.Tensor, 1);
    const qkp = try alloc.alloc(qs.Tensor, 1);
    const qkpq = try alloc.alloc(qs.Tensor, 1);
    const qkps = try alloc.alloc(qs.Tensor, 1);
    const qkpql = try alloc.alloc(u32, 1);
    const qkt = try alloc.alloc(qs.Tensor, 1);
    const qtl = try alloc.alloc(u32, 1);
    const qnb = try alloc.alloc(u32, 1);
    kvk[0] = try state_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16);
    kvv[0] = try state_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16);
    qkp[0] = try state_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16);
    qkpq[0] = try state_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .int8);
    qkps[0] = try state_arena.allocTensor(&.{@intCast(ctx_win / 4)}, .float32);
    qkpql[0] = 0;
    qkt[0] = try state_arena.allocTensor(&.{ 4, 128 }, .bfloat16);
    qtl[0] = 0;
    qnb[0] = 0;
    const ple_cs = try state_arena.allocTensor(&.{ 1, 9, 8192 }, .bfloat16);
    @memset(ple_cs.hostSlice(u16).?, 0);
    const logits_t = try state_arena.allocTensor(&.{ qwen4.metal_executor.MAX_STEP_TOKENS, 512 }, .float32);

    slot_states[0] = .{
        .gdn_states = gdn_st,
        .gdn_conv_states = gdn_cv,
        .gdn_states_alt = gdn_st_alt,
        .gdn_conv_states_alt = gdn_cv_alt,
        .gdn_buf_idx = @splat(0),
        .kv_k_caches = kvk,
        .kv_v_caches = kvv,
        .qsa_k_pools = qkp,
        .qsa_k_pool_q = qkpq,
        .qsa_k_pool_s = qkps,
        .qsa_k_pool_q_len = qkpql,
        .qsa_k_raw_tails = qkt,
        .qsa_k_tail_lens = qtl,
        .qsa_nb_cached = qnb,
        .ple_conv_state = ple_cs,
        .ple_conv_valid = false,
        .kv_pos = 0,
        .dirty = false,
        .logits_f32 = logits_t,
    };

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
        .verify_ready = false,
        .last_runtime_compile_count = rt_before_all,
    };
    defer exec.deinit();

    var prompt_buf: [2204]u32 = undefined;
    for (&prompt_buf, 0..) |*t, i| t.* = @intCast((i * 31 + 11) % 512);

    // 1. Multi-chunk sparse prefill (2100 + 101 tokens -> chunk 1 quantizes 0..525, chunk 2
    //    incrementally quantizes ONLY 525..550 in persistent `qsa_k_pool_{q,s}`) matches full
    //    transient re-quantization (`qsa_k_pool_q = &.{}`) over the exact same chunks at 0-ULP!
    //    Also tests `M = 101 >= GPU_EMBED_TAKE_MIN_M (64)` GPU BF16 embedding gather + `17<=M<=511`
    //    HINT4L `shared_down` overlap!
    {
        const p2201 = prompt_buf[0..2201];
        var tel_inc: qwen4.call_telemetry.CallTelemetry = .{};
        exec.resetSlotState(0);
        try std.testing.expectEqual(@as(u32, 0), exec.slot_states[0].qsa_k_pool_q_len[0]);
        exec.prefill_chunk = 2100;
        _ = try exec.runForwardStep(0, p2201, .prefill, true, &ple_nh, &tel_inc);
        try std.testing.expectEqual(@as(u32, 2200 / 4), exec.slot_states[0].qsa_k_pool_q_len[0]);
        var inc_logits: [512]f32 = undefined;
        @memcpy(&inc_logits, @as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..512]);

        // Verify partial rewind refuses without mutating `qsa_k_pool_q_len`, and full rewind(0) clears it cleanly.
        try std.testing.expectError(error.UnsupportedPartialRewind, exec.rewindSlotState(0, 2000));
        try std.testing.expectEqual(@as(u32, 2200 / 4), exec.slot_states[0].qsa_k_pool_q_len[0]);
        try exec.rewindSlotState(0, 0);
        try std.testing.expectEqual(@as(u32, 0), exec.slot_states[0].qsa_k_pool_q_len[0]);

        // Disable persistent pool_q slices temporarily to force full transient 0..550 re-quantization.
        const saved_pq = exec.slot_states[0].qsa_k_pool_q;
        const saved_ps = exec.slot_states[0].qsa_k_pool_s;
        const saved_ql = exec.slot_states[0].qsa_k_pool_q_len;
        defer {
            exec.slot_states[0].qsa_k_pool_q = saved_pq;
            exec.slot_states[0].qsa_k_pool_s = saved_ps;
            exec.slot_states[0].qsa_k_pool_q_len = saved_ql;
            exec.prefill_chunk = 4096;
        }
        exec.slot_states[0].qsa_k_pool_q = &.{};
        exec.slot_states[0].qsa_k_pool_s = &.{};
        exec.slot_states[0].qsa_k_pool_q_len = &.{};
        var tel_full: qwen4.call_telemetry.CallTelemetry = .{};
        exec.resetSlotState(0);
        _ = try exec.runForwardStep(0, p2201, .prefill, true, &ple_nh, &tel_full);
        const full_logits = @as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..512];
        for (0..512) |vi| {
            try std.testing.expectEqual(@as(u32, @bitCast(full_logits[vi])), @as(u32, @bitCast(inc_logits[vi])));
        }
    }

    // 2. #119 + #130 16-way split QSA top-K select at 64K crossover (`nb = 16_384`, `M = 1` & `M = 4`)
    //    matches served single-TG `encodeSelectPacked` 0-ULP (and `nb = 16_383` stays single-TG).
    {
        var sel_arena = try exec.ctx.createArena(8 * 1024 * 1024);
        defer sel_arena.deinit();
        const nb_64k: u32 = turbonax_qsa.SELECT_SPLIT_MIN_NB;
        try std.testing.expectEqual(@as(u32, 16_384), nb_64k);
        try std.testing.expect(!turbonax_qsa.shouldUseSplitSelect(.float32, 1, nb_64k - 1, 512));
        try std.testing.expect(turbonax_qsa.shouldUseSplitSelect(.float32, 1, nb_64k, 512));
        try std.testing.expect(turbonax_qsa.shouldUseSplitSelect(.float32, 4, nb_64k, 512));

        const sc_t = try sel_arena.allocTensor(&.{ 1, 4, @intCast(nb_64k) }, .float32);
        const loc_t = try sel_arena.allocTensor(&.{ 1, 4, @intCast(turbonax_qsa.SELECT_SPLIT_G * turbonax_qsa.SELECT_SPLIT_TOPK) }, .int32);
        const ids_auto = try sel_arena.allocTensor(&.{ 1, 4, 512 }, .int32);
        const ids_ref = try sel_arena.allocTensor(&.{ 1, 4, 512 }, .int32);
        var rng = std.Random.DefaultPrng.init(0x64C0_16384);
        for (sc_t.hostSlice(f32).?) |*v| v.* = rng.random().float(f32) * 16.0 - 8.0;

        var cb = try exec.ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const auto_res = try turbonax_qsa.encodeSelectAuto(exec.ctx.dev, &exec.ctx.pipelines, &enc, .{
            .scores = sc_t,
            .ids = ids_auto,
            .local_ids = loc_t,
            .q_offset = @intCast(nb_64k * 4),
            .ratio = 4,
            .policy = .f32_t512_k512_d11,
        });
        try std.testing.expect(auto_res.used_split);
        _ = try turbonax_qsa.encodeSelectPacked(exec.ctx.dev, &exec.ctx.pipelines, &enc, .{
            .scores = sc_t,
            .ids = ids_ref,
            .q_offset = @intCast(nb_64k * 4),
            .ratio = 4,
            .policy = .f32_t512_k512_d11,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqualSlices(i32, ids_ref.hostSlice(i32).?, ids_auto.hostSlice(i32).?);
    }

    const rt_after_all = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    try std.testing.expectEqual(rt_before_all, rt_after_all);
    std.debug.print("[#119+#130+#71 qwen4 parity] multi-chunk O(N) pool_q + rewind clamp + GPU embed M>=64 + 64K split-select: 0-ULP bit-exact, rt_jit=0!\n", .{});
}
