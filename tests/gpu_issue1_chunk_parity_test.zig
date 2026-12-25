// SPDX-License-Identifier: Apache-2.0
//! Issue #1 regression & diagnostic test:
//! Runs a full Qwen4-35B-A3B geometry 4-layer model (`L0=GDN`, `L1=GDN`, `L2=GDN+PLE`, `L3=Full-Attn`)
//! on an 82-token prompt across chunk sizes `12, 16, 32, 64, 82` (plus a 128-token prompt at `32, 64, 128`)
//! for BOTH HINT4L and HINT8 experts, covering every row-count kernel path:
//!   - `M <= 12`: `encodeGemv`, `PleGateNormJoined + PleDilatedConvAdd`, `GdnDecode1Disp` / `GdnChunk`, `HcL1Fast + HcL2U2v`, small-M MoE
//!   - `M = 16`: `encodeDenseNarrow`, small-M MoE
//!   - `M = 32`: `encodeDenseNarrow`, `DET_I32=2` / hybrid MoE
//!   - `M = 64`: `encodeDenseFold`, `PleGateNormConvAddV2` (`deferred_write=true`), `GdnWyPrepV6 + WyStateOutV6Dv8`, `HcL1Fast + HcL2U2v`
//!   - `M = 82` / `128`: `HcPrefillDown + HcSiluQuantRfPart + HcUpMixPrefillFromH` (`M > 64`) + all `>= 64` paths.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const turbonax_quant = @import("turbonax_quant");

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| {
        const x: f32 = (r.float(f32) * 2.0 - 1.0) * scale;
        v.* = qs.f32ToBf16(x);
    }
}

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

const Slot4 = struct {
    gdn_st: [3]qwen4.quickweights.GdnStateDvDk,
    gdn_st_alt: [3]qwen4.quickweights.GdnStateDvDk,
    gdn_cv: [3]qs.Tensor,
    gdn_cv_alt: [3]qs.Tensor,
    kvk: [1]qs.Tensor,
    kvv: [1]qs.Tensor,
    qkp: [1]qs.Tensor,
    qkt: [1]qs.Tensor,
    qtl: [1]u32,
    qnb: [1]u32,
    ple_cs: qs.Tensor,
    logits: qs.Tensor,

    fn init(a: *qs.Arena, cw: u32, v_sz: usize) !@This() {
        var self: @This() = .{
            .gdn_st = undefined,
            .gdn_st_alt = undefined,
            .gdn_cv = undefined,
            .gdn_cv_alt = undefined,
            .kvk = .{try a.allocTensor(&.{ 1, 2, @intCast(cw), 256 }, .bfloat16)},
            .kvv = .{try a.allocTensor(&.{ 1, 2, @intCast(cw), 256 }, .bfloat16)},
            .qkp = .{try a.allocTensor(&.{ @intCast(cw / 4), 128 }, .bfloat16)},
            .qkt = .{try a.allocTensor(&.{ 4, 128 }, .bfloat16)},
            .qtl = .{0},
            .qnb = .{0},
            .ple_cs = try a.allocTensor(&.{ 1, 9, 8192 }, .bfloat16),
            .logits = try a.allocTensor(&.{ 1, @intCast(v_sz) }, .float32),
        };
        for (0..3) |i| {
            self.gdn_st[i] = .{ .raw = try a.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
            self.gdn_st_alt[i] = .{ .raw = try a.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
            self.gdn_cv[i] = try a.allocTensor(&.{ 3, 8192 }, .bfloat16);
            self.gdn_cv_alt[i] = try a.allocTensor(&.{ 3, 8192 }, .bfloat16);
        }
        return self;
    }

    fn reset(self: *@This()) qwen4.routes.forward_dataflow.SlotDataflowState {
        for (0..3) |i| {
            @memset(self.gdn_st[i].raw.hostSlice(u16).?, 0);
            @memset(self.gdn_st_alt[i].raw.hostSlice(u16).?, 0);
            @memset(self.gdn_cv[i].hostSlice(u16).?, 0);
            @memset(self.gdn_cv_alt[i].hostSlice(u16).?, 0);
        }
        @memset(self.kvk[0].hostSlice(u16).?, 0);
        @memset(self.kvv[0].hostSlice(u16).?, 0);
        @memset(self.qkp[0].hostSlice(u16).?, 0);
        @memset(self.qkt[0].hostSlice(u16).?, 0);
        self.qtl[0] = 0;
        self.qnb[0] = 0;
        @memset(self.ple_cs.hostSlice(u16).?, 0);
        @memset(self.logits.hostSlice(f32).?, 0.0);
        return .{
            .gdn_states = &self.gdn_st,
            .gdn_conv_states = &self.gdn_cv,
            .gdn_states_alt = &self.gdn_st_alt,
            .gdn_conv_states_alt = &self.gdn_cv_alt,
            .gdn_buf_idx = 0,
            .kv_k_caches = &self.kvk,
            .kv_v_caches = &self.kvv,
            .qsa_k_pools = &self.qkp,
            .qsa_k_raw_tails = &self.qkt,
            .qsa_k_tail_lens = &self.qtl,
            .qsa_nb_cached = &self.qnb,
            .ple_conv_state = self.ple_cs,
            .ple_conv_valid = false,
            .ple_prev_toks = @splat(0),
            .ple_prev_valid = false,
            .kv_pos = 0,
            .logits_f32 = self.logits,
        };
    }
};

fn runPromptChunked(
    ctx: *qs.Context,
    sc_arena: *qs.Arena,
    weights: *const qwen4.model_weights.LoadedQwen4Weights,
    cfg: qwen4.config.Config,
    ple_nh: *const qwen4.ple_hash.NgramHash,
    slot_b: *Slot4,
    prompt: []const u32,
    chunk_sz: usize,
    out_logits: []f32,
) !void {
    var slot = slot_b.reset();
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    var pos: usize = 0;
    while (pos < prompt.len) {
        const end = @min(pos + chunk_sz, prompt.len);
        const is_last = (end == prompt.len);
        try sc_arena.reset();
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(
            ctx,
            sc_arena,
            weights,
            cfg,
            .hint8,
            .prefill,
            prompt[pos..end],
            &slot,
            is_last,
            null,
            ple_nh,
            &tel,
        );
        pos = end;
    }
    @memcpy(out_logits, slot.logits_f32.hostSlice(f32).?[0..out_logits.len]);
}

fn argmaxSlice(vals: []const f32) struct { idx: usize, val: f32 } {
    var best_i: usize = 0;
    var best_v: f32 = vals[0];
    for (vals[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return .{ .idx = best_i, .val = best_v };
}

fn runSuiteForExpertKind(is_hint4l: bool) !void {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const vocab: usize = 512;
    const cfg: qwen4.config.Config = .{
        .vocab_size = @intCast(vocab),
        .hidden_size = 2048,
        .num_hidden_layers = 4, // L0=GDN, L1=GDN, L2=GDN+PLE(deferred_write=true), L3=Full-Attn
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .max_position_embeddings = 256,
        .full_attention_interval = 4,
        .rms_norm_eps = 1e-6,
        .hc_count = 4,
        .hc_lowrank = 256,
        .has_ple = true,
        .ple_layer_idx = 2,
        .ple_conv_kernel = 4,
        .ple = .{
            .ngram_size = 3,
            .heads_per_ngram = 4,
            .ngram_vocab_size_base = 1024,
            .divisible_by = 512,
            .split_parts = 1,
            .seed = 10007,
        },
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .gdn_state_f32 = false,
        .qsa = .{
            .n_heads = 4,
            .head_dim = 128,
            .budget = 2048,
            .compress_ratio = 4,
        },
        .hint8 = .{
            .is_hint4l_experts = is_hint4l,
            .block_size = 256,
            .hadamard = 256,
        },
    };
    const ctx_win: u32 = 256;

    var w_arena = try ctx.createArena(1536 * 1024 * 1024);
    defer w_arena.deinit();

    const embed_t = try w_arena.allocTensor(&.{ @intCast(vocab), 2048 }, .bfloat16);
    fillBf16(embed_t.hostSlice(u16).?, 0xC101, 0.25);
    const lm_head = try allocH8(&w_arena, @intCast(vocab), 2048, 0xC102, 0.0012);
    const hc_attn = try makeHc(&w_arena, true, 0xC110);
    const hc_mlp = try makeHc(&w_arena, true, 0xC120);
    const final_mixer = try makeHc(&w_arena, false, 0xC130);

    // GDN block with joined QKVZ and AB_T
    const gdn_qkvz = try allocH8(&w_arena, 12288, 2048, 0xC201, 0.0025);
    const gdn_qkv = try allocH8(&w_arena, 8192, 2048, 0xC201, 0.0025);
    const gdn_z = try allocH8(&w_arena, 4096, 2048, 0xC202, 0.0025);
    @memcpy(gdn_qkvz.hint8.w_q.hostSlice(i8).?[0 .. 8192 * 2048], gdn_qkv.hint8.w_q.hostSlice(i8).?);
    @memcpy(gdn_qkvz.hint8.w_q.hostSlice(i8).?[8192 * 2048 ..], gdn_z.hint8.w_q.hostSlice(i8).?);
    const gdn_ab = try allocBf(&w_arena, 64, 2048, 0xC203, 0.04);
    const gdn_a = try allocBf(&w_arena, 32, 2048, 0xC203, 0.04);
    const gdn_b = try allocBf(&w_arena, 32, 2048, 0xC204, 0.04);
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
    fillBf16(gdn_conv.hostSlice(u16).?, 0xC205, 0.15);
    const gdn_alog_f32 = try w_arena.allocTensor(&.{32}, .float32);
    const gdn_alog_bf16 = try w_arena.allocTensor(&.{32}, .bfloat16);
    fillF32(gdn_alog_f32, -0.25);
    fillBf16Const(gdn_alog_bf16, -0.25);
    const gdn_dt = try w_arena.allocTensor(&.{32}, .bfloat16);
    fillBf16Const(gdn_dt, 0.1);
    const gdn_nw = try w_arena.allocTensor(&.{128}, .bfloat16);
    fillBf16Const(gdn_nw, 1.0);
    const gdn_block: qwen4.model_weights.GdnTensorBlock = .{
        .in_proj_qkv = gdn_qkv,
        .in_proj_z = gdn_z,
        .in_proj_a = gdn_a,
        .in_proj_b = gdn_b,
        .in_proj_qkvz = gdn_qkvz,
        .in_proj_ab = gdn_ab,
        .in_proj_ab_t = .{ .raw = gdn_ab_t },
        .out_proj = try allocH8(&w_arena, 2048, 4096, 0xC206, 0.0025),
        .conv1d_w = gdn_conv,
        .a_log = gdn_alog_f32,
        .a_log_bf16 = gdn_alog_bf16,
        .dt_bias = gdn_dt,
        .norm_w = gdn_nw,
    };

    // Full-Attn block with joined QKVI
    const jqkvi = try allocH8(&w_arena, 9856, 2048, 0xC301, 0.0025);
    const q_p = try allocH8(&w_arena, 8192, 2048, 0xC310, 0.0025);
    const k_p = try allocH8(&w_arena, 512, 2048, 0xC311, 0.0025);
    const v_p = try allocH8(&w_arena, 512, 2048, 0xC312, 0.0025);
    const idx_p = try allocH8(&w_arena, 640, 2048, 0xC313, 0.0025);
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
    fillBf16Const(qn, 1.0);
    fillBf16Const(kn, 1.0);
    fillBf16Const(iqn, 1.0);
    fillBf16Const(ikn, 1.0);
    const full_block: qwen4.model_weights.FullAttnTensorBlock = .{
        .q_proj = q_p,
        .k_proj = k_p,
        .v_proj = v_p,
        .o_proj = try allocH8(&w_arena, 2048, 4096, 0xC314, 0.0025),
        .q_norm = qn,
        .k_norm = kn,
        .idx_qk = idx_p,
        .idx_q_norm = iqn,
        .idx_k_norm = ikn,
        .joined_qkvi = jqkvi,
    };

    // Router + experts (HINT4L or HINT8): non-zero transposed weights with clear expert separation
    // so BF16 (M<=12) and INT8 (M>=16) routers agree on top-8 picks across diverse experts.
    const r_ke = try allocBf(&w_arena, 2048, 256, 0xC410, 0.04);
    const r_ek = try w_arena.allocTensor(&.{ 256, 2048 }, .bfloat16);
    {
        const ke_s = r_ke.bf16.hostSlice(u16).?;
        const ek_s = r_ek.hostSlice(u16).?;
        for (0..256) |e| {
            for (0..2048) |k| {
                ek_s[e * 2048 + k] = ke_s[k * 256 + e];
            }
        }
    }
    const r_q = try w_arena.allocTensor(&.{ 256, 2048 }, .int8);
    const r_s = try w_arena.allocTensor(&.{ 8, 256 }, .float32);
    const seg_bf = try allocBf(&w_arena, 1, 2048, 0xC411, 0.04);
    const sg_rot = try w_arena.allocTensor(&.{2048}, .float32);
    {
        var sg_rot_2d = try qs.Tensor.initContiguous(sg_rot.mtlBuf(), sg_rot.byteOffset(), sg_rot.hostPtr(), &.{ 1, 2048 }, .float32);
        sg_rot_2d.owner = sg_rot.owner;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = r_ek, .q = r_q, .s = r_s, .variant = .r1 });
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
            .x = seg_bf.bf16,
            .x_rot = sg_rot_2d,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const sh_g = try allocH8(&w_arena, 512, 2048, 0xC420, 0.0025);
    const sh_u = try allocH8(&w_arena, 512, 2048, 0xC421, 0.0025);
    const sh_gu = try allocH8(&w_arena, 1024, 2048, 0xC420, 0.0025);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[0 .. 512 * 2048], sh_g.hint8.w_q.hostSlice(i8).?);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[512 * 2048 ..], sh_u.hint8.w_q.hostSlice(i8).?);

    const experts_val: qwen4.model_weights.RoutedExpertsTensor = if (is_hint4l) blk_h4: {
        const gu_w = try w_arena.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
        const gu_m = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .uint64);
        const gu_s = try w_arena.allocTensor(&.{ 256, 8, 1024 }, .float32);
        const gu_s_enb = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
        const dn_w = try w_arena.allocTensor(&.{ 256, 2048, 256 }, .uint8);
        const dn_m = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .uint64);
        const dn_s = try w_arena.allocTensor(&.{ 256, 2, 2048 }, .float32);
        const dn_s_enb = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
        fillU8(gu_w, 0xC401);
        fillU64(gu_m, 0xC402);
        fillF32(gu_s, 0.0015);
        fillF32(gu_s_enb, 0.0015);
        fillU8(dn_w, 0xC403);
        fillU64(dn_m, 0xC404);
        fillF32(dn_s, 0.0015);
        fillF32(dn_s_enb, 0.0015);
        break :blk_h4 .{ .hint4l = .{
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
        fillI8(gu_w, 0xC405);
        fillF32(gu_s, 0.0015);
        fillF32(gu_s_enb, 0.0015);
        fillI8(dn_w, 0xC406);
        fillF32(dn_s, 0.0015);
        fillF32(dn_s_enb, 0.0015);
        break :blk_h8 .{ .hint8 = .{
            .gu_w = gu_w,
            .gu_s = gu_s,
            .gu_s_enb = gu_s_enb,
            .dn_w = dn_w,
            .dn_s = dn_s,
            .dn_s_enb = dn_s_enb,
        } };
    };

    const moe_block: qwen4.model_weights.MoeTensorBlock = .{
        .router = r_ke,
        .router_ek = r_ek,
        .router_q = r_q,
        .router_s = r_s,
        .sg_rot_f32 = sg_rot,
        .experts = experts_val,
        .shared_gate = sh_g,
        .shared_up = sh_u,
        .shared_gate_up = sh_gu,
        .shared_down = try allocH8(&w_arena, 2048, 512, 0xC422, 0.0025),
        .shared_expert_gate = seg_bf,
    };

    // PLE block (Layer 2, K=4, D=3, emb_dim=1024)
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
    const ple_emb_dim: i32 = @intCast(ple_nh.n_heads * 128);
    const ple_kp = try allocH8(&w_arena, 8192, ple_emb_dim, 0xC501, 0.0025);
    const ple_vp = try allocH8(&w_arena, 2048, ple_emb_dim, 0xC502, 0.0025);
    const ple_jkv = try allocH8(&w_arena, 10240, ple_emb_dim, 0xC501, 0.0025);
    @memcpy(ple_jkv.hint8.w_q.hostSlice(i8).?[0 .. 8192 * @as(usize, @intCast(ple_emb_dim))], ple_kp.hint8.w_q.hostSlice(i8).?);
    @memcpy(ple_jkv.hint8.w_q.hostSlice(i8).?[8192 * @as(usize, @intCast(ple_emb_dim)) ..], ple_vp.hint8.w_q.hostSlice(i8).?);
    const ple_nk = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nq = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nc = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_cw = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    fillBf16Const(ple_nk, 1.0);
    fillBf16Const(ple_nq, 1.0);
    fillBf16Const(ple_nc, 1.0);
    fillBf16(ple_cw.hostSlice(u16).?, 0xC503, 0.12);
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
    fillBf16(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(ple_tbl.hostSlice(u64).?)), 0xC510, 0.08);

    const layers = try alloc.alloc(qwen4.model_weights.LayerTensors, 4);
    layers[0] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = null };
    layers[1] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = null };
    layers[2] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = ple_block };
    layers[3] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .full = full_block }, .moe = moe_block, .ple = null };

    const gdn_qs = try w_arena.allocTensor(&.{1}, .bfloat16);
    const gdn_ks = try w_arena.allocTensor(&.{1}, .bfloat16);
    fillBf16Const(gdn_qs, 1.0 / 128.0);
    fillBf16Const(gdn_ks, 1.0 / @sqrt(128.0));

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
        128,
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

    var slot_b = try Slot4.init(&state_arena, ctx_win, vocab);

    var prompt82: [82]u32 = undefined;
    for (&prompt82, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % vocab);

    const ref_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(ref_logits);
    const cur_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(cur_logits);

    const tag: []const u8 = if (is_hint4l) "HINT4L" else "HINT8";
    try runPromptChunked(&ctx, &sc_arena, &weights, cfg, &ple_nh, &slot_b, &prompt82, 12, ref_logits);
    const ref_top = argmaxSlice(ref_logits);
    std.debug.print("\n[issue1 {s} P=82] ref chunk=12 top={d} val={d:.6}\n", .{ tag, ref_top.idx, ref_top.val });

    for ([_]usize{ 1, 16, 32, 64, 82 }) |csz| {
        try runPromptChunked(&ctx, &sc_arena, &weights, cfg, &ple_nh, &slot_b, &prompt82, csz, cur_logits);
        const cur_top = argmaxSlice(cur_logits);
        var max_abs: f32 = 0.0;
        var sum_abs: f64 = 0.0;
        for (ref_logits, cur_logits) |r, c| {
            const d = @abs(c - r);
            if (d > max_abs) max_abs = d;
            sum_abs += d;
        }
        const mean_abs = sum_abs / @as(f64, @floatFromInt(vocab));
        std.debug.print("[issue1 {s} P=82] chunk={d:3} top={d:3} val={d:.6} max_abs={d:.6} mean_abs={d:.6}\n", .{
            tag,
            csz,
            cur_top.idx,
            cur_top.val,
            max_abs,
            mean_abs,
        });
        try std.testing.expect(max_abs < 0.05);
    }

    // Also test P=128 at chunk=32, 64, 128
    var prompt128: [128]u32 = undefined;
    for (&prompt128, 0..) |*t, i| t.* = @intCast((i * 41 + 5) % vocab);
    try runPromptChunked(&ctx, &sc_arena, &weights, cfg, &ple_nh, &slot_b, &prompt128, 32, ref_logits);
    const ref128_top = argmaxSlice(ref_logits);
    std.debug.print("[issue1 {s} P=128] ref chunk=32 top={d} val={d:.6}\n", .{ tag, ref128_top.idx, ref128_top.val });
    for ([_]usize{ 64, 128 }) |csz| {
        try runPromptChunked(&ctx, &sc_arena, &weights, cfg, &ple_nh, &slot_b, &prompt128, csz, cur_logits);
        const cur_top = argmaxSlice(cur_logits);
        var max_abs: f32 = 0.0;
        for (ref_logits, cur_logits) |r, c| {
            const d = @abs(c - r);
            if (d > max_abs) max_abs = d;
        }
        std.debug.print("[issue1 {s} P=128] chunk={d:3} top={d:3} val={d:.6} max_abs={d:.6}\n", .{
            tag,
            csz,
            cur_top.idx,
            cur_top.val,
            max_abs,
        });
        try std.testing.expect(max_abs < 0.05);
    }
}

test "qwen4 #1 GPU chunk invariance: HINT4L 4-layer 35B-geom P=82 (chunks 1,12,16,32,64,82) & P=128 (32,64,128)" {
    try runSuiteForExpertKind(true);
}

test "qwen4 #1 GPU chunk invariance: HINT8 4-layer 35B-geom P=82 (chunks 1,12,16,32,64,82) & P=128 (32,64,128)" {
    try runSuiteForExpertKind(false);
}
