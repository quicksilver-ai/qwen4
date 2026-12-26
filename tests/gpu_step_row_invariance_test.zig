//! Row invariance of a whole served step (#84): the logits of a verify step (2..8 rows) against plain decode of the same
//! tokens, one at a time, on a model of one or two layers with random weights.
//!
//! The variants switch one part on at a time, so the first variant that differs names the kernel family. The logits are
//! compared after the round to bf16 that plain decode does; the LM head has its own test in
//! `gpu_lm_head_row_invariance_test.zig`. Every step runs several times and must repeat its bits.
//!
//! `step_kernels` says which kernels do not have decode's bits yet. Only steps with such a kernel may differ.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const turbonax_quant = @import("turbonax_quant");

const fd = qwen4.routes.forward_dataflow;
const mw = qwen4.model_weights;
const step_kernels = qwen4.step_kernels;

const VOCAB = 512;
const CTX_WIN = 8192;
const PLE_EMB = 1024;

const Experts = enum { hint8, hint4l };

fn fillBf16(t: qs.Tensor, r: std.Random, center: f32, amp: f32) void {
    for (t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(center + (r.float(f32) - 0.5) * 2.0 * amp);
}

fn view(t: qs.Tensor, byte_off: usize, dims: []const i32, dt: qs.DType) !qs.Tensor {
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + byte_off, t.hostPtr().? + byte_off, dims, dt);
    v.owner = t.owner;
    return v;
}

const Model = struct {
    a: *qs.Arena,
    r: std.Random,

    fn bf16(self: Model, dims: []const i32, center: f32, amp: f32) !qs.Tensor {
        const t = try self.a.allocTensor(dims, .bfloat16);
        fillBf16(t, self.r, center, amp);
        return t;
    }

    fn i8Rand(self: Model, dims: []const i32) !qs.Tensor {
        const t = try self.a.allocTensor(dims, .int8);
        self.r.bytes(t.hostSlice(u8).?);
        return t;
    }

    fn f32Const(self: Model, dims: []const i32, v: f32) !qs.Tensor {
        const t = try self.a.allocTensor(dims, .float32);
        @memset(t.hostSlice(f32).?, v);
        return t;
    }

    /// One scale for the whole tensor, so that a part of a joined weight is the same weight.
    fn h8(self: Model, n: i32, k: i32, scale: f32) !mw.LinearTensor {
        return .{ .hint8 = .{ .w_q = try self.i8Rand(&.{ n, k }), .w_s = try self.f32Const(&.{ @divExact(k, 256), n }, scale) } };
    }

    /// Rows `first..first + n` of a joined HINT8 weight.
    fn part(self: Model, joined: mw.LinearTensor, first: usize, n: i32) !mw.LinearTensor {
        const w = joined.hint8;
        const k = w.w_q.shape[1];
        return .{ .hint8 = .{
            .w_q = try view(w.w_q, first * @as(usize, @intCast(k)), &.{ n, k }, .int8),
            .w_s = try self.f32Const(&.{ @divExact(k, 256), n }, w.w_s.hostSlice(f32).?[0]),
        } };
    }

    fn transposed(self: Model, t: qs.Tensor) !qs.Tensor {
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

    fn hc(self: Model, with_inject: bool) !mw.HcTensorBlock {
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

    fn gdn(self: Model) !mw.GdnTensorBlock {
        const qkvz = try self.h8(12288, 2048, 0.0006);
        const ab = try self.bf16(&.{ 64, 2048 }, 0, 0.04);
        const a_log = try self.bf16(&.{32}, -2.0, 1.0);
        const a_log_f32 = try self.a.allocTensor(&.{32}, .float32);
        for (a_log_f32.hostSlice(f32).?, a_log.hostSlice(u16).?) |*f, b| f.* = qs.bf16ToF32(b);
        return .{
            .in_proj_qkv = try self.part(qkvz, 0, 8192),
            .in_proj_z = try self.part(qkvz, 8192, 4096),
            .in_proj_a = .{ .bf16 = try view(ab, 0, &.{ 32, 2048 }, .bfloat16) },
            .in_proj_b = .{ .bf16 = try view(ab, 32 * 2048 * 2, &.{ 32, 2048 }, .bfloat16) },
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

    fn full(self: Model) !mw.FullAttnTensorBlock {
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

    fn moe(self: Model, ctx: *qs.Context, kind: Experts) !mw.MoeTensorBlock {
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
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &s.enc, .{ .x = sg, .x_rot = try view(sg_rot, 0, &.{ 1, 2048 }, .float32) });
        _ = try s.commitAndWait();
        const gu = try self.h8(1024, 2048, 0.0006);
        return .{
            .router = .{ .bf16 = router },
            .router_ek = router_ek,
            .router_q = router_q,
            .router_s = router_s,
            .sg_rot_f32 = sg_rot,
            .experts = switch (kind) {
                .hint8 => .{ .hint8 = .{
                    .gu_w = try self.i8Rand(&.{ 256, 1024, 2048 }),
                    .gu_s = try self.f32Const(&.{ 256, 8, 1024 }, 0.0006),
                    .dn_w = try self.i8Rand(&.{ 256, 2048, 512 }),
                    .dn_s = try self.f32Const(&.{ 256, 2, 2048 }, 0.0006),
                } },
                .hint4l => blk: {
                    const gu_w = try a.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
                    const gu_m = try a.allocTensor(&.{ 256, 1024, 8 }, .uint64);
                    const dn_w = try a.allocTensor(&.{ 256, 2048, 256 }, .uint8);
                    const dn_m = try a.allocTensor(&.{ 256, 2048, 2 }, .uint64);
                    self.r.bytes(gu_w.hostSlice(u8).?);
                    self.r.bytes(std.mem.sliceAsBytes(gu_m.hostSlice(u64).?));
                    self.r.bytes(dn_w.hostSlice(u8).?);
                    self.r.bytes(std.mem.sliceAsBytes(dn_m.hostSlice(u64).?));
                    break :blk .{ .hint4l = .{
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
                    } };
                },
            },
            .shared_gate = try self.part(gu, 0, 512),
            .shared_up = try self.part(gu, 512, 512),
            .shared_gate_up = gu,
            .shared_down = try self.h8(2048, 512, 0.0006),
            .shared_expert_gate = .{ .bf16 = sg },
        };
    }

    fn ple(self: Model) !mw.PleLayerTensors {
        const kv = try self.h8(10240, PLE_EMB, 0.0006);
        return .{
            .key_proj = try self.part(kv, 0, 8192),
            .value_proj = try self.part(kv, 8192, 2048),
            .joined_kv = kv,
            .norm_key = try self.bf16(&.{ 4, 2048 }, 1.0, 0.2),
            .norm_query = try self.bf16(&.{ 4, 2048 }, 1.0, 0.2),
            .norm_conv = try self.bf16(&.{ 4, 2048 }, 1.0, 0.2),
            .conv_w = try self.bf16(&.{ 8192, 4 }, 0, 0.12),
        };
    }
};

/// The state of one slot. A run starts from a copy of `pristine`, with random contents instead of a prefill.
const Slot = struct {
    st: [1]qwen4.quickweights.GdnStateDvDk,
    st_alt: [1]qwen4.quickweights.GdnStateDvDk,
    cv: [1]qs.Tensor,
    cv_alt: [1]qs.Tensor,
    kvk: [1]qs.Tensor,
    kvv: [1]qs.Tensor,
    pool: [1]qs.Tensor,
    tail: [1]qs.Tensor,
    ple_cs: qs.Tensor,
    tail_len: [1]u32 = .{0},
    nb: [1]u32 = .{0},
    logits: qs.Tensor,
    pk: [1]qs.Tensor,
    pv: [1]qs.Tensor,
    pg: [1]qs.Tensor,
    ci: [1]qs.Tensor,
    ck: [1]qs.Tensor,
    cand_v: [1]qs.Tensor,
    ckr: [1]qs.Tensor,
    ple_cat: qs.Tensor,
    stream: qs.Tensor,

    fn init(a: *qs.Arena) !Slot {
        return .{
            .st = .{.{ .raw = try a.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) }},
            .st_alt = .{.{ .raw = try a.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) }},
            .cv = .{try a.allocTensor(&.{ 3, 8192 }, .bfloat16)},
            .cv_alt = .{try a.allocTensor(&.{ 3, 8192 }, .bfloat16)},
            .kvk = .{try a.allocTensor(&.{ 1, 2, CTX_WIN, 256 }, .bfloat16)},
            .kvv = .{try a.allocTensor(&.{ 1, 2, CTX_WIN, 256 }, .bfloat16)},
            .pool = .{try a.allocTensor(&.{ CTX_WIN / 4, 128 }, .bfloat16)},
            .tail = .{try a.allocTensor(&.{ 4, 128 }, .bfloat16)},
            .ple_cs = try a.allocTensor(&.{ 1, 9, 8192 }, .bfloat16),
            .logits = try a.allocTensor(&.{ 8, VOCAB }, .float32),
            .pk = .{try a.allocTensor(&.{ 8, 16, 128 }, .float32)},
            .pv = .{try a.allocTensor(&.{ 8, 32, 128 }, .float32)},
            .pg = .{try a.allocTensor(&.{ 8, 32, 2 }, .float32)},
            .ci = .{try a.allocTensor(&.{ 11, 8192 }, .bfloat16)},
            .ck = .{try a.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)},
            .cand_v = .{try a.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)},
            .ckr = .{try a.allocTensor(&.{ 8, 128 }, .bfloat16)},
            .ple_cat = try a.allocTensor(&.{ 1, 17, 8192 }, .bfloat16),
            .stream = try a.allocTensor(&.{ 8, 8192 }, .bfloat16),
        };
    }

    fn live(self: *const Slot) [7]qs.Tensor {
        return .{ self.st[0].raw, self.cv[0], self.kvk[0], self.kvv[0], self.pool[0], self.tail[0], self.ple_cs };
    }

    fn state(self: *Slot, from: *const Slot, pos: u32, ple: bool, verify: bool) fd.SlotDataflowState {
        for (self.live(), from.live()) |d, s| @memcpy(d.hostSlice(u16).?, s.hostSlice(u16).?);
        self.nb[0] = pos / 4;
        self.tail_len[0] = pos % 4;
        return .{
            .gdn_states = &self.st,
            .gdn_conv_states = &self.cv,
            .gdn_states_alt = &self.st_alt,
            .gdn_conv_states_alt = &self.cv_alt,
            .kv_k_caches = &self.kvk,
            .kv_v_caches = &self.kvv,
            .qsa_k_pools = &self.pool,
            .qsa_k_raw_tails = &self.tail,
            .qsa_k_tail_lens = &self.tail_len,
            .qsa_nb_cached = &self.nb,
            .ple_conv_state = if (ple) self.ple_cs else null,
            .ple_conv_valid = ple,
            .ple_prev_valid = ple,
            .ple_prev_toks = .{ 33, 44, 0, 0, 0, 0, 0, 0 },
            .kv_pos = pos,
            .logits_f32 = self.logits,
            .verify_capture = if (verify) .{
                .gdn_pk = &self.pk,
                .gdn_pv = &self.pv,
                .gdn_pg = &self.pg,
                .gdn_conv_in = &self.ci,
                .attn_cand_k = &self.ck,
                .attn_cand_v = &self.cand_v,
                .attn_cand_kraw = &self.ckr,
                .ple_conv_cat = if (ple) self.ple_cat else null,
                .verify_h_stream = self.stream,
                .has_verify_h_stream = true,
            } else null,
        };
    }
};

const Variant = struct {
    name: []const u8,
    layers: usize,
    ple: bool = false,
    pos: u32 = 100,
};

const variants = [_]Variant{
    .{ .name = "HC + GDN + MoE", .layers = 1 },
    .{ .name = "+ PLE", .layers = 1, .ple = true },
    .{ .name = "+ dense attention", .layers = 2 },
    .{ .name = "+ sparse attention, no tail", .layers = 2, .pos = 4096 },
    .{ .name = "+ sparse attention, tail 1", .layers = 2, .pos = 4097 },
    .{ .name = "+ sparse attention, tail 2", .layers = 2, .pos = 4098 },
    .{ .name = "+ sparse attention, tail 3", .layers = 2, .pos = 4099 },
    .{ .name = "+ attention, dense to sparse", .layers = 2, .pos = 2046 },
};

const RUNS = 10;
/// Plain decode uses sparse attention from this many tokens on.
const SPARSE_FROM = 2052;

/// True if the step uses a kernel that is known not to have decode's bits.
fn isOpen(kind: Experts, v: Variant, shape: step_kernels.Shape, rows: u32) bool {
    const k = step_kernels.choose(if (kind == .hint8) .hint8 else .hint4l, shape, rows).?;
    if (!k.experts.equalsDecode()) return true;
    if (v.ple and !k.ple.equalsDecode()) return true;
    return v.layers > 1 and v.pos + 1 < SPARSE_FROM and !k.dense.equalsDecode();
}

/// True if plain decode changes from dense to sparse attention inside the step. Such a step must be refused.
/// `depth`: the tokens on the longest path of the draft.
fn crosses(v: Variant, depth: u32) bool {
    return v.pos + 1 < SPARSE_FROM and v.pos + depth >= SPARSE_FROM;
}

const tokens = [_]u32{ 101, 201, 202, 301, 302, 303, 401, 402 };
const chain = [_]i16{ -1, 0, 1, 2, 3, 4, 5, 6 };
const branching = [_]i16{ -1, 0, 0, 1, 1, 2, 3, 5 };
const branch_path = [_]usize{ 0, 2, 5, 7 };

const Count = struct {
    bad: usize = 0,
    total: usize = 0,
    max_abs: f32 = 0,

    fn add(self: *Count, alone: []const u16, in_step: []const f32) !void {
        self.total += alone.len;
        var varied = false;
        for (alone, in_step) |a, f| {
            const x = qs.bf16ToF32(a);
            try std.testing.expect(std.math.isFinite(x));
            if (a != alone[0]) varied = true;
            const b = qs.f32ToBf16(f);
            if (a == b) continue;
            self.bad += 1;
            self.max_abs = @max(self.max_abs, @abs(x - qs.bf16ToF32(b)));
        }
        try std.testing.expect(varied);
    }
};

fn runAll(kind: Experts) !void {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    var w_arena = try ctx.createArena(if (kind == .hint8) 1400 * 1024 * 1024 else 1000 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try ctx.createArena(128 * 1024 * 1024);
    defer s_arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x84_1000);
    const m: Model = .{ .a = &w_arena, .r = prng.random() };

    const hc_attn = try m.hc(true);
    const hc_mlp = try m.hc(true);
    const mixer = try m.hc(false);
    const gdn = try m.gdn();
    const full = try m.full();
    const moe = try m.moe(&ctx, kind);
    const ple = try m.ple();
    const embed = try m.bf16(&.{ VOCAB, 2048 }, 0, 0.5);
    const lm_head = try m.h8(VOCAB, 2048, 0.0006);
    const q_scale = try m.bf16(&.{1}, 1.0 / 128.0, 0);
    const k_scale = try m.bf16(&.{1}, 1.0 / @sqrt(128.0), 0);

    var pristine = try Slot.init(&s_arena);
    for (pristine.live()) |t| fillBf16(t, m.r, 0, 0.3);
    var work = try Slot.init(&s_arena);

    var failed = false;
    for (variants) |v| {
        const cfg: qwen4.config.Config = .{
            .vocab_size = VOCAB,
            .hidden_size = 2048,
            .num_hidden_layers = @intCast(v.layers),
            .num_attention_heads = 16,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .max_position_embeddings = CTX_WIN,
            .full_attention_interval = 2, // layer 0 is GDN, layer 1 is full attention
            .rms_norm_eps = 1e-6,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = v.ple,
            .ple_layer_idx = 0,
            .ple_conv_kernel = 4,
            .ple = .{ .ngram_size = 3, .heads_per_ngram = 4, .ngram_vocab_size_base = 1024, .divisible_by = 512, .split_parts = 1, .seed = 10007 },
            .num_experts = 256,
            .num_experts_per_tok = 8,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .gdn_state_f32 = false,
            .qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 },
            // The config reader sets this flag for the served HINT8 pack too.
            .hint8 = .{ .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
        };
        const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, 3, 4, 1024, 512, 10007, 0, cfg.ngram_eos);
        const nh_opt: ?*const qwen4.ple_hash.NgramHash = if (v.ple) &nh else null;
        const table = if (v.ple) blk: {
            const pages: i32 = @intCast((@as(usize, @intCast(nh.total_rows)) * 256 + 4095) / 4096);
            const t = try s_arena.allocTensor(&.{ pages, 512 }, .uint64);
            for (std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(t.hostSlice(u64).?))) |*x| x.* = qs.f32ToBf16((m.r.float(f32) - 0.5) * 0.5);
            break :blk t;
        } else null;

        const layers = try alloc.alloc(mw.LayerTensors, v.layers);
        layers[0] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn }, .moe = moe, .ple = if (v.ple) ple else null };
        if (v.layers > 1) layers[1] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .full = full }, .moe = moe };
        var weights: mw.LoadedQwen4Weights = .{
            .allocator = alloc,
            .prefix = "model",
            .active_route = .hint8,
            .embed_tokens = .{ .bf16 = embed },
            .lm_head = lm_head,
            .final_mixer = mixer,
            .layers = layers,
            .gdn_q_scale_bf16 = q_scale,
            .gdn_k_scale_bf16 = k_scale,
            .ple_table = table,
            .ple_format = .bf16,
            .ple_row_bytes = 256,
        };
        defer weights.deinit();

        const caps = fd.FastWeightCaps.fromWeights(&weights, true);
        const bytes = fd.computeExecutorScratchBytesWithCaps(cfg, .hint8, CTX_WIN, 8, 8, 32, 16, 128, 512, PLE_EMB, 4, v.ple, nh.n_heads, caps);
        var sc = try ctx.createArena(@intCast(bytes));
        defer sc.deinit();

        const Run = struct {
            fn plain(c: *qs.Context, a: *qs.Arena, w: *const mw.LoadedQwen4Weights, cf: qwen4.config.Config, st: *fd.SlotDataflowState, n: ?*const qwen4.ple_hash.NgramHash, tok: u32, out: *[VOCAB]u16) !void {
                var tel: qwen4.call_telemetry.CallTelemetry = .{};
                _ = try fd.executeForwardStep(c, a, w, cf, .hint8, .decode_batch, &.{tok}, st, true, null, n, &tel);
                for (out, st.logits_f32.hostSlice(f32).?[0..VOCAB]) |*o, l| o.* = qs.f32ToBf16(l);
            }
        };

        // Drafts in a line, 2..8 rows, then a branching draft of 8 rows whose path 0, 2, 5, 7 is compared.
        const line_path = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
        for ([_]step_kernels.Shape{ .line, .tree }) |shape| {
            const path: []const usize = if (shape == .line) &line_path else &branch_path;
            var alone: [8][VOCAB]u16 = undefined;
            {
                var st = work.state(&pristine, v.pos, v.ple, false);
                for (path, alone[0..path.len]) |node, *o| try Run.plain(&ctx, &sc, &weights, cfg, &st, nh_opt, tokens[node], o);
            }
            for (if (shape == .line) 2 else tokens.len..tokens.len + 1) |n| {
                const parents: []const i16 = if (shape == .line) &chain else &branching;
                const tree = try qwen4.spec_tree.SpecTree.fromNodes(tokens[0..n], parents[0..n]);
                if (crosses(v, tree.max_depth + 1)) {
                    var st = work.state(&pristine, v.pos, v.ple, true);
                    var tel: qwen4.call_telemetry.CallTelemetry = .{};
                    try std.testing.expectError(error.VerifyUnsupported, fd.executeForwardStepTree(&ctx, &sc, &weights, cfg, .hint8, .tree_verify, tokens[0..n], &tree, &st, true, null, nh_opt, &tel));
                    continue;
                }
                var first: [8 * VOCAB]f32 = undefined;
                var changed: usize = 0;
                for (0..RUNS) |run| {
                    var st = work.state(&pristine, v.pos, v.ple, true);
                    var tel: qwen4.call_telemetry.CallTelemetry = .{};
                    _ = try fd.executeForwardStepTree(&ctx, &sc, &weights, cfg, .hint8, .tree_verify, tokens[0..n], &tree, &st, true, null, nh_opt, &tel);
                    const now = st.logits_f32.hostSlice(f32).?[0 .. n * VOCAB];
                    if (run == 0) {
                        @memcpy(first[0..now.len], now);
                    } else if (!std.mem.eql(u8, std.mem.sliceAsBytes(first[0..now.len]), std.mem.sliceAsBytes(now))) changed += 1;
                }
                var c: Count = .{};
                for (path, 0..) |node, i| {
                    if (node < n) try c.add(&alone[i], first[node * VOCAB ..][0..VOCAB]);
                }
                const open = isOpen(kind, v, shape, @intCast(n));
                if (changed > 0 or (c.bad > 0 and !open)) failed = true;
                if (changed > 0 or c.bad > 0) std.debug.print("[step row invariance] {s} {s}, {s}, {d} rows: {d} of {d} logits differ, largest {d}, {d} of {d} repeats changed{s}\n", .{
                    @tagName(kind), v.name, @tagName(shape), n, c.bad, c.total, c.max_abs, changed, RUNS - 1, if (open) " (known, #84)" else "",
                });
            }
        }
    }
    try std.testing.expect(!failed);
}

test "step row invariance: verify step against plain decode, HINT8 experts" {
    try runAll(.hint8);
}

test "step row invariance: verify step against plain decode, HINT4L experts" {
    try runAll(.hint4l);
}
