//! Row invariance of a whole served step (#84): the logits of a verify step (2..8 rows) against plain decode of the same
//! tokens, one at a time, on a model of one or two layers with random weights.
//!
//! The variants switch one part on at a time, so the first variant that differs names the kernel family. The logits are
//! compared after the round to bf16 that plain decode does; the LM head has its own test in
//! `gpu_lm_head_row_invariance_test.zig`. Every step runs several times and must repeat its bits.
//!
//! The commit state tests go on from there: many rounds of random drafts, each accepted in part, committed, and compared
//! with plain decode in every value that a later step can read.
//!
//! `step_kernels` says which expert kernels do not have decode's bits yet. Only steps with such a kernel may differ. A
//! step in which plain decode changes from dense to sparse attention must be refused.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_quant = @import("turbonax_quant");
const hint_layout = @import("hint_pack_layout.zig");
const hint_write = @import("hint_pack_write.zig");
const oq4e_synth_pack = @import("oq4e_synth_pack.zig");

const fd = qwen4.routes.forward_dataflow;
const mw = qwen4.model_weights;
const step_kernels = qwen4.step_kernels;
const df2 = qwen4.drafter_dflash2;

/// The draft head of DFlash2 needs at least 1024 tokens for a single draft.
const VOCAB = 1024;
const CTX_WIN = 20480;
const PLE_EMB = 1024;

const Experts = enum { hint8, hint4l, hint4v2 };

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

    fn u8Rand(self: Model, dims: []const i32) !qs.Tensor {
        const t = try self.a.allocTensor(dims, .uint8);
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
        const router = try self.bf16(&.{ 256, 2048 }, 0, 0.15);
        const sg = try self.bf16(&.{ 1, 2048 }, 0, 0.04);
        const router_q = try a.allocTensor(&.{ 256, 2048 }, .int8);
        const router_s = try a.allocTensor(&.{ 8, 256 }, .float32);
        const sg_rot = try a.allocTensor(&.{2048}, .float32);
        var s = try qwen4.routes.gpu_step.StepScope.begin(ctx, null);
        errdefer s.abort();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &s.enc, .{ .x = router, .q = router_q, .s = router_s, .variant = .r1 });
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &s.enc, .{ .x = sg, .x_rot = try view(sg_rot, 0, &.{ 1, 2048 }, .float32) });
        _ = try s.commitAndWait();
        const gu = try self.h8(1024, 2048, 0.0006);
        return .{
            .router = .{ .bf16 = router },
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
                .hint4v2 => .{ .hint_v2 = .{
                    .format = .hint4v2_s16d16,
                    .gu_w = try self.u8Rand(&.{ 256, 1024, 1024 }),
                    .gu_m = try self.u8Rand(&.{ 256, 1024, 128 }),
                    .gu_s = try self.f32Const(&.{ 256, 8, 1024 }, 0.0015),
                    .gu_s_enb = try self.f32Const(&.{ 256, 1024, 8 }, 0.0015),
                    .dn_w = try self.u8Rand(&.{ 256, 2048, 256 }),
                    .dn_m = try self.u8Rand(&.{ 256, 2048, 32 }),
                    .dn_s = try self.f32Const(&.{ 256, 2, 2048 }, 0.0015),
                    .dn_s_enb = try self.f32Const(&.{ 256, 2048, 2 }, 0.0015),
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
    .{ .name = "all, dense attention", .layers = 2, .ple = true },
    .{ .name = "all, dense to sparse", .layers = 2, .ple = true, .pos = 2044 },
    .{ .name = "all, first sparse token", .layers = 2, .ple = true, .pos = 2051 },
    .{ .name = "all, 17786 tokens", .layers = 2, .ple = true, .pos = 17786 },
};

const RUNS = 10;
/// Plain decode uses sparse attention from this many tokens on.
const SPARSE_FROM = 2052;

/// True if the step runs expert kernels that are known not to have decode's bits.
fn isOpen(kind: Experts, shape: step_kernels.Shape, rows: u32) bool {
    return !step_kernels.choose(if (kind == .hint8) .hint8 else .hint4l, shape, rows).?.experts.equalsDecode();
}

/// The largest step whose kernels all have decode's bits.
fn mostRows(kind: Experts) u32 {
    var rows: u32 = 2;
    while (rows < 8 and !isOpen(kind, .line, rows + 1) and !isOpen(kind, .tree, rows + 1)) rows += 1;
    return rows;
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

const Parts = struct {
    hc_attn: mw.HcTensorBlock,
    hc_mlp: mw.HcTensorBlock,
    mixer: mw.HcTensorBlock,
    gdn: mw.GdnTensorBlock,
    full: mw.FullAttnTensorBlock,
    moe: mw.MoeTensorBlock,
    ple: mw.PleLayerTensors,
    embed: qs.Tensor,
    lm_head: mw.LinearTensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,

    fn init(m: Model, ctx: *qs.Context, kind: Experts) !Parts {
        return .{
            .hc_attn = try m.hc(true),
            .hc_mlp = try m.hc(true),
            .mixer = try m.hc(false),
            .gdn = try m.gdn(),
            .full = try m.full(),
            .moe = try m.moe(ctx, kind),
            .ple = try m.ple(),
            .embed = try m.bf16(&.{ VOCAB, 2048 }, 0, 0.5),
            .lm_head = try m.h8(VOCAB, 2048, 0.0006),
            .q_scale = try m.bf16(&.{1}, 1.0 / 128.0, 0),
            .k_scale = try m.bf16(&.{1}, 1.0 / @sqrt(128.0), 0),
        };
    }

    /// The caller frees the result with `deinit`.
    fn loaded(p: *const Parts, alloc: std.mem.Allocator, n_layers: usize, table: ?qs.Tensor) !mw.LoadedQwen4Weights {
        const layers = try alloc.alloc(mw.LayerTensors, n_layers);
        layers[0] = .{ .hc_attn = p.hc_attn, .hc_mlp = p.hc_mlp, .attn = .{ .linear = p.gdn }, .moe = p.moe, .ple = if (table != null) p.ple else null };
        if (n_layers > 1) layers[1] = .{ .hc_attn = p.hc_attn, .hc_mlp = p.hc_mlp, .attn = .{ .full = p.full }, .moe = p.moe };
        return .{
            .allocator = alloc,
            .prefix = "model",
            .active_route = .hint8,
            .embed_tokens = .{ .bf16 = p.embed },
            .lm_head = p.lm_head,
            .final_mixer = p.mixer,
            .layers = layers,
            .gdn_q_scale_bf16 = p.q_scale,
            .gdn_k_scale_bf16 = p.k_scale,
            .ple_table = table,
            .ple_format = .bf16,
            .ple_row_bytes = 256,
        };
    }
};

fn configFor(n_layers: usize, ple: bool) qwen4.config.Config {
    return qwen4.served_model.withServedSizes(.{
        .vocab_size = VOCAB,
        .num_hidden_layers = @intCast(n_layers),
        .max_position_embeddings = CTX_WIN,
        .full_attention_interval = 2, // layer 0 is GDN, layer 1 is full attention
        .has_ple = ple,
        .ple_layer_idx = 0,
        .ple_conv_kernel = 4,
        .ple = .{ .ngram_size = 3, .heads_per_ngram = 4, .ngram_vocab_size_base = 1024, .divisible_by = 512, .split_parts = 1, .seed = 10007 },
        .gdn_state_f32 = false,
        // The config reader sets this flag for the served HINT8 pack too.
        .hint8 = .{ .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
    });
}

fn pleTable(a: *qs.Arena, r: std.Random, nh: *const qwen4.ple_hash.NgramHash) !qs.Tensor {
    const pages: i32 = @intCast((@as(usize, @intCast(nh.total_rows)) * 256 + 4095) / 4096);
    const t = try a.allocTensor(&.{ pages, 512 }, .uint64);
    for (std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(t.hostSlice(u64).?))) |*x| x.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.5);
    return t;
}

fn runAll(kind: Experts) !void {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    var w_arena = try ctx.createArena(if (kind == .hint8) 1400 * 1024 * 1024 else 1000 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try ctx.createArena(256 * 1024 * 1024);
    defer s_arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x84_1000);
    const m: Model = .{ .a = &w_arena, .r = prng.random() };

    const parts = try Parts.init(m, &ctx, kind);

    var pristine = try Slot.init(&s_arena);
    for (pristine.live()) |t| fillBf16(t, m.r, 0, 0.3);
    var work = try Slot.init(&s_arena);

    var failed = false;
    var equal: usize = 0;
    var refused: usize = 0;
    for (variants) |v| {
        const cfg = configFor(v.layers, v.ple);
        const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, 3, 4, 1024, 512, 10007, 0, cfg.ngram_eos);
        const nh_opt: ?*const qwen4.ple_hash.NgramHash = if (v.ple) &nh else null;
        const table = if (v.ple) try pleTable(&s_arena, m.r, &nh) else null;
        var weights = try parts.loaded(alloc, v.layers, table);
        defer weights.deinit();

        const caps = fd.FastWeightCaps.fromWeights(&weights, true);
        const bytes = fd.computeExecutorScratchBytesWithCaps(cfg, .hint8, CTX_WIN, 8, 8, 32, 16, 128, 512, PLE_EMB, 4, v.ple, nh.n_heads, caps);
        var sc = try ctx.createArena(@intCast(bytes));
        defer sc.deinit();

        const Run = struct {
            fn plain(c: *qs.Context, a: *qs.Arena, w: *const mw.LoadedQwen4Weights, cf: qwen4.config.Config, st: *fd.SlotDataflowState, n: ?*const qwen4.ple_hash.NgramHash, tok: u32, out: *[VOCAB]u16) !void {
                var tel: qwen4.call_telemetry.CallTelemetry = .{};
                _ = try fd.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(c), a, w, cf, .hint8, .decode_batch, &.{tok}, st, true, null, n, &tel);
                for (out, st.logits_f32.hostSlice(f32).?[0..VOCAB]) |*o, l| o.* = qs.f32ToBf16(l);
            }
        };

        // Drafts in a line, 2..8 rows, then branching drafts of 3..8 rows whose path 0, 2, 5, 7 is compared.
        const line_path = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
        for ([_]step_kernels.Shape{ .line, .tree }) |shape| {
            const path: []const usize = if (shape == .line) &line_path else &branch_path;
            var alone: [8][VOCAB]u16 = undefined;
            {
                var st = work.state(&pristine, v.pos, v.ple, false);
                for (path, alone[0..path.len]) |node, *o| try Run.plain(&ctx, &sc, &weights, cfg, &st, nh_opt, tokens[node], o);
            }
            for (if (shape == .line) 2 else 3..tokens.len + 1) |n| {
                const parents: []const i16 = if (shape == .line) &chain else &branching;
                const tree = try qwen4.spec_tree.SpecTree.fromNodes(tokens[0..n], parents[0..n]);
                if (crosses(v, tree.max_depth + 1)) {
                    var st = work.state(&pristine, v.pos, v.ple, true);
                    var tel: qwen4.call_telemetry.CallTelemetry = .{};
                    try std.testing.expectError(error.VerifyUnsupported, fd.executeForwardStepTree(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &sc, &weights, cfg, .hint8, .tree_verify, tokens[0..n], &tree, &st, true, null, nh_opt, &tel));
                    refused += 1;
                    continue;
                }
                var first: [8 * VOCAB]f32 = undefined;
                var changed: usize = 0;
                for (0..RUNS) |run| {
                    var st = work.state(&pristine, v.pos, v.ple, true);
                    var tel: qwen4.call_telemetry.CallTelemetry = .{};
                    _ = try fd.executeForwardStepTree(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &sc, &weights, cfg, .hint8, .tree_verify, tokens[0..n], &tree, &st, true, null, nh_opt, &tel);
                    const now = st.logits_f32.hostSlice(f32).?[0 .. n * VOCAB];
                    if (run == 0) {
                        @memcpy(first[0..now.len], now);
                    } else if (!std.mem.eql(u8, std.mem.sliceAsBytes(first[0..now.len]), std.mem.sliceAsBytes(now))) changed += 1;
                }
                var c: Count = .{};
                for (path, 0..) |node, i| {
                    if (node < n) try c.add(&alone[i], first[node * VOCAB ..][0..VOCAB]);
                }
                equal += @intFromBool(changed == 0 and c.bad == 0);
                if (changed == 0 and c.bad == 0) continue;
                const open = isOpen(kind, shape, @intCast(n));
                if (changed > 0 or !open) failed = true;
                std.debug.print("[step row invariance] {s} {s}, {s}, {d} rows: {d} of {d} logits differ, largest {d}, {d} of {d} repeats changed{s}\n", .{
                    @tagName(kind), v.name, @tagName(shape), n, c.bad, c.total, c.max_abs, changed, RUNS - 1, if (open) " (known, #84)" else "",
                });
            }
        }
    }
    std.debug.print("[step row invariance] {s}: {d} kinds of step have decode's bits, {d} that cross 2052 tokens are refused\n", .{ @tagName(kind), equal, refused });
    try std.testing.expect(!failed);
}

const ROUNDS = 120;

/// Bf16 values in rows `first..first + rows` of width `w` that differ.
fn differing(a: qs.Tensor, b: qs.Tensor, first: usize, rows: usize, w: usize) usize {
    var bad: usize = 0;
    for (a.hostSlice(u16).?[first * w ..][0 .. rows * w], b.hostSlice(u16).?[first * w ..][0 .. rows * w]) |x, y| bad += @intFromBool(x != y);
    return bad;
}

const StateDiff = struct { name: []const u8, bad: usize };

/// Every value that a later step can read.
fn compareStates(a: *const fd.SlotDataflowState, b: *const fd.SlotDataflowState) [9]StateDiff {
    const st = struct {
        fn gdn(s: *const fd.SlotDataflowState) qs.Tensor {
            return if (s.gdnBufIdx(0) == 1) s.gdn_states_alt.?[0].raw else s.gdn_states[0].raw;
        }
        fn conv(s: *const fd.SlotDataflowState) qs.Tensor {
            return if (s.gdnBufIdx(0) == 1) s.gdn_conv_states_alt.?[0] else s.gdn_conv_states[0];
        }
    };
    const has_attn = a.qsa_nb_cached[0] == b.qsa_nb_cached[0] and a.qsa_k_tail_lens[0] == b.qsa_k_tail_lens[0];
    const pos: usize = a.kv_pos;
    return .{
        .{ .name = "cursors", .bad = @as(usize, @intFromBool(a.kv_pos != b.kv_pos)) + @intFromBool(!has_attn) },
        .{ .name = "n-gram context", .bad = @intFromBool(!std.mem.eql(u32, a.ple_prev_toks[0..2], b.ple_prev_toks[0..2])) },
        .{ .name = "GDN state", .bad = differing(st.gdn(a), st.gdn(b), 0, 32 * 128, 128) },
        .{ .name = "GDN conv state", .bad = differing(st.conv(a), st.conv(b), 0, 3, 8192) },
        .{ .name = "KV keys", .bad = differing(a.kv_k_caches[0], b.kv_k_caches[0], 0, pos, 256) + differing(a.kv_k_caches[0], b.kv_k_caches[0], CTX_WIN, pos, 256) },
        .{ .name = "KV values", .bad = differing(a.kv_v_caches[0], b.kv_v_caches[0], 0, pos, 256) + differing(a.kv_v_caches[0], b.kv_v_caches[0], CTX_WIN, pos, 256) },
        .{ .name = "block pool", .bad = differing(a.qsa_k_pools[0], b.qsa_k_pools[0], 0, a.qsa_nb_cached[0], 128) },
        .{ .name = "block tail", .bad = differing(a.qsa_k_raw_tails[0], b.qsa_k_raw_tails[0], 0, a.qsa_k_tail_lens[0], 128) },
        .{ .name = "PLE conv state", .bad = if (a.ple_conv_state) |x| differing(x, b.ple_conv_state.?, 0, 9, 8192) else 0 },
    };
}

/// Gives the drafted slot the state of the plain slot, so that one difference is reported once.
fn resync(from: *const fd.SlotDataflowState, to: *fd.SlotDataflowState) void {
    const src = [_]qs.Tensor{ from.gdn_states[0].raw, from.gdn_states_alt.?[0].raw, from.gdn_conv_states[0], from.gdn_conv_states_alt.?[0], from.kv_k_caches[0], from.kv_v_caches[0], from.qsa_k_pools[0], from.qsa_k_raw_tails[0], from.ple_conv_state.? };
    const dst = [_]qs.Tensor{ to.gdn_states[0].raw, to.gdn_states_alt.?[0].raw, to.gdn_conv_states[0], to.gdn_conv_states_alt.?[0], to.kv_k_caches[0], to.kv_v_caches[0], to.qsa_k_pools[0], to.qsa_k_raw_tails[0], to.ple_conv_state.? };
    for (src, dst) |s, d| @memcpy(d.hostSlice(u16).?, s.hostSlice(u16).?);
    to.gdn_buf_idx = from.gdn_buf_idx;
}

fn bestToken(logits: []const f32) u32 {
    var best: usize = 0;
    for (logits, 0..) |v, i| {
        if (v > logits[best]) best = i;
    }
    return @intCast(best);
}

/// Random drafts with random accepted paths, through the executor's own check and commit, next to plain decode of the
/// accepted tokens. After every commit the two slots must hold the same state, bit for bit. A different sum order in one
/// kernel shows in about one of a hundred rounds only, so the rounds must be many and their tokens random.
/// `reuse`: after each start, a draft round is left without its commit, the slot is reset, and a second request with a
/// prompt of 9 to 16 rows runs in it.
fn runCommits(kind: Experts, starts: []const u32, reuse: bool) !void {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    var owner = &ctx; // the executor takes the context over below
    defer owner.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    var w_arena = try ctx.createArena(if (kind == .hint8) 1400 * 1024 * 1024 else 1000 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try ctx.createArena(384 * 1024 * 1024);
    defer s_arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x84_2000);
    const r = prng.random();
    const m: Model = .{ .a = &w_arena, .r = r };
    const parts = try Parts.init(m, &ctx, kind);

    const cfg = configFor(2, true);
    const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, 3, 4, 1024, 512, 10007, 0, cfg.ngram_eos);
    var weights = try parts.loaded(alloc, 2, try pleTable(&s_arena, r, &nh));
    defer weights.deinit();
    const caps = fd.FastWeightCaps.fromWeights(&weights, true);
    const bytes = fd.computeExecutorScratchBytesWithCaps(cfg, .hint8, CTX_WIN, 16, 16, 32, 16, 128, 512, PLE_EMB, 4, true, nh.n_heads, caps);
    var scratch_arena = try ctx.createArena(@intCast(bytes));
    defer scratch_arena.deinit();

    // A literal, never `undefined` with fields set one by one: a new field takes its default here or does not compile.
    var exec: qwen4.metal_executor.MetalExecutor = .{
        .allocator = alloc,
        .cfg = cfg,
        .active_route = .hint8,
        .context_window = CTX_WIN,
        .prefill_chunk = 1024,
        .max_concurrent = 2,
        .ctx = ctx,
        .memory = try .init(16384, true),
        .weights_arena = w_arena,
        .state_arena = s_arena,
        .scratch_arena = scratch_arena,
        .weights = weights,
        .slot_states = &.{},
        .step_log_count = 1000, // no timing lines
        .verify_ready = true,
    };
    owner = &exec.ctx;

    var pristine = try Slot.init(&s_arena);
    for (pristine.live()) |t| fillBf16(t, r, 0, 0.3);
    var plain_slot = try Slot.init(&s_arena);
    var draft_slot = try Slot.init(&s_arena);

    var failed = false;
    var commits: usize = 0;
    var branched: usize = 0;
    var partial: usize = 0;
    for (starts, 0..) |pos, si| {
        var slots = [_]fd.SlotDataflowState{ plain_slot.state(&pristine, pos, true, false), draft_slot.state(&pristine, pos, true, true) };
        exec.slot_states = &slots;
        const plain = &slots[0];
        const drafted = &slots[1];
        for (0..if (reuse) 2 * ROUNDS else ROUNDS) |round| {
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            if (round == ROUNDS) {
                const left = try qwen4.spec_tree.SpecTree.fromNodes(tokens[0..6], EDGE_TREES[si % EDGE_TREES.len][0..6]);
                var none: [8]u32 = undefined;
                _ = try exec.verifySpeculativeTree(1, &left, &none, &nh, &tel);
                // The other slot gets NaN in all its buffers, so a read of old contents shows.
                for (plain_slot.live()) |t| @memset(t.hostSlice(u16).?, 0x7FC0);
                for (&slots, 0..) |*s, i| {
                    exec.resetSlotStateForce(@intCast(i));
                    var t: qwen4.call_telemetry.CallTelemetry = .{};
                    var prompt: [16]u32 = undefined;
                    for (&prompt, 0..) |*x, xi| x.* = @intCast((xi * 37 + si * 5 + 11) % VOCAB);
                    _ = try fd.executeForwardStep(exec.fcCtx(), &exec.scratch_arena, &exec.weights, cfg, .hint8, .prefill, prompt[0 .. 9 + si % 8], s, true, null, &nh, &t);
                }
                for (compareStates(plain, drafted)) |d| {
                    if (d.bad == 0) continue;
                    failed = true;
                    std.debug.print("[commit state] {s}, a second request after one at {d} tokens, prompt of {d} rows: {s}: {d} values differ\n", .{ @tagName(kind), pos, 9 + si % 8, d.name, d.bad });
                }
            }
            const most = @min(exec.maxDraftAt(drafted.kv_pos), if (reuse) 7 else mostRows(kind) - 1);
            if (most == 0) {
                const tok = [_]u32{r.uintLessThan(u32, VOCAB)};
                for (&slots) |*s| {
                    var t: qwen4.call_telemetry.CallTelemetry = .{};
                    _ = try fd.executeForwardStep(exec.fcCtx(), &exec.scratch_arena, &exec.weights, cfg, .hint8, .decode_batch, &tok, s, true, null, &nh, &t);
                }
                continue;
            }
            const n = 2 + r.uintLessThan(usize, most);
            var toks: [8]u32 = undefined;
            var parents: [8]i16 = undefined;
            const line = round % 3 == 0;
            for (toks[0..n], parents[0..n], 0..) |*t, *p, i| {
                t.* = r.uintLessThan(u32, VOCAB);
                p.* = if (i == 0) -1 else if (line) @intCast(i - 1) else @intCast(r.uintLessThan(usize, i));
            }
            const tree = try qwen4.spec_tree.SpecTree.fromNodes(toks[0..n], parents[0..n]);

            // The accepted path ends at a random node.
            const last = r.uintLessThan(usize, n);
            const k: usize = @as(usize, tree.depths[last]) + 1;
            var path: [8]u32 = undefined;
            var path_toks: [8]u32 = undefined;
            var node: i16 = @intCast(last);
            var i = k;
            while (i > 0) : (node = parents[@intCast(node)]) {
                i -= 1;
                path[i] = @intCast(node);
                path_toks[i] = toks[@intCast(node)];
            }

            var picks: [8]u32 = undefined;
            var out_ptrs: [8]?[]const f32 = @splat(null);
            const check_f32_logits = (round % 2 == 1);
            if (check_f32_logits) {
                _ = try exec.verifySpeculativeTreeLogits(1, &tree, out_ptrs[0..n], &nh, &tel);
            } else {
                _ = try exec.verifySpeculativeTree(1, &tree, &picks, &nh, &tel);
            }
            const from = drafted.kv_pos;
            var wrong_rows: usize = 0;
            var first_wrong: u32 = 99;
            for (path_toks[0..k], path[0..k]) |tok, row| {
                var t: qwen4.call_telemetry.CallTelemetry = .{};
                _ = try fd.executeForwardStep(exec.fcCtx(), &exec.scratch_arena, &exec.weights, cfg, .hint8, .decode_batch, &.{tok}, plain, true, null, &nh, &t);
                const want = plain.logits_f32.hostSlice(f32).?[0..VOCAB];
                const mismatch = if (check_f32_logits) blk_m: {
                    const got = out_ptrs[row] orelse return error.MissingVerifyLogits;
                    break :blk_m !std.mem.eql(u32, @ptrCast(want), @ptrCast(got));
                } else bestToken(want) != picks[row];
                if (mismatch) {
                    wrong_rows += 1;
                    first_wrong = @min(first_wrong, row);
                }
            }
            try exec.commitSpeculativeTree(1, @intCast(k - 1), path_toks[0..k], path[0..k], &nh, &tel);
            commits += 1;
            branched += @intFromBool(!qwen4.spec_decode.isSequentialPrefix(path[0..k]));
            partial += @intFromBool(k < n);

            var bad = wrong_rows;
            for (compareStates(plain, drafted)) |d| bad += d.bad;
            if (bad == 0) continue;
            failed = true;
            std.debug.print("[commit state] {s}, at {d} tokens: round {d}, {d} rows, parents {any}, path {any}: {d} rows with other logits, first {d}\n", .{ @tagName(kind), from, round, n, parents[0..n], path[0..k], wrong_rows, first_wrong });
            for (compareStates(plain, drafted)) |d| {
                if (d.bad > 0) std.debug.print("[commit state]   {s}: {d} values differ\n", .{ d.name, d.bad });
            }
            resync(plain, drafted);
        }
    }
    std.debug.print("[commit state] {s}: {d} commits, {d} partly accepted, {d} on a branch\n", .{ @tagName(kind), commits, partial, branched });
    try std.testing.expect(!failed);
    try std.testing.expect(branched > 0 and partial > 0);
}

test "commit state: check and commit against plain decode, HINT8 experts" {
    try runCommits(.hint8, &.{ 100, 2030, 4097, 17786 }, false);
}

test "commit state: check and commit against plain decode, HINT4L experts" {
    try runCommits(.hint4l, &.{ 100, 2030, 4097, 17786 }, false);
}

const COMMIT_EDGES = [_]u32{ 760, 790, 985, 1010, 1990, 2020, 4060, 4085 };

test "edges: commits over every kernel limit, a cancelled round, and a second request in the slot, HINT8 experts" {
    try runCommits(.hint8, &COMMIT_EDGES, true);
}

test "edges: commits over every kernel limit, a cancelled round, and a second request in the slot, HINT4L experts" {
    try runCommits(.hint4l, &COMMIT_EDGES, true);
}

test "step row invariance: verify step against plain decode, HINT8 experts" {
    try runAll(.hint8);
}

test "step row invariance: verify step against plain decode, HINT4L experts" {
    try runAll(.hint4l);
}

test "step row invariance: verify step against plain decode, HINT4v2 experts" {
    try runAll(.hint4v2);
}

// Edges of the serving rules (#208): the tests above start at a few token counts and use one tree. These start on both
// sides of every limit at which a step changes its kernels, and compare every node of many trees.

const EDGE_TREES = [_][8]i16{
    .{ -1, 0, 1, 2, 3, 4, 5, 6 }, // a line
    .{ -1, 0, 0, 0, 0, 0, 0, 0 }, // seven drafts of one token
    .{ -1, 0, 1, 1, 1, 1, 1, 1 }, // one draft, then six next to each other
    .{ -1, 0, 1, 2, 3, 4, 5, 0 }, // a line, and a late second first draft
    .{ -1, 0, 1, 0, 3, 0, 5, 0 }, // pairs
    .{ -1, 0, 0, 1, 2, 3, 4, 5 }, // two lines in turns
    .{ -1, 0, 0, 0, 3, 4, 5, 6 }, // the last of three first drafts goes on
};

/// 800: dense attention changes its kernel for 2 to 4 rows. 1024: it needs a second pass. 2052: sparse attention starts.
const EDGE_STARTS = [_]u32{
    1,    3,    8,    255,  256,  791,  792,  795,  796,  797,  798,  799,  800,  801,  1016, 1017, 1020, 1021, 1022, 1023,
    1024, 1025, 1027, 2040, 2043, 2047, 2048, 2049, 2052, 2053, 4088, 4091, 4092, 4093, 4094, 4095, 4096, 8191, 8192,
};

const Edge = struct {
    ctx: qs.Context,
    w_arena: qs.Arena,
    s_arena: qs.Arena,
    sc: qs.Arena,
    cfg: qwen4.config.Config,
    nh: qwen4.ple_hash.NgramHash,
    weights: mw.LoadedQwen4Weights,
    pristine: Slot,
    a: Slot,
    b: Slot,

    /// `chunk`: the most rows of one prompt step.
    fn init(self: *Edge, alloc: std.mem.Allocator, kind: Experts, chunk: u32) !void {
        self.ctx = try qs.Context.init(alloc);
        errdefer self.ctx.deinit();
        if (self.ctx.dev.vt.kind != .metal or !self.ctx.dev.info.supportsNax()) return error.SkipZigTest;
        try qwen4.metal_executor.registerServedMetallib(self.ctx.dev);
        self.w_arena = try self.ctx.createArena(if (kind == .hint8) 1400 * 1024 * 1024 else 1000 * 1024 * 1024);
        errdefer self.w_arena.deinit();
        self.s_arena = try self.ctx.createArena(384 * 1024 * 1024);
        errdefer self.s_arena.deinit();
        var prng = std.Random.DefaultPrng.init(0x208_1000);
        const m: Model = .{ .a = &self.w_arena, .r = prng.random() };
        const parts = try Parts.init(m, &self.ctx, kind);
        self.pristine = try Slot.init(&self.s_arena);
        for (self.pristine.live()) |t| fillBf16(t, m.r, 0, 0.3);
        self.a = try Slot.init(&self.s_arena);
        self.b = try Slot.init(&self.s_arena);
        self.cfg = configFor(2, true);
        self.nh = try qwen4.ple_hash.NgramHash.init(self.cfg.vocab_size, 3, 4, 1024, 512, 10007, 0, self.cfg.ngram_eos);
        self.weights = try parts.loaded(alloc, 2, try pleTable(&self.s_arena, m.r, &self.nh));
        errdefer self.weights.deinit();
        const caps = fd.FastWeightCaps.fromWeights(&self.weights, true);
        const bytes = fd.computeExecutorScratchBytesWithCaps(self.cfg, .hint8, CTX_WIN, chunk, 16, 32, 16, 128, 512, PLE_EMB, 4, true, self.nh.n_heads, caps);
        self.sc = try self.ctx.createArena(@intCast(bytes));
    }

    fn deinit(self: *Edge) void {
        self.sc.deinit();
        self.weights.deinit();
        self.s_arena.deinit();
        self.w_arena.deinit();
        self.ctx.deinit();
    }

    fn step(self: *Edge, st: *fd.SlotDataflowState, comptime kind: @TypeOf(.decode_batch), toks: []const u32) !void {
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try fd.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&self.ctx), &self.sc, &self.weights, self.cfg, .hint8, kind, toks, st, true, null, &self.nh, &tel);
    }

    fn check(self: *Edge, st: *fd.SlotDataflowState, tree: *const qwen4.spec_tree.SpecTree, toks: []const u32) !void {
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try fd.executeForwardStepTree(qwen4.fc_dispatch.FcContext.runtimeOnly(&self.ctx), &self.sc, &self.weights, self.cfg, .hint8, .tree_verify, toks, tree, st, true, null, &self.nh, &tel);
    }
};

fn firstRow(st: *const fd.SlotDataflowState) []const f32 {
    return st.logits_f32.hostSlice(f32).?[0..VOCAB];
}

/// Everything a later step can read, and the logits of the last row.
fn hashState(st: *const fd.SlotDataflowState) u64 {
    const Hasher = struct {
        w: std.hash.Wyhash = .init(0),
        fn add(self: *@This(), t: qs.Tensor, first: usize, rows: usize, width: usize) void {
            self.w.update(std.mem.sliceAsBytes(t.hostSlice(u16).?[first * width ..][0 .. rows * width]));
        }
    };
    var h: Hasher = .{};
    const alt = st.gdnBufIdx(0) == 1;
    const pos: usize = st.kv_pos;
    h.add(if (alt) st.gdn_states_alt.?[0].raw else st.gdn_states[0].raw, 0, 32 * 128, 128);
    h.add(if (alt) st.gdn_conv_states_alt.?[0] else st.gdn_conv_states[0], 0, 3, 8192);
    for ([_]qs.Tensor{ st.kv_k_caches[0], st.kv_v_caches[0] }) |t| {
        h.add(t, 0, pos, 256);
        h.add(t, CTX_WIN, pos, 256);
    }
    h.add(st.qsa_k_pools[0], 0, st.qsa_nb_cached[0], 128);
    h.add(st.qsa_k_raw_tails[0], 0, st.qsa_k_tail_lens[0], 128);
    h.add(st.ple_conv_state.?, 0, 9, 8192);
    h.w.update(std.mem.sliceAsBytes(firstRow(st)));
    return h.w.final();
}

/// A check step from the state in `from`, every node against plain decode of its path. Returns the wrong rows.
fn compareNodes(e: *Edge, from: *const Slot, pos: u32, nodes: usize, parents: []const i16, label: []const u8) !usize {
    const tree = try qwen4.spec_tree.SpecTree.fromNodes(tokens[0..nodes], parents[0..nodes]);
    var drafted = e.b.state(from, pos, true, true);
    if (pos + 1 < SPARSE_FROM and pos + tree.max_depth + 1 >= SPARSE_FROM) {
        try std.testing.expectError(error.VerifyUnsupported, e.check(&drafted, &tree, tokens[0..nodes]));
        return 0;
    }
    try e.check(&drafted, &tree, tokens[0..nodes]);
    var got: [8 * VOCAB]f32 = undefined;
    @memcpy(got[0 .. nodes * VOCAB], drafted.logits_f32.hostSlice(f32).?[0 .. nodes * VOCAB]);

    var wrong: usize = 0;
    var seen: [8]bool = @splat(false);
    for (0..nodes) |back| {
        const leaf = nodes - 1 - back;
        if (seen[leaf]) continue;
        var path: [8]usize = undefined;
        const depth: usize = tree.depths[leaf];
        var node = leaf;
        for (0..depth + 1) |i| {
            path[depth - i] = node;
            if (i < depth) node = @intCast(parents[node]);
        }
        var plain = e.a.state(from, pos, true, false);
        for (path[0 .. depth + 1]) |n| {
            try e.step(&plain, .decode_batch, tokens[n..][0..1]);
            if (seen[n]) continue;
            seen[n] = true;
            var bad: usize = 0;
            for (firstRow(&plain), got[n * VOCAB ..][0..VOCAB]) |x, y| {
                try std.testing.expect(std.math.isFinite(x));
                bad += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
            }
            if (bad == 0) continue;
            wrong += 1;
            std.debug.print("[edges] {s}, at {d} tokens, parents {any}, row {d}: {d} of {d} logits differ from plain decode\n", .{ label, pos, parents[0..nodes], n, bad, VOCAB });
        }
    }
    return wrong;
}

fn runEdges(kind: Experts) !void {
    var e: Edge = undefined;
    try e.init(std.testing.allocator, kind, 16);
    defer e.deinit();
    var wrong: usize = 0;
    var steps: usize = 0;
    for (EDGE_STARTS) |pos| {
        for (EDGE_TREES, 0..) |parents, ti| {
            for (2..9) |n| {
                // The line in every length, the other trees with 5 and 8 rows.
                if (ti > 0 and n != 8 and n != 5) continue;
                wrong += try compareNodes(&e, &e.pristine, pos, n, &parents, @tagName(kind));
                steps += 1;
            }
        }
    }
    std.debug.print("[edges] {s}: {d} check steps, {d} wrong rows\n", .{ @tagName(kind), steps, wrong });
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

/// Whole prompts, split as the executor splits them, but without the executor: all tokens but the last in prompt steps of
/// at most 2048 rows, the last one as a decode step. Then four decode steps, and check steps from that state. All values
/// must be finite. The two printed sums cover the state and the logits after the prompt and after the last decode step;
/// the same sums on two builds mean the same bits.
fn runPrompts(kind: Experts) !void {
    const CHUNK = 2048;
    var e: Edge = undefined;
    try e.init(std.testing.allocator, kind, CHUNK);
    defer e.deinit();
    // A new slot: the state is zero, and what is never read is NaN.
    var empty = try Slot.init(&e.s_arena);
    for (empty.live()) |t| @memset(t.hostSlice(u16).?, 0x7FC0);
    for ([_]qs.Tensor{ empty.st[0].raw, empty.cv[0], empty.ple_cs }) |t| @memset(t.hostSlice(u16).?, 0);
    var after = try Slot.init(&e.s_arena);
    var r = std.Random.DefaultPrng.init(0x208_4000);
    var toks: [4100]u32 = undefined;
    for (&toks) |*t| t.* = r.random().uintLessThan(u32, VOCAB);

    var wrong: usize = 0;
    for ([_]u32{ 17, 33, 62, 63, 64, 65, 66, 127, 128, 129, 130, 511, 512, 513, 514, 1024, 1025, 2047, 2048, 2049, 2050, 2052, 2053, 2114, 4096 }) |n| {
        var st = after.state(&empty, 0, true, false);
        st.ple_conv_valid = false;
        st.ple_prev_valid = false;
        st.ple_prev_toks = @splat(0);
        var pos: u32 = 0;
        while (pos < n - 1) {
            const m = @min(n - 1 - pos, CHUNK);
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            _ = try fd.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&e.ctx), &e.sc, &e.weights, e.cfg, .hint8, .prefill, toks[pos..][0..m], &st, false, null, &e.nh, &tel);
            pos += m;
        }
        var sums: [5]u64 = undefined;
        for (&sums, 0..) |*s, i| {
            try e.step(&st, .decode_batch, toks[pos + i ..][0..1]);
            s.* = hashState(&st);
            var bad: usize = 0;
            for (firstRow(&st)) |x| bad += @intFromBool(!std.math.isFinite(x));
            const gdn = if (st.gdnBufIdx(0) == 1) after.st_alt[0].raw else after.st[0].raw;
            for (gdn.hostSlice(u16).?) |x| bad += @intFromBool(!std.math.isFinite(qs.bf16ToF32(x)));
            if (bad == 0) continue;
            wrong += 1;
            std.debug.print("[prompts] {s}, {d} tokens, decode step {d}: {d} logits or GDN state values are not finite\n", .{ @tagName(kind), n, i, bad });
        }
        std.debug.print("[prompts] {s}, {d} tokens: {x:0>16} {x:0>16}\n", .{ @tagName(kind), n, sums[0], sums[4] });
        if (st.gdnBufIdx(0) == 1) {
            @memcpy(after.st[0].raw.hostSlice(u16).?, after.st_alt[0].raw.hostSlice(u16).?);
            @memcpy(after.cv[0].hostSlice(u16).?, after.cv_alt[0].hostSlice(u16).?);
        }
        for ([_]usize{ 0, 5 }) |ti| for ([_]usize{ 4, 5, 8 }) |rows| {
            wrong += try compareNodes(&e, &after, st.kv_pos, rows, &EDGE_TREES[ti], "after a prompt");
        };
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "edges: prompt sizes around every step size, then decode and check steps, HINT8 experts" {
    try runPrompts(.hint8);
}

test "edges: prompt sizes around every step size, then decode and check steps, HINT4L experts" {
    try runPrompts(.hint4l);
}

fn runTails(kind: Experts) !void {
    var e: Edge = undefined;
    try e.init(std.testing.allocator, kind, 16);
    defer e.deinit();
    var after = try Slot.init(&e.s_arena);
    var r = std.Random.DefaultPrng.init(0x208_2000);
    var toks: [16]u32 = undefined;
    for (&toks) |*t| t.* = r.random().uintLessThan(u32, VOCAB);

    var wrong: usize = 0;
    var sums: [17]u64 = @splat(0);
    for ([_]u32{ 8, 100, 784, 790, 799, 800, 1010, 1023, 1024, 2035, 2036, 2040, 2047, 2048, 2052, 4085, 4095, 4096 }) |pos| {
        for (7..17) |m| {
            var st = after.state(&e.pristine, pos, true, false);
            try e.step(&st, .prefill, toks[0..m]);
            const hash = hashState(&st);

            var again = e.b.state(&e.pristine, pos, true, false);
            try e.step(&again, .prefill, toks[0..m]);
            if (hashState(&again) != hash) {
                wrong += 1;
                std.debug.print("[tails] {s}, {d} rows at {d} tokens: the second run differs\n", .{ @tagName(kind), m, pos });
            }

            // Row by row runs other kernels, so the logits are only close.
            var slow = e.a.state(&e.pristine, pos, true, false);
            for (0..m) |i| try e.step(&slow, .decode_batch, toks[i..][0..1]);
            var far: f32 = 0;
            var top: f32 = 0;
            for (firstRow(&slow), firstRow(&st)) |x, y| {
                try std.testing.expect(std.math.isFinite(x) and std.math.isFinite(y));
                far = @max(far, @abs(x - y));
                top = @max(top, @abs(x));
            }
            if (far > top / 2) {
                wrong += 1;
                std.debug.print("[tails] {s}, {d} rows at {d} tokens: {d:.4} away from plain decode, largest logit {d:.4}\n", .{ @tagName(kind), m, pos, far, top });
            }
            sums[m] = std.hash.Wyhash.hash(sums[m], std.mem.asBytes(&hash));

            // Drafts from the state that the tail left. `Slot.state` reads the first of the two GDN buffers.
            if (st.gdnBufIdx(0) == 1) {
                @memcpy(after.st[0].raw.hostSlice(u16).?, after.st_alt[0].raw.hostSlice(u16).?);
                @memcpy(after.cv[0].hostSlice(u16).?, after.cv_alt[0].hostSlice(u16).?);
            }
            for ([_]usize{ 0, 5 }) |ti| wrong += try compareNodes(&e, &after, st.kv_pos, 6, &EDGE_TREES[ti], "after a tail");
        }
    }
    // The same sums on two builds mean the same bits.
    for (sums[7..], 7..) |s, m| std.debug.print("[tails] {s}, {d} rows: {x:0>16}\n", .{ @tagName(kind), m, s });
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "edges: check steps on both sides of every kernel limit, all nodes of odd trees, HINT8 experts" {
    try runEdges(.hint8);
}

test "edges: check steps on both sides of every kernel limit, all nodes of odd trees, HINT4L experts" {
    try runEdges(.hint4l);
}

test "edges: prompt tails of 7 to 16 rows, then drafts, HINT8 experts" {
    try runTails(.hint8);
}

test "edges: prompt tails of 7 to 16 rows, then drafts, HINT4L experts" {
    try runTails(.hint4l);
}

// The keys and values of layer 1 depend on every output row of the GDN layer before it. The logits come after the
// attention kernels, which differ from decode's in a prompt step, so they are not compared. In strict mode every entry
// into a slow path fails the step.
test "edges: the state after a prompt piece of 2 to 12 rows is that of plain decode" {
    var e: Edge = undefined;
    try e.init(std.testing.allocator, .hint4l, 16);
    defer e.deinit();
    fd.setFallbackDebugModeForTest(.strict);
    defer fd.setFallbackDebugModeForTest(null);
    var r = std.Random.DefaultPrng.init(0x306_1000);
    var toks: [24]u32 = undefined;
    for (&toks) |*t| t.* = r.random().uintLessThan(u32, VOCAB);

    var wrong: usize = 0;
    for ([_]u32{ 0, 100, 799, 2052, 4095 }) |pos| {
        for (2..13) |first| {
            var piece = e.a.state(&e.pristine, pos, true, false);
            var plain = e.b.state(&e.pristine, pos, true, false);
            // Up to 8 rows leave the state in the other buffer pair. Every size of 9 to 12 also starts from that pair.
            const second = if (first <= 8) 9 + first % 4 else first - 7;
            for ([_]usize{ first, second }, 0..) |m, round| {
                const part = toks[round * first ..][0..m];
                try e.step(&piece, .prefill, part);
                for (part) |*t| try e.step(&plain, .decode_batch, t[0..1]);
                for (compareStates(&plain, &piece)) |d| {
                    if (d.bad == 0) continue;
                    wrong += 1;
                    std.debug.print("[pieces] {d} rows after {d}, from {d} tokens: {s}: {d} values differ\n", .{ m, round * first, pos, d.name, d.bad });
                }
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const RING = 64;

/// A DFlash2 draft model of one layer with random weights and a candidate selector, so that drafts branch.
fn draftModel(m: Model, layers: *[1]df2.DFlash2LayerWeights) !df2.DFlash2Weights {
    var cfg = df2.withServedSizes(.{
        .vocab_size = VOCAB,
        .num_hidden_layers = 1,
        .sliding_window = RING,
        .block_size = 8,
        .mask_token_id = 0,
        .num_target_layers = 2,
        .selector_top_k = 16,
    });
    cfg.target_layer_ids = @splat(0);
    cfg.target_layer_ids[1] = 1;
    const norm = try m.bf16(&.{2048}, 1.0, 0.1);
    const head_norm = try m.bf16(&.{128}, 1.0, 0.1);
    const base = try m.bf16(&.{ 2, 2, 2048 }, 0, 0.1);
    const kernel = try m.bf16(&.{ 2 * 2 * 2048 / 16, 2048 }, 0, 0.05); // the loader refuses other shapes
    layers[0] = .{
        .input_layernorm = norm,
        .post_attention_layernorm = norm,
        .qkv_proj = .{ .bf16 = try m.bf16(&.{ 2560, 2048 }, 0, 0.04) },
        .kv_proj = .{ .bf16 = try m.bf16(&.{ 512, 2048 }, 0, 0.04) },
        .o_proj = .{ .bf16 = try m.bf16(&.{ 2048, 2048 }, 0, 0.04) },
        .q_norm = head_norm,
        .k_norm = head_norm,
        .attention_conv = .{ .base_kernel = base, .kernel_projection = .{ .bf16 = kernel } },
        .gate_up_proj = .{ .bf16 = try m.bf16(&.{ 2 * 6144, 2048 }, 0, 0.04) },
        .mlp_down = .{ .bf16 = try m.bf16(&.{ 2048, 6144 }, 0, 0.04) },
        .mlp_conv = .{ .base_kernel = base, .kernel_projection = .{ .bf16 = kernel } },
    };
    return .{
        .allocator = std.testing.allocator,
        .config = cfg,
        .fc = .{ .bf16 = try m.bf16(&.{ 2048, 4096 }, 0, 0.04) },
        .hidden_norm = norm,
        .norm = norm,
        .layers = layers,
        .selector = .{
            .hidden_projection = .{ .bf16 = try m.bf16(&.{ 256, 2048 }, 0, 0.08) },
            .predecessor_codebook = try m.bf16(&.{ VOCAB, 256 }, 0, 0.15),
            .successor_codebook = try m.bf16(&.{ VOCAB, 256 }, 0, 0.15),
        },
    };
}

/// The 2-bit copy of the LM head that the selector needs.
fn q2Head(a: *qs.Arena, ctx: *qs.Context, head: mw.LinearTensor) !@typeInfo(@FieldType(mw.LoadedQwen4Weights, "lm_head_q2")).optional.child {
    const w_q = try a.allocTensor(&.{ VOCAB, 512 }, .uint8);
    const w_s = try a.allocTensor(&.{ VOCAB, 32 }, .float16);
    const w_b = try a.allocTensor(&.{ VOCAB, 32 }, .float16);
    const mask = try a.allocTensor(&.{1}, .uint8);
    mask.hostSlice(u8).?[0] = 0;
    var s = try qwen4.routes.gpu_step.StepScope.begin(ctx, null);
    errdefer s.abort();
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_nax_int8.q2_lm_head.hint8_to_q2_bundle);
    try turbonax_nax_int8.q2_lm_head.encodeHint8ToQ2WithPso(&s.enc, pso, .{ .n_rows = VOCAB, .k_dim = 2048 }, head.hint8.w_q, head.hint8.w_s, w_q, w_s, w_b);
    _ = try s.commitAndWait();
    return .{ .wq_q2 = w_q, .ws_q2 = w_s, .wb_q2 = w_b, .suppress_mask = mask, .vocab = VOCAB, .k_dim = 2048 };
}

/// Fills the scratch memory with NaN, so that a step that reads what it did not write fails.
fn dirtyScratch(exec: *qwen4.metal_executor.MetalExecutor) void {
    const buf = exec.scratch_arena.buf;
    @memset(buf.ptr.?[0..buf.len], 0xff);
}

/// Served DFlash2 rounds: the selector drafts a tree, a check step runs it, and one command commits the accepted path
/// and drafts the next tree. Next to it plain decode of the accepted tokens. After every round both slots must hold the
/// same state. The accepted path is in turn the root alone, a random node, and the deepest leaf. Just before 2052 tokens
/// no draft fits, and a plain step comes between the rounds.
fn runSelectorTrees(kind: Experts) !void {
    const min_w = "MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W";
    // Trees as large as allowed: the selector otherwise stops at 3 nodes with random weights.
    _ = setenv(min_w, "8", 1);
    defer _ = unsetenv(min_w);

    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    var owner = &ctx; // the executor takes the context over below
    defer owner.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    var w_arena = try ctx.createArena(if (kind == .hint8) 1600 * 1024 * 1024 else 1200 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try ctx.createArena(384 * 1024 * 1024);
    defer s_arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x208_5000);
    const r = prng.random();
    const m: Model = .{ .a = &w_arena, .r = r };
    const parts = try Parts.init(m, &ctx, kind);
    var df2_layers: [1]df2.DFlash2LayerWeights = undefined;
    const df2_weights = try draftModel(m, &df2_layers);

    const cfg = configFor(2, true);
    const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, 3, 4, 1024, 512, 10007, 0, cfg.ngram_eos);
    var weights = try parts.loaded(alloc, 2, try pleTable(&s_arena, r, &nh));
    defer weights.deinit();
    weights.lm_head_q2 = try q2Head(&w_arena, &ctx, weights.lm_head);
    const caps = fd.FastWeightCaps.fromWeights(&weights, true);
    const trunk_bytes = fd.computeExecutorScratchBytesWithCaps(cfg, .hint8, CTX_WIN, 16, 16, 32, 16, 128, 512, PLE_EMB, 4, true, nh.n_heads, caps);
    const draft_bytes = df2.maxDraftScratchBytes(df2_weights.config, .of(&df2_weights), cfg.vocab_size) + 32 * 1024 * 1024;
    var scratch_arena = try ctx.createArena(@intCast(@max(trunk_bytes, draft_bytes)));
    defer scratch_arena.deinit();

    var rings_k: [2][1]qs.Tensor = undefined;
    var rings_v: [2][1]qs.Tensor = undefined;
    var taps: [2][2]qs.Tensor = undefined;
    var df2_slots: [2]df2.DFlash2SlotState = undefined;
    for (&df2_slots, 0..) |*s, i| {
        rings_k[i][0] = try s_arena.allocTensor(&.{ 2, RING, 128 }, .bfloat16);
        rings_v[i][0] = try s_arena.allocTensor(&.{ 2, RING, 128 }, .bfloat16);
        for (&taps[i]) |*t| t.* = try s_arena.allocTensor(&.{ RING, 2048 }, .bfloat16);
        s.* = .{ .k_rings = &rings_k[i], .v_rings = &rings_v[i], .prefill_taps = &taps[i], .ring_cap = RING, .sliding_window = RING };
    }

    var exec: qwen4.metal_executor.MetalExecutor = .{
        .allocator = alloc,
        .cfg = cfg,
        .active_route = .hint8,
        .context_window = CTX_WIN,
        .prefill_chunk = 1024,
        .max_concurrent = 2,
        .ctx = ctx,
        .memory = try .init(16384, true),
        .weights_arena = w_arena,
        .state_arena = s_arena,
        .scratch_arena = scratch_arena,
        .weights = weights,
        .slot_states = &.{},
        .dflash2 = df2_weights,
        .dflash2_slots = &df2_slots,
        .dflash2_layer_shift = 0,
        .step_log_count = 1000, // no timing lines
        .verify_ready = true,
    };
    owner = &exec.ctx;
    try std.testing.expect(exec.usesDFlash2SelectorTree());

    var pristine = try Slot.init(&s_arena);
    for (pristine.live()) |t| fillBf16(t, r, 0, 0.3);
    var plain_slot = try Slot.init(&s_arena);
    var draft_slot = try Slot.init(&s_arena);
    var verify_taps: [2]qs.Tensor = undefined;
    for (&verify_taps) |*t| t.* = try s_arena.allocTensor(&.{ 8, 2048 }, .bfloat16);

    var wrong: usize = 0;
    var sizes: [9]usize = @splat(0);
    var ends: [3]usize = @splat(0);
    var branched: usize = 0;
    var plain_steps: usize = 0;
    for ([_]u32{ 760, 790, 1010, 2010, 2030, 2044, 4085 }) |start| {
        var slots = [_]fd.SlotDataflowState{ plain_slot.state(&pristine, start, true, false), draft_slot.state(&pristine, start, true, true) };
        exec.slot_states = &slots;
        const plain = &slots[0];
        const drafted = &slots[1];
        const vc = &drafted.verify_capture.?;
        vc.dflash2_num_taps = 2;
        for (verify_taps, 0..) |t, i| vc.dflash2_taps[i] = t;
        const ds = &df2_slots[1];
        ds.reset();
        fillBf16(rings_k[1][0], r, 0, 0.3);
        fillBf16(rings_v[1][0], r, 0, 0.3);
        ds.ctx_len = RING;
        ds.base_pos = start - RING;

        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        var tree = try exec.draftSpeculativeTree(1, r.uintLessThan(u32, VOCAB), @min(7, exec.maxDraftAt(start)), &.{}, &tel);
        for (0..60) |round| {
            tel = .{};
            const from = drafted.kv_pos;
            const next_root = r.uintLessThan(u32, VOCAB);
            if (tree.len < 2) {
                // No draft fits before sparse attention starts: one plain step, through the executor.
                const tok = tree.tokens[0..1];
                dirtyScratch(&exec);
                _ = try exec.runForwardStep(1, tok, .decode_batch, true, &nh, &tel);
                var t: qwen4.call_telemetry.CallTelemetry = .{};
                _ = try fd.executeForwardStep(exec.fcCtx(), &exec.scratch_arena, &exec.weights, cfg, .hint8, .decode_batch, tok, plain, true, null, &nh, &t);
                tel = .{};
                dirtyScratch(&exec);
                tree = try exec.draftSpeculativeTree(1, next_root, @min(7, exec.maxDraftAt(drafted.kv_pos)), &.{}, &tel);
                plain_steps += 1;
                continue;
            }
            sizes[tree.len] += 1;
            branched += @intFromBool(!tree.isLinearChain());
            var rows: [8]?[]const f32 = @splat(null);
            dirtyScratch(&exec);
            _ = try exec.verifySpeculativeTreeLogits(1, &tree, rows[0..tree.len], &nh, &tel);
            var got: [8][VOCAB]f32 = undefined;
            for (got[0..tree.len], rows[0..tree.len]) |*g, x| @memcpy(g, x.?[0..VOCAB]);

            var last: usize = 0;
            if (round % 3 == 1) last = r.uintLessThan(usize, tree.len);
            if (round % 3 == 2) {
                for (0..tree.len) |i| {
                    if (tree.depths[i] >= tree.depths[last]) last = i;
                }
            }
            ends[round % 3] += 1;
            const k: usize = @as(usize, tree.depths[last]) + 1;
            var path: [8]u32 = undefined;
            var path_toks: [8]u32 = undefined;
            var node = last;
            for (0..k) |i| {
                path[k - 1 - i] = @intCast(node);
                path_toks[k - 1 - i] = tree.tokens[node];
                if (i + 1 < k) node = @intCast(tree.parents[node]);
            }

            var bad: usize = 0;
            for (path_toks[0..k], path[0..k]) |tok, row| {
                var t: qwen4.call_telemetry.CallTelemetry = .{};
                _ = try fd.executeForwardStep(exec.fcCtx(), &exec.scratch_arena, &exec.weights, cfg, .hint8, .decode_batch, &.{tok}, plain, true, null, &nh, &t);
                bad += @intFromBool(!std.mem.eql(u8, std.mem.sliceAsBytes(firstRow(plain)), std.mem.asBytes(&got[row])));
            }
            const next_most = @min(@as(u32, @intCast(2 + round % 6)), exec.maxDraftAt(from + @as(u32, @intCast(k))));
            const nodes = tree.len;
            dirtyScratch(&exec);
            tree = try exec.commitAndDraftNextTree(1, @intCast(k - 1), path_toks[0..k], path[0..k], next_root, next_most, &.{}, &nh, &tel);
            for (compareStates(plain, drafted)) |d| {
                if (d.bad == 0) continue;
                bad += 1;
                std.debug.print("[selector trees] {s}, at {d} tokens, round {d}: {s}: {d} values differ\n", .{ @tagName(kind), from, round, d.name, d.bad });
            }
            if (bad == 0) continue;
            wrong += 1;
            std.debug.print("[selector trees] {s}, at {d} tokens, round {d}: {d} nodes, path {any}\n", .{ @tagName(kind), from, round, nodes, path[0..k] });
            resync(plain, drafted);
        }
    }
    std.debug.print("[selector trees] {s}: rounds with 2 to 8 nodes {any}, {d} branched, accepted root only / random node / deepest leaf {any}, {d} plain steps between them, {d} wrong\n", .{ @tagName(kind), sizes[2..], branched, ends, plain_steps, wrong });
    try std.testing.expectEqual(@as(usize, 0), wrong);
    try std.testing.expect(branched > 0 and plain_steps > 0);
    for (sizes[3..]) |s| try std.testing.expect(s > 0);
}

test "edges: DFlash2 rounds with trees from the selector over 800 and 2048 tokens, HINT8 experts" {
    try runSelectorTrees(.hint8);
}

test "edges: DFlash2 rounds with trees from the selector over 800 and 2048 tokens, HINT4L experts" {
    try runSelectorTrees(.hint4l);
}

const pack_layout = @import("hint_pack_layout.zig");

fn fillPackedTestEntry(e: pack_layout.Entry, bytes: []u8, r: std.Random, nh: *const qwen4.ple_hash.NgramHash, packed_expert: bool) void {
    const has = struct {
        fn f(name: []const u8, part: []const u8) bool {
            return std.mem.indexOf(u8, name, part) != null;
        }
    }.f;
    if (std.mem.eql(u8, e.dtype, "I64")) {
        if (has(e.name, "layer_multipliers")) {
            @memcpy(bytes, std.mem.sliceAsBytes(nh.multipliers[0..nh.ngram_size]));
            return;
        }
        if (has(e.name, "ngram_heads_offsets")) {
            @memcpy(bytes, std.mem.sliceAsBytes(nh.offsets[0..nh.n_heads]));
            return;
        }
        if (has(e.name, "ngram_heads_vocab_sizes")) {
            @memcpy(bytes, std.mem.sliceAsBytes(nh.vocab[0..nh.n_heads]));
            return;
        }
        @memset(bytes, 0);
        return;
    }
    if (std.mem.eql(u8, e.dtype, "F32")) {
        const v: []align(1) f32 = std.mem.bytesAsSlice(f32, bytes);
        if (has(e.name, "A_log")) {
            for (v) |*x| x.* = -2.0 + (r.float(f32) - 0.5) * 2.0;
        } else {
            const scale: f32 = if (has(e.name, "input_mix_weight_down")) 0.0005 else if (has(e.name, "input_mix_weight_up")) 0.002 else if (has(e.name, "experts") and packed_expert) 0.0015 else 0.0006;
            for (v) |*x| x.* = scale;
        }
        return;
    }
    if (!std.mem.eql(u8, e.dtype, "BF16")) {
        r.bytes(bytes);
        return;
    }
    const v: []align(1) u16 = std.mem.bytesAsSlice(u16, bytes);
    if (has(e.name, "A_log")) {
        for (v) |*x| x.* = qs.f32ToBf16(-2.0 + (r.float(f32) - 0.5) * 2.0);
        return;
    }
    const center: f32 = if (has(e.name, "norm")) 1.0 else 0.0;
    const amp: f32 = if (has(e.name, "norm")) 0.2 else if (has(e.name, "embed_tokens") or has(e.name, "dt_bias")) 0.25 else if (has(e.name, "block_inject_weight")) 0.02 else if (has(e.name, "conv1d")) 0.15 else if (has(e.name, "ple_embedding")) 0.3 else if (has(e.name, "mlp.gate.weight")) 0.15 else 0.04;
    for (v) |*x| x.* = qs.f32ToBf16(center + (r.float(f32) - 0.5) * 2.0 * amp);
}

fn runPackedPackRowInvariance(
    label: []const u8,
    trunk_kind: pack_layout.TrunkKind,
    expert_kind: pack_layout.ExpertKind,
    quant_section: []const u8,
) !void {
    const alloc = std.testing.allocator;
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var spec: pack_layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = expert_kind,
        .trunk_kind = trunk_kind,
        .quant_section = quant_section,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try pack_layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    const pack = try pack_layout.model(a, spec);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
    var prng = std.Random.DefaultPrng.init(0x84_5500);
    var f = try tmp.dir.createFile(io, "model.safetensors", .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, try pack_layout.header(a, pack.entries));
    var largest: u64 = 0;
    for (pack.entries) |e| largest = @max(largest, pack_layout.byteLen(e));
    const buf = try a.alloc(u8, @intCast(largest));
    for (pack.entries) |e| {
        const n: usize = @intCast(pack_layout.byteLen(e));
        fillPackedTestEntry(e, buf[0..n], prng.random(), &nh, pack_layout.hasSiblingMscales(pack.entries, e.name));
        try f.writeStreamingAll(io, buf[0..n]);
    }
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);

    const test_ctx: u32 = 4096;
    var exec = try qwen4.metal_executor.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        test_ctx,
        64,
        .bf16,
        false,
        2,
        0,
        &nh,
        null,
        null,
        null,
    );
    defer exec.deinit();
    const slot1 = try exec.ensureTestSlotState(1);
    exec.step_log_count = 1000;

    // Attach read-only verify capture buffers on slot 0 (no MTP weights in synthetic pack).
    var vc_arena = try exec.ctx.createArena(64 * 1024 * 1024);
    defer vc_arena.deinit();
    var vc_pk: [2]qs.Tensor = undefined;
    var vc_pv: [2]qs.Tensor = undefined;
    var vc_pg: [2]qs.Tensor = undefined;
    var vc_ci: [2]qs.Tensor = undefined;
    for (0..2) |gi| {
        vc_pk[gi] = try vc_arena.allocTensor(&.{ 8, 16, 128 }, .float32);
        vc_pv[gi] = try vc_arena.allocTensor(&.{ 8, 32, 128 }, .float32);
        vc_pg[gi] = try vc_arena.allocTensor(&.{ 8, 32, 2 }, .float32);
        vc_ci[gi] = try vc_arena.allocTensor(&.{ 11, 8192 }, .bfloat16);
    }
    var vc_ck = [_]qs.Tensor{try vc_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
    var vc_cv = [_]qs.Tensor{try vc_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
    var vc_ckr = [_]qs.Tensor{try vc_arena.allocTensor(&.{ 8, 128 }, .bfloat16)};
    const vc_ple_cat = try vc_arena.allocTensor(&.{ 1, 17, 8192 }, .bfloat16);
    const vc_stream = try vc_arena.allocTensor(&.{ 8, 8192 }, .bfloat16);
    exec.slot_states[0].verify_capture = .{
        .gdn_pk = &vc_pk,
        .gdn_pv = &vc_pv,
        .gdn_pg = &vc_pg,
        .gdn_conv_in = &vc_ci,
        .attn_cand_k = &vc_ck,
        .attn_cand_v = &vc_cv,
        .attn_cand_kraw = &vc_ckr,
        .ple_conv_cat = vc_ple_cat,
        .verify_h_stream = vc_stream,
        .has_verify_h_stream = true,
    };
    defer exec.slot_states[0].verify_capture = null;

    // Seed slot 0 and slot 1 identically at dense (`pos=100`) and sparse (`pos=2055`) positions.
    const seedPair = struct {
        fn init(sl0: *fd.SlotDataflowState, sl1: *fd.SlotDataflowState, pos: u32, seed: u64) void {
            var rng = std.Random.DefaultPrng.init(seed);
            const r = rng.random();
            for ([_]*fd.SlotDataflowState{ sl0, sl1 }) |sl| {
                sl.kv_pos = pos;
                sl.dirty = true;
                sl.gdn_buf_idx = @splat(0);
            }
            for (sl0.gdn_states, sl1.gdn_states) |s0, s1| {
                fillBf16(s0.raw, r, 0, 0.25);
                @memcpy(s1.raw.hostSlice(u16).?, s0.raw.hostSlice(u16).?);
            }
            for (sl0.gdn_conv_states, sl1.gdn_conv_states) |c0, c1| {
                fillBf16(c0, r, 0, 0.25);
                @memcpy(c1.hostSlice(u16).?, c0.hostSlice(u16).?);
            }
            const kv_stride: usize = @intCast(sl0.kv_k_caches[0].shape[2] * 256);
            const pos_u: usize = @intCast(pos);
            for (sl0.kv_k_caches, sl1.kv_k_caches, sl0.kv_v_caches, sl1.kv_v_caches, 0..) |k0, k1, v0, v1, fi| {
                for (0..2) |hi| {
                    for (k0.hostSlice(u16).?[hi * kv_stride ..][0 .. pos_u * 256]) |*x| x.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.4);
                    for (v0.hostSlice(u16).?[hi * kv_stride ..][0 .. pos_u * 256]) |*x| x.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.4);
                    @memcpy(k1.hostSlice(u16).?[hi * kv_stride ..][0 .. pos_u * 256], k0.hostSlice(u16).?[hi * kv_stride ..][0 .. pos_u * 256]);
                    @memcpy(v1.hostSlice(u16).?[hi * kv_stride ..][0 .. pos_u * 256], v0.hostSlice(u16).?[hi * kv_stride ..][0 .. pos_u * 256]);
                }
                const nb: u32 = pos / 4;
                const tl: u32 = pos % 4;
                sl0.qsa_nb_cached[fi] = nb;
                sl1.qsa_nb_cached[fi] = nb;
                sl0.qsa_k_tail_lens[fi] = tl;
                sl1.qsa_k_tail_lens[fi] = tl;
                sl0.qsa_k_pool_q_len[fi] = 0;
                sl1.qsa_k_pool_q_len[fi] = 0;
                for (sl0.qsa_k_pools[fi].hostSlice(u16).?[0 .. @as(usize, nb) * 128]) |*x| x.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.4);
                @memcpy(sl1.qsa_k_pools[fi].hostSlice(u16).?[0 .. @as(usize, nb) * 128], sl0.qsa_k_pools[fi].hostSlice(u16).?[0 .. @as(usize, nb) * 128]);
                for (sl0.qsa_k_raw_tails[fi].hostSlice(u16).?[0 .. @as(usize, tl) * 128]) |*x| x.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.4);
                @memcpy(sl1.qsa_k_raw_tails[fi].hostSlice(u16).?[0 .. @as(usize, tl) * 128], sl0.qsa_k_raw_tails[fi].hostSlice(u16).?[0 .. @as(usize, tl) * 128]);
            }
            if (sl0.ple_conv_state) |p0| {
                fillBf16(p0, r, 0, 0.25);
                @memcpy(sl1.ple_conv_state.?.hostSlice(u16).?, p0.hostSlice(u16).?);
                sl0.ple_conv_buf_idx = 0;
                sl1.ple_conv_buf_idx = 0;
                sl0.ple_conv_valid = true;
                sl1.ple_conv_valid = true;
            }
            sl0.ple_prev_toks = .{ 33, 44, 0, 0, 0, 0, 0, 0 };
            sl1.ple_prev_toks = sl0.ple_prev_toks;
            sl0.ple_prev_valid = true;
            sl1.ple_prev_valid = true;
        }
    }.init;

    const line_path = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var total_bad: usize = 0;
    for ([_]u32{ 100, 2055 }) |pos| {
        for ([_]step_kernels.Shape{ .line, .tree }) |shape| {
            const path: []const usize = if (shape == .line) &line_path else &branch_path;
            seedPair(&exec.slot_states[0], slot1, pos, 0x9900 + pos);
            var alone: [8][VOCAB]u16 = undefined;
            for (path, alone[0..path.len]) |node, *o| {
                var tel: qwen4.call_telemetry.CallTelemetry = .{};
                _ = try fd.executeForwardStep(exec.fcCtx(), &exec.scratch_arena, &exec.weights, cfg, .hint8, .decode_batch, tokens[node .. node + 1], slot1, true, null, &nh, &tel);
                for (o, slot1.logits_f32.hostSlice(f32).?[0..VOCAB]) |*dst, l| dst.* = qs.f32ToBf16(l);
            }
            for (if (shape == .line) 2 else 3..tokens.len + 1) |n| {
                const parents: []const i16 = if (shape == .line) &chain else &branching;
                const tree = try qwen4.spec_tree.SpecTree.fromNodes(tokens[0..n], parents[0..n]);
                var tel: qwen4.call_telemetry.CallTelemetry = .{};
                // Slot 0 holds `verify_capture` (shared 1x) and runs read-only verify (never mutating live state).
                _ = try fd.executeForwardStepTree(exec.fcCtx(), &exec.scratch_arena, &exec.weights, cfg, .hint8, .tree_verify, tokens[0..n], &tree, &exec.slot_states[0], true, null, &nh, &tel);
                const got = exec.slot_states[0].logits_f32.hostSlice(f32).?[0 .. n * VOCAB];
                var c: Count = .{};
                for (path, 0..) |node, i| {
                    if (node < n) try c.add(&alone[i], got[node * VOCAB ..][0..VOCAB]);
                }
                if (c.bad > 0) {
                    total_bad += c.bad;
                    std.debug.print("[step row invariance] {s} pos={d} {s} m={d}: {d}/{d} differ (max_abs={e:.3})\n", .{
                        label, pos, @tagName(shape), n, c.bad, c.total, c.max_abs,
                    });
                }
            }
        }
    }
    std.debug.print("[step row invariance] {s}: packed trunk+experts B=2..8 diff={d}\n", .{ label, total_bad });
    try std.testing.expectEqual(@as(usize, 0), total_bad);
}

test "step row invariance: packed trunk + HINT2v2 experts (HINT4-E2-P4, B=2..8)" {
    try runPackedPackRowInvariance("HINT4-E2-P4", .hint4v2_s16d16, .hint2v2_s4d8, pack_layout.HINT4_E2_P4_SECTION);
}

test "step row invariance: packed trunk + HINT3v2 experts (HINT5-E3-P4, B=2..8)" {
    try runPackedPackRowInvariance("HINT5-E3-P4", .hint5v2_s16d16, .hint3v2_s16d16, pack_layout.HINT5_E3_P4_SECTION);
}

test "step row invariance: packed trunk + HINT4v2 experts (HINT6-E4-P4, B=2..8)" {
    try runPackedPackRowInvariance("HINT6-E4-P4", .hint6v2_s16d16, .hint4v2_s16d16, pack_layout.HINT6_E4_P4_SECTION);
}

test "step row invariance: HINT8 trunk + HINT5v2 experts (B=2..8)" {
    try runPackedPackRowInvariance("HINT8-E5", .hint8, .hint5v2_s16d16, pack_layout.HINT5V2_S16D16_SECTION);
}

test "step row invariance: HINT8 trunk + HINT6v2 experts (B=2..8)" {
    try runPackedPackRowInvariance("HINT8-E6", .hint8, .hint6v2_s16d16, pack_layout.HINT6V2_S16D16_SECTION);
}

// ── Issue #412: prompt steps on both sides of the expert & GDN row borders ──

const BorderBounds = struct {
    max_gdn0_m64_ge512: f64,
    max_gdn0_ge512: f64,
    max_gdn0_lt512: f64,
    max_state_ge512: ?f64,
    max_logits_ge512: ?f64,
};

const BorderPack = enum {
    hint8,
    hint4l,
    hint2v2,
    hint3v2,
    hint4v2,
    hint5v2,
    hint6v2,
    oq4e,

    fn route(self: BorderPack) qwen4.route.ActiveRoute {
        return if (self == .oq4e) .oq4e else .hint8;
    }

    /// The 0-ULP checks (`dec_6p5` and Layer-0 `conv[0]`) are the state-handoff proof. The
    /// relative-L2 bounds below are a record of the `#412` border limits and a blow-up guard
    /// (Layer-0 GDN and oQ4e `>=512`); later-layer HINT state/logits are printed without wide
    /// bounds because Layer-0 router split-K (`<=1023`) and `<512` BF16/INT8 expert switches
    /// amplify through 4 random layers.
    fn bounds(self: BorderPack) BorderBounds {
        return switch (self) {
            // The down projection of the hyper-connection adds its 8,192 products in 4 parts up to 1,024 rows, in 2 up
            // to 2,048 and in 1 above (`useQmmNaxSplitK` and `qmmNaxKPartitions` in turbonax's `affine_matmul.zig`,
            // lines 477 to 500 at b1ad1d69). MLX 0.33.0 has the same borders. So a cut at a multiple of 64 moves
            // layer 0 as much as any other. With 4 parts everywhere, 23 cuts left its state bit-equal (#146).
            .oq4e => .{
                .max_gdn0_m64_ge512 = 0.003,
                .max_gdn0_ge512 = 0.003,
                .max_gdn0_lt512 = 0.015,
                .max_state_ge512 = 0.06,
                .max_logits_ge512 = 0.05,
            },
            else => .{
                .max_gdn0_m64_ge512 = 0.001,
                .max_gdn0_ge512 = 0.006,
                .max_gdn0_lt512 = 0.025,
                .max_state_ge512 = null,
                .max_logits_ge512 = null,
            },
        };
    }

    fn hintSpec(self: BorderPack) ?hint_layout.Model {
        return switch (self) {
            .oq4e => null,
            .hint8 => .{
                .vocab = VOCAB,
                .layers = 4,
                .attention_every = 4,
                .experts = 256,
                .kind = .hint8,
                .trunk_kind = .hint8,
                .quant_section = hint_layout.HINT8_SECTION,
                .ple_rows = hint_layout.PLE_ROWS,
                .ple_format = .bf16,
            },
            .hint4l => .{
                .vocab = VOCAB,
                .layers = 4,
                .attention_every = 4,
                .experts = 256,
                .kind = .hint4l,
                .trunk_kind = .hint8,
                .quant_section = hint_layout.HINT4L_SECTION,
                .ple_rows = hint_layout.PLE_ROWS,
                .ple_format = .bf16,
            },
            .hint2v2 => .{
                .vocab = VOCAB,
                .layers = 4,
                .attention_every = 4,
                .experts = 256,
                .kind = .hint2v2_s4d8,
                .trunk_kind = .hint4v2_s16d16,
                .quant_section = hint_layout.HINT4_E2_P4_SECTION ++ "," ++ hint_layout.HINT4V2_PLE_SECTION,
                .ple_rows = hint_layout.PLE_ROWS,
                .ple_format = .hint4v2_s16d16,
            },
            .hint3v2 => .{
                .vocab = VOCAB,
                .layers = 4,
                .attention_every = 4,
                .experts = 256,
                .kind = .hint3v2_s16d16,
                .trunk_kind = .hint5v2_s16d16,
                .quant_section = hint_layout.HINT5_E3_P4_SECTION ++ "," ++ hint_layout.HINT4V2_PLE_SECTION,
                .ple_rows = hint_layout.PLE_ROWS,
                .ple_format = .hint4v2_s16d16,
            },
            .hint4v2 => .{
                .vocab = VOCAB,
                .layers = 4,
                .attention_every = 4,
                .experts = 256,
                .kind = .hint4v2_s16d16,
                .trunk_kind = .hint8,
                .quant_section = hint_layout.HINT4V2_S16D16_SECTION,
                .ple_rows = hint_layout.PLE_ROWS,
                .ple_format = .bf16,
            },
            .hint5v2 => .{
                .vocab = VOCAB,
                .layers = 4,
                .attention_every = 4,
                .experts = 256,
                .kind = .hint5v2_s16d16,
                .trunk_kind = .hint8,
                .quant_section = hint_layout.HINT5V2_S16D16_SECTION,
                .ple_rows = hint_layout.PLE_ROWS,
                .ple_format = .bf16,
            },
            .hint6v2 => .{
                .vocab = VOCAB,
                .layers = 4,
                .attention_every = 4,
                .experts = 256,
                .kind = .hint6v2_s16d16,
                .trunk_kind = .hint8,
                .quant_section = hint_layout.HINT6V2_S16D16_SECTION,
                .ple_rows = hint_layout.PLE_ROWS,
                .ple_format = .bf16,
            },
        };
    }
};

const BorderCut = struct {
    name: []const u8,
    cut: u32,
};

/// 2,562-token prefill prefix (> 2048 so the 1-step reference sits above every border) plus a
/// 1-token final decode step (`2,563 % 4 == 3`, so `index_tail` has 3 live rows after the step).
/// Running the prefix with `emit_logits = false` prevents `planPrefillSplit` from subtracting 1
/// from the second part, so every cut lands on the exact row count on either side of its border.
const BORDER_PREFIX_LEN: u32 = 2562;
const BORDER_TOTAL_LEN: u32 = BORDER_PREFIX_LEN + 1;
const BORDER_CUTS = [_]BorderCut{
    // GDN 12/13 (decode <=12 vs sequential 13..63)
    .{ .name = "gdn12", .cut = BORDER_PREFIX_LEN - 12 }, // 2550 (non-64) + 12
    .{ .name = "gdn13", .cut = BORDER_PREFIX_LEN - 13 }, // 2549 (non-64) + 13
    // GDN 63/64 (sequential <=63 vs WY chunk-64 >=64) & HC 64/65; non-64 and mult-64 cuts
    .{ .name = "gdn63", .cut = BORDER_PREFIX_LEN - 63 }, // 2499 (non-64) + 63
    .{ .name = "gdn64", .cut = BORDER_PREFIX_LEN - 64 }, // 2498 (non-64) + 64
    .{ .name = "hc65", .cut = BORDER_PREFIX_LEN - 65 }, // 2497 (non-64) + 65
    .{ .name = "m64_66", .cut = 2496 }, // 39*64 (mult-64) + 66
    // MoE 511/512 (hybrid BF16 <=511 vs coop INT8 >=512) & mult-64 cuts
    .{ .name = "moe511", .cut = BORDER_PREFIX_LEN - 511 }, // 2051 (non-64) + 511
    .{ .name = "moe512", .cut = BORDER_PREFIX_LEN - 512 }, // 2050 (non-64) + 512
    .{ .name = "m64_514", .cut = 2048 }, // 32*64 (mult-64) + 514 (router split-K <=1023)
    .{ .name = "m64_1282", .cut = 1280 }, // 20*64 (mult-64) + 1282 (both >=1024: router fused)
    // MoE Stage 2 1004/1005 (bm32 <=1004 vs bm64 >=1005)
    .{ .name = "s2_1004", .cut = BORDER_PREFIX_LEN - 1004 }, // 1558 (non-64) + 1004
    .{ .name = "s2_1005", .cut = BORDER_PREFIX_LEN - 1005 }, // 1557 (non-64) + 1005
    // MoE Stage 1 2048/2049 (ko32_f2 <=2048 vs ko64_f1 >=2049)
    .{ .name = "s1_2048", .cut = BORDER_PREFIX_LEN - 2048 }, // 514 (non-64) + 2048
    .{ .name = "s1_2049", .cut = BORDER_PREFIX_LEN - 2049 }, // 513 (non-64) + 2049
};

const BorderSnapshot = struct {
    gdn: [3][]u8,
    gdn_dt: [3]qs.DType,
    conv: [3][]u8,
    conv_dt: [3]qs.DType,
    kv_k: []u8,
    kv_v: []u8,
    idx_tail: []u8,
    logits: []f32,

    fn capture(a: std.mem.Allocator, sl: *const fd.SlotDataflowState, want_pos: u32) !BorderSnapshot {
        try std.testing.expectEqual(@as(usize, 3), sl.gdn_states.len);
        try std.testing.expectEqual(@as(usize, 1), sl.kv_k_caches.len);
        try std.testing.expectEqual(want_pos, sl.kv_pos);
        try std.testing.expectEqual(@as(u32, want_pos % 4), sl.qsa_k_tail_lens[0]);

        var snap: BorderSnapshot = undefined;
        for (0..3) |gi| {
            const alt = sl.gdnBufIdx(gi) == 1;
            const st_t = if (alt) sl.gdn_states_alt.?[gi].raw else sl.gdn_states[gi].raw;
            const cv_t = if (alt) sl.gdn_conv_states_alt.?[gi] else sl.gdn_conv_states[gi];
            snap.gdn[gi] = try a.dupe(u8, st_t.hostSlice(u8).?);
            snap.gdn_dt[gi] = st_t.dtype;
            snap.conv[gi] = try a.dupe(u8, cv_t.hostSlice(u8).?);
            snap.conv_dt[gi] = cv_t.dtype;
        }
        snap.kv_k = try dupeKvPrefix(a, sl.kv_k_caches[0], want_pos);
        snap.kv_v = try dupeKvPrefix(a, sl.kv_v_caches[0], want_pos);
        const tail_t = sl.qsa_k_raw_tails[0];
        const tail_row_bytes = tail_t.nbytes() / @as(usize, @intCast(tail_t.shape[0]));
        snap.idx_tail = try a.dupe(u8, tail_t.hostSlice(u8).?[0 .. @as(usize, want_pos % 4) * tail_row_bytes]);
        snap.logits = try a.dupe(f32, sl.logits_f32.hostSlice(f32).?[0..VOCAB]);
        return snap;
    }

    fn dupeKvPrefix(a: std.mem.Allocator, t: qs.Tensor, pos: u32) ![]u8 {
        const raw = t.hostSlice(u8).?;
        const heads: usize = @intCast(t.shape[1]);
        const cap: usize = @intCast(t.shape[2]);
        const head_bytes = raw.len / heads;
        const row_bytes = head_bytes / cap;
        const want_per_head = @as(usize, pos) * row_bytes;
        const out = try a.alloc(u8, heads * want_per_head);
        for (0..heads) |h| {
            @memcpy(out[h * want_per_head ..][0..want_per_head], raw[h * head_bytes ..][0..want_per_head]);
        }
        return out;
    }
};

fn relL2Bytes(ref: []const u8, got: []const u8, dt: qs.DType) !f64 {
    try std.testing.expectEqual(ref.len, got.len);
    const width: usize = if (dt == .bfloat16) 2 else 4;
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (0..ref.len / width) |i| {
        const a: f64 = if (dt == .bfloat16)
            qs.bf16ToF32(std.mem.bytesAsSlice(u16, ref)[i])
        else
            std.mem.bytesAsSlice(f32, ref)[i];
        const b: f64 = if (dt == .bfloat16)
            qs.bf16ToF32(std.mem.bytesAsSlice(u16, got)[i])
        else
            std.mem.bytesAsSlice(f32, got)[i];
        try std.testing.expect(std.math.isFinite(a) and std.math.isFinite(b));
        const d = a - b;
        err_sq += d * d;
        ref_sq += a * a;
    }
    return @sqrt(err_sq / @max(ref_sq, 1e-30));
}

fn relL2F32(ref: []const f32, got: []const f32) !f64 {
    return relL2Bytes(std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(got), .float32);
}

test "prompt-row-borders: #412 cuts across MoE (511/512, 1004/1005, 2048/2049) and GDN (12/13, 63/64) borders for all packs" {
    const gpa = std.testing.allocator;
    {
        var probe = qs.Context.init(gpa) catch |err| switch (err) {
            error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
            else => return err,
        };
        defer probe.deinit();
        if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;
    }

    var prompt: [BORDER_TOTAL_LEN]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 17 + 11) % VOCAB);

    const io = std.Io.Threaded.global_single_threaded.io();
    for (std.enums.values(BorderPack)) |pack| {
        var pack_arena = std.heap.ArenaAllocator.init(gpa);
        defer pack_arena.deinit();
        const a = pack_arena.allocator();

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = if (pack.hintSpec()) |spec| blk: {
            const p = try hint_layout.model(a, spec);
            try hint_write.writePack(io, tmp.dir, a, p, 0x4120_0000 + @as(u64, @backingInt(pack)));
            break :blk p.config_json;
        } else try oq4e_synth_pack.write(a, io, tmp.dir);
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

        var nh = try qwen4.ple_hash.NgramHash.init(
            cfg.vocab_size,
            cfg.ple.ngram_size,
            cfg.ple.heads_per_ngram,
            cfg.ple.ngram_vocab_size_base,
            512,
            (qwen4.ple_hash.PleConfig{}).seed,
            0,
            cfg.ngram_eos,
        );
        var exec = try qwen4.metal_executor.MetalExecutor.initWithOptions(
            gpa,
            model_dir,
            cfg,
            pack.route(),
            .resident,
            null,
            4096,
            4096,
            .bf16,
            false,
            1,
            0,
            &nh,
            null,
            null,
            null,
        );
        defer exec.deinit();
        exec.step_log_count = 1000;

        var tel: qwen4.call_telemetry.CallTelemetry = .{};

        // 1. Same-regime decode cut (<= 12 rows: 6 + 5 vs 11, emit_logits=false, 11 % 4 == 3):
        //    both sides run the decode regime (<= 12 rows), so every state tensor must be bit-equal.
        exec.resetSlotState(0);
        _ = try exec.runForwardStep(0, prompt[0..11], .prefill, false, &nh, &tel);
        const dec_ref = try BorderSnapshot.capture(a, &exec.slot_states[0], 11);
        exec.resetSlotState(0);
        _ = try exec.runForwardStep(0, prompt[0..6], .prefill, false, &nh, &tel);
        _ = try exec.runForwardStep(0, prompt[6..11], .prefill, false, &nh, &tel);
        const dec_got = try BorderSnapshot.capture(a, &exec.slot_states[0], 11);
        for (0..3) |gi| {
            try std.testing.expectEqualSlices(u8, dec_ref.gdn[gi], dec_got.gdn[gi]);
            try std.testing.expectEqualSlices(u8, dec_ref.conv[gi], dec_got.conv[gi]);
        }
        try std.testing.expectEqualSlices(u8, dec_ref.kv_k, dec_got.kv_k);
        try std.testing.expectEqualSlices(u8, dec_ref.kv_v, dec_got.kv_v);
        try std.testing.expectEqualSlices(u8, dec_ref.idx_tail, dec_got.idx_tail);

        // 2. Full-prefix reference (1 step of 2,562 rows + 1-token decode step for logits).
        exec.resetSlotState(0);
        _ = try exec.runForwardStep(0, prompt[0..BORDER_PREFIX_LEN], .prefill, false, &nh, &tel);
        _ = try exec.runForwardStep(0, prompt[BORDER_PREFIX_LEN..BORDER_TOTAL_LEN], .decode_batch, true, &nh, &tel);
        const ref = try BorderSnapshot.capture(a, &exec.slot_states[0], BORDER_TOTAL_LEN);

        const lim = pack.bounds();
        var ge512_gdn0: f64 = 0;
        var ge512_state: f64 = 0;
        var ge512_logits: f64 = 0;
        var lt512_gdn0: f64 = 0;
        var lt512_state: f64 = 0;
        var lt512_logits: f64 = 0;
        for (BORDER_CUTS) |c| {
            var cut_arena = std.heap.ArenaAllocator.init(gpa);
            defer cut_arena.deinit();
            const ca = cut_arena.allocator();

            exec.resetSlotState(0);
            _ = try exec.runForwardStep(0, prompt[0..c.cut], .prefill, false, &nh, &tel);
            _ = try exec.runForwardStep(0, prompt[c.cut..BORDER_PREFIX_LEN], .prefill, false, &nh, &tel);
            _ = try exec.runForwardStep(0, prompt[BORDER_PREFIX_LEN..BORDER_TOTAL_LEN], .decode_batch, true, &nh, &tel);
            const got = try BorderSnapshot.capture(ca, &exec.slot_states[0], BORDER_TOTAL_LEN);

            // Both sides > 64 rows keep layer-0 HC + in_proj_qkvz + conv in one regime: conv[0] stays bit-equal.
            const rem: u32 = BORDER_PREFIX_LEN - c.cut;
            const both_ge512 = c.cut >= 512 and rem >= 512;
            if (c.cut > 64 and rem > 64) {
                try std.testing.expectEqualSlices(u8, ref.conv[0], got.conv[0]);
            }

            var gdn_err: [3]f64 = undefined;
            var conv_err: [3]f64 = undefined;
            var cut_state: f64 = 0;
            for (0..3) |gi| {
                gdn_err[gi] = try relL2Bytes(ref.gdn[gi], got.gdn[gi], ref.gdn_dt[gi]);
                conv_err[gi] = try relL2Bytes(ref.conv[gi], got.conv[gi], ref.conv_dt[gi]);
                cut_state = @max(cut_state, @max(gdn_err[gi], conv_err[gi]));
            }
            const k_err = try relL2Bytes(ref.kv_k, got.kv_k, .bfloat16);
            const v_err = try relL2Bytes(ref.kv_v, got.kv_v, .bfloat16);
            const tail_err = try relL2Bytes(ref.idx_tail, got.idx_tail, .bfloat16);
            const log_err = try relL2F32(ref.logits, got.logits);
            cut_state = @max(cut_state, @max(k_err, @max(v_err, tail_err)));

            if (both_ge512) {
                ge512_gdn0 = @max(ge512_gdn0, gdn_err[0]);
                ge512_state = @max(ge512_state, cut_state);
                ge512_logits = @max(ge512_logits, log_err);
            } else {
                lt512_gdn0 = @max(lt512_gdn0, gdn_err[0]);
                lt512_state = @max(lt512_state, cut_state);
                lt512_logits = @max(lt512_logits, log_err);
            }

            std.debug.print(
                "[#412] pack={s:<7} grp={s} cut={s:<8} ({d}+{d}) gdn=[{d:.4},{d:.4},{d:.4}] conv=[{d:.4},{d:.4},{d:.4}] K={d:.4} V={d:.4} tail={d:.4} logits={d:.4}\n",
                .{ @tagName(pack), if (both_ge512) "ge512" else "lt512", c.name, c.cut, rem, gdn_err[0], gdn_err[1], gdn_err[2], conv_err[0], conv_err[1], conv_err[2], k_err, v_err, tail_err, log_err },
            );

            if (both_ge512) {
                const gdn0_lim = if ((c.cut % 64) == 0) lim.max_gdn0_m64_ge512 else lim.max_gdn0_ge512;
                try std.testing.expect(gdn_err[0] <= gdn0_lim);
                if (lim.max_state_ge512) |ms| try std.testing.expect(cut_state <= ms);
                if (lim.max_logits_ge512) |ml| try std.testing.expect(log_err <= ml);
            } else {
                try std.testing.expect(gdn_err[0] <= lim.max_gdn0_lt512);
            }
        }
        std.debug.print(
            "[#412-SUMMARY] pack={s:<7} gdn_dt={s} dec_6p5=bit-equal ge512=(gdn0={d:.4}/{d:.3} state={d:.4} logits={d:.4}) lt512=(gdn0={d:.4}/{d:.3} state={d:.4} logits={d:.4})\n",
            .{ @tagName(pack), @tagName(ref.gdn_dt[0]), ge512_gdn0, lim.max_gdn0_ge512, ge512_state, ge512_logits, lt512_gdn0, lim.max_gdn0_lt512, lt512_state, lt512_logits },
        );
    }
}
