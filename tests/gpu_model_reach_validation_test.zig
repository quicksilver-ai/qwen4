// SPDX-License-Identifier: Apache-2.0
//! Tight-buffer Metal Shader Validation reach test for all `qwen4_model` contracts.
//! Each argument gets its own dedicated `MTLBuffer` sized to the exact byte extent accepted by
//! `OpContract.validate` at an edge shape, run through the served `.metallib` and real `dispatch.zig`.
//!
//! LIMITATION: `MTL_SHADER_VALIDATION=1` instruments plain `device`/`constant` pointer loads and
//! stores only (no `qwen4_model` contract uses MPP). Matrix (MPP `metal::tensor<..., tensor_inline>`)
//! reads and writes are NOT seen or reported by Metal Shader Validation; do NOT rely on this for `turbonax`.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const d = @import("qwen4_model").dispatch;

extern "c" fn pipe(fds: *[2]c_int) c_int;
extern "c" fn dup(fd: c_int) c_int;
extern "c" fn dup2(oldfd: c_int, newfd: c_int) c_int;
extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
extern "c" fn close(fd: c_int) c_int;

const Pool = struct {
    ctx: *qs.Context,
    a: std.mem.Allocator,
    bufs: std.ArrayList(qs.Buffer) = .empty,

    fn deinit(self: *Pool) void {
        for (self.bufs.items) |*b| b.deinit();
        self.bufs.deinit(self.a);
    }

    fn t(self: *Pool, shape: []const i32, dt: qs.DType) !qs.Tensor {
        var elems: usize = 1;
        for (shape) |dim| elems *= @intCast(dim);
        const bytes = elems * dt.byteSize();
        var buf = try self.ctx.allocBuffer(bytes);
        errdefer buf.deinit();
        try std.testing.expectEqual(bytes, buf.len);
        if (buf.ptr) |p| @memset(p[0..bytes], 0);
        var out = try qs.Tensor.initContiguous(buf.raw, 0, buf.ptr, shape, dt);
        // Last call that can fail: from here on the pool frees the buffer.
        try self.bufs.append(self.a, buf);
        out.owner = buf.ownerHold();
        return out;
    }

    fn fill(self: *Pool, shape: []const i32, dt: qs.DType, comptime T: type, val: T) !qs.Tensor {
        const out = try self.t(shape, dt);
        @memset(out.hostSlice(T).?, val);
        return out;
    }
};

fn commitAndDetectInvalid(cb: *qs.CommandBuffer, out_buf: *[4096]u8) !struct { invalid: bool, msg: []const u8 } {
    var fds: [2]c_int = undefined;
    if (pipe(&fds) != 0) return error.PipeFailed;
    const saved = dup(2);
    if (saved < 0) {
        _ = close(fds[0]);
        _ = close(fds[1]);
        return error.DupFailed;
    }
    _ = dup2(fds[1], 2);
    _ = close(fds[1]);
    const wait_res = cb.commitAndWait();
    _ = dup2(saved, 2);
    _ = close(saved);
    var total: usize = 0;
    while (total < out_buf.len) {
        const n = read(fds[0], out_buf[total..].ptr, out_buf.len - total);
        if (n <= 0) break;
        total += @intCast(n);
    }
    _ = close(fds[0]);
    _ = try wait_res;
    const msg = out_buf[0..total];
    return .{ .invalid = std.mem.indexOf(u8, msg, "Invalid Metal usage") != null, .msg = msg };
}

fn finishClean(label: []const u8, cb: *qs.CommandBuffer, enc: *qs.Encoder) !void {
    enc.end();
    var msg_buf: [4096]u8 = undefined;
    const r = try commitAndDetectInvalid(cb, &msg_buf);
    if (r.invalid) {
        std.debug.print("MTL_SHADER_VALIDATION violation in {s}:\n{s}\n", .{ label, r.msg });
        return error.ShaderValidationViolation;
    }
}

fn fillPleParams(t: qs.Tensor, rb: i64, w_len: ?i64) void {
    const ps = t.hostSlice(i64).?;
    ps[0..9].* = .{ 3, 4, 2, 3, 9999, 128, rb, 0, 1 };
    for (0..4) |h| {
        ps[16 + h] = 5;
        ps[48 + h] = @intCast(h * 5);
    }
    if (w_len) |w| ps[80] = w;
}

test "qwen4_model: tight-buffer Metal Shader Validation covers all contracts" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    const dev = ctx.dev;
    const pc = &ctx.pipelines;
    var p: Pool = .{ .ctx = &ctx, .a = std.testing.allocator };
    defer p.deinit();

    // 0. Activation self-check: planted OOB read on served `qwen4_gpu_prefault_pages_u32` MUST report.
    {
        var short_buf = try ctx.allocBuffer(4);
        defer short_buf.deinit();
        var short_src = try qs.Tensor.initContiguous(short_buf.raw, 0, short_buf.ptr, &.{4097}, .uint32);
        short_src.owner = short_buf.ownerHold();
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try d.encodeGpuPrefaultPages(dev, pc, &enc, .{ .src_u32 = short_src, .out_sink = try p.t(&.{8}, .uint32), .num_pages = 2 });
        enc.end();
        var msg_buf: [4096]u8 = undefined;
        if (!(try commitAndDetectInvalid(&cb, &msg_buf)).invalid) return error.ShaderValidationNotActive;
    }

    // 1-2. PLE Gather Host & Device (all 5 formats = 10 graphs; hits last row 19 at exact min row_bytes).
    for ([_]struct { f: d.PleRowFormat, rb: usize }{
        .{ .f = .bf16, .rb = 256 }, .{ .f = .hint4l_g16, .rb = 72 },
        .{ .f = .hint4xl_g16_m8, .rb = 76 }, .{ .f = .q4_g32, .rb = 80 },
        .{ .f = .hint4v2_s16d16, .rb = 76 },
    }) |cf| {
        const tbl_u64: i32 = @intCast((20 * cf.rb + 7) / 8);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        const ph = try p.t(&.{80}, .int64);
        fillPleParams(ph, @intCast(cf.rb), null);
        _ = try d.encodePleGatherHost(dev, pc, &enc, .{ .table = try p.t(&.{tbl_u64}, .uint64), .toks = try p.fill(&.{ 3, 3 }, .uint32, u32, 4), .params_i64 = ph, .out = try p.t(&.{ 3, 4, 128 }, .bfloat16) }, .{ .total_tokens = 3, .n_heads = 4, .dim = 128, .ngram_sz = 3, .format = cf.f });
        const pd = try p.t(&.{81}, .int64);
        fillPleParams(pd, @intCast(cf.rb), 3);
        _ = try d.encodePleGatherDevice(dev, pc, &enc, .{ .table = try p.t(&.{tbl_u64}, .uint64), .ids_2d = try p.fill(&.{ 1, 3 }, .int32, i32, 4), .prev_hist = try p.fill(&.{ 1, 2 }, .uint32, u32, 4), .params_i64 = pd, .out = try p.t(&.{ 3, 4, 128 }, .bfloat16) }, .{ .total_tokens = 3, .n_heads = 4, .dim = 128, .ngram_sz = 3, .w_len = 3, .format = cf.f });
        try finishClean("ple_gather", &cb, &enc);
    }

    // 3-18. DFlash2 (DynConv s0/s1/RmsNorm, TargetTap x3), MoE RouteSort (BF16/F32) & RouterTopkMlx,
    //       GDN (ConvQkNorm, DecayBeta default/linear, Stock BF16/F32), PleGateSig, QkviSplit,
    //       Hint4lUnpack, GpuPrefault, GpuWriteTouch, RopeInvFreq.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        const x3 = try p.t(&.{ 1, 3, 64 }, .bfloat16);
        const bw = try p.t(&.{ 6, 64 }, .bfloat16);
        const df = try p.t(&.{ 1, 3, 6, 4 }, .bfloat16);
        _ = try d.encodeDflash2DynConv(dev, pc, &enc, .{ .x_in = x3, .base_w = bw, .dyn_flat = df, .res = null, .y_out = try p.t(&.{ 1, 3, 64 }, .bfloat16) }, .{ .b_dim = 1, .lb_dim = 3, .h_dim = 64, .ks_dim = 3, .gs_dim = 16, .stage = 0 });
        _ = try d.encodeDflash2DynConv(dev, pc, &enc, .{ .x_in = x3, .base_w = bw, .dyn_flat = df, .res = try p.t(&.{ 1, 3, 64 }, .bfloat16), .y_out = try p.t(&.{ 1, 3, 64 }, .bfloat16) }, .{ .b_dim = 1, .lb_dim = 3, .h_dim = 64, .ks_dim = 3, .gs_dim = 16, .stage = 1 });
        _ = try d.encodeDflash2DynConvRmsNorm(dev, pc, &enc, .{ .x_in = x3, .base_w = bw, .dyn_flat = df, .res = try p.t(&.{ 1, 3, 64 }, .bfloat16), .norm_w = try p.t(&.{64}, .bfloat16), .res_out = try p.t(&.{ 1, 3, 64 }, .bfloat16), .norm_out = try p.t(&.{ 1, 3, 64 }, .bfloat16) }, .{ .b_dim = 1, .lb_dim = 3, .h_dim = 64, .ks_dim = 3, .gs_dim = 16, .eps = 1e-6 });
        _ = try d.encodeDflash2DynConvRmsNormRagged(dev, pc, &enc, .{ .x_in = x3, .base_w = bw, .dyn_flat = df, .res = try p.t(&.{ 3, 64 }, .bfloat16), .req_table = try p.t(&.{ 2, 4 }, .uint32), .norm_w = try p.t(&.{64}, .bfloat16), .res_out = try p.t(&.{ 3, 64 }, .bfloat16), .norm_out = try p.t(&.{ 3, 64 }, .bfloat16) }, .{ .requests = &.{ .{ .place = 0, .row0 = 0, .rows = 1, .pos = 0 }, .{ .place = 1, .row0 = 1, .rows = 2, .pos = 5 } }, .total_rows = 3, .h_dim = 64, .ks_dim = 3, .gs_dim = 16, .eps = 1e-6 });
        for ([_]d.TargetTapMode{ .mean, .sum, .stream0 }) |m| _ = try d.encodeDflash2TargetTap(dev, pc, &enc, .{ .h_streams = try p.t(&.{ 3, 4, 64 }, .bfloat16), .tap_out = try p.t(&.{ 3, 4, 64 }, .bfloat16) }, .{ .m_rows = 3, .hc_count = 4, .h_dim = 64, .num_taps = 4, .tap_idx = 3, .mode = m });
        const r_inds = try p.fill(&.{12}, .uint32, u32, 7);
        for ([_]qs.DType{ .bfloat16, .float32 }) |rdt| _ = try d.encodeMoeRouteSort(dev, pc, &enc, .{ .r_inds = r_inds, .r_scores = try p.t(&.{12}, rdt), .expert_offsets = try p.t(&.{9}, .uint32), .token_indices = try p.t(&.{12}, .uint32), .sorted_weights = try p.t(&.{12}, .float32), .m_tokens = 3, .topk = 4, .num_experts = 8 });
        _ = try d.encodeMoeRouterTopkMlx(dev, pc, &enc, .{ .logits = try p.t(&.{ 3, 16 }, .bfloat16), .inds = try p.t(&.{12}, .uint32), .scores = try p.t(&.{12}, .bfloat16), .topk = 4 });
        _ = try d.encodeGdnConvQkNorm(dev, pc, &enc, .{ .qkv_in = try p.t(&.{2 * 576 + 512}, .bfloat16), .conv_w = try p.t(&.{ 512, 4 }, .bfloat16), .conv_state_io = try p.t(&.{ 3, 512 }, .bfloat16), .q_out = try p.t(&.{ 3, 2, 64 }, .bfloat16), .k_out = try p.t(&.{ 3, 2, 64 }, .bfloat16), .v_out = try p.t(&.{ 3, 4, 64 }, .bfloat16), .m_rows = 3, .hk = 2, .hv = 4, .dk = 64, .conv_k = 4, .eps = 1e-6, .qkv_stride = 576 });
        const db: d.GdnDecayBetaSpec = .{ .a_in = try p.t(&.{2 * 16 + 8}, .bfloat16), .b_in = try p.t(&.{2 * 16 + 16}, .bfloat16), .a_log = try p.t(&.{8}, .float32), .dt_bias = try p.t(&.{8}, .bfloat16), .g_out = try p.t(&.{ 3, 8 }, .float32), .beta_out = try p.t(&.{ 3, 8 }, .float32), .m_rows = 3, .hv = 8, .a_stride = 16, .b_stride = 16, .b_off = 8 };
        _ = try d.encodeGdnDecayBeta(dev, pc, &enc, db);
        enc.memoryBarrierBuffers();
        var db_f32 = db;
        db_f32.gate_f32 = true;
        _ = try d.encodeGdnDecayBeta(dev, pc, &enc, db_f32);
        enc.memoryBarrierBuffers();
        _ = try d.encodeGdnDecayBetaLinear(dev, pc, &enc, db);
        for ([_]qs.DType{ .bfloat16, .float32 }) |sdt| _ = try d.encodeGdnStock(dev, pc, &enc, .{ .q_in = try p.t(&.{ 3, 2, 128 }, .bfloat16), .k_in = try p.t(&.{ 3, 2, 128 }, .bfloat16), .v_in = try p.t(&.{ 3, 4, 128 }, .bfloat16), .g_in = try p.t(&.{ 3, 4 }, .float32), .beta_in = try p.t(&.{ 3, 4 }, .float32), .state_io = try p.t(&.{ 4, 128, 128 }, sdt), .y_out = try p.t(&.{ 3, 4, 128 }, .bfloat16), .m_rows = 3, .hk = 2, .hv = 4 });
        _ = try d.encodePleGateSig(dev, pc, &enc, .{ .gate_sum = try p.t(&.{ 3, 64 }, .bfloat16), .g_sig_out = try p.t(&.{ 3, 64 }, .bfloat16), .inv_sqrt_h = 0.125 });
        _ = try d.encodeQkviSplit(dev, pc, &enc, .{ .qkvi = try p.t(&.{ 3, 9856 }, .bfloat16), .q_raw = try p.t(&.{ 3, 16, 256 }, .bfloat16), .q_gate = try p.t(&.{ 3, 16, 256 }, .bfloat16), .k_raw = try p.t(&.{ 3, 2, 256 }, .bfloat16), .v_raw = try p.t(&.{ 3, 2, 256 }, .bfloat16), .qsa_qk_raw = try p.t(&.{ 3, 640 }, .bfloat16), .qsa_k_raw = try p.t(&.{ 3, 128 }, .bfloat16), .m_rows = 3 });
        _ = try d.encodeHint4lUnpackG16U64(dev, pc, &enc, .{ .w_pack = try p.t(&.{ 7, 128 }, .uint8), .m_scales = try p.t(&.{ 7, 1 }, .uint64), .q_out = try p.t(&.{ 7, 256 }, .int8), .total_rows = 7, .k_dim = 256 });
        _ = try d.encodeGpuPrefaultPages(dev, pc, &enc, .{ .src_u32 = try p.t(&.{8193}, .uint32), .out_sink = try p.t(&.{8}, .uint32), .num_pages = 3 });
        _ = try d.encodeGpuWriteTouchPages(dev, pc, &enc, .{ .dst_u32 = try p.t(&.{8193}, .uint32), .num_pages = 3 });
        _ = try d.encodeRopeInvFreqF32(dev, pc, &enc, .{ .out_f32 = try p.t(&.{35}, .float32), .theta = 10_000_000.0 });
        try finishClean("contracts_3_to_18", &cb, &enc);
    }

    // 19-32. QuantBf16ToQ4G64, Q4G64 MoE S1/S2, Argmax S1/S2, TopK S1/S2, HINT8 MoE S1/S2,
    //        PleTreeConvAdd, RowGatherBf16, KvPathGatherAppend, QsaPoolKPrep, DenseSdpaTreeD256.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try d.encodeQuantBf16ToQ4G64(dev, pc, &enc, .{ .x_in = try p.t(&.{ 3, 128 }, .bfloat16), .w_q = try p.t(&.{ 3, 16 }, .uint32), .scales = try p.t(&.{ 3, 2 }, .bfloat16), .biases = try p.t(&.{ 3, 2 }, .bfloat16) });
        const idx2 = try p.fill(&.{2}, .uint32, u32, 3);
        _ = try d.encodeQ4G64MoeDecodeS1Swiglu(dev, pc, &enc, .{ .x_in = try p.t(&.{ 1, 64 }, .bfloat16), .w_q = try p.t(&.{ 4, 128, 8 }, .uint32), .scales = try p.t(&.{ 4, 128, 1 }, .bfloat16), .biases = try p.t(&.{ 4, 128, 1 }, .bfloat16), .inds = idx2, .act_out = try p.t(&.{ 2, 64 }, .bfloat16) });
        _ = try d.encodeQ4G64MoeDecodeS2SumShared(dev, pc, &enc, .{ .act_in = try p.t(&.{ 2, 64 }, .bfloat16), .w_q = try p.t(&.{ 4, 64, 8 }, .uint32), .scales = try p.t(&.{ 4, 64, 1 }, .bfloat16), .biases = try p.t(&.{ 4, 64, 1 }, .bfloat16), .inds = idx2, .scores = try p.t(&.{2}, .bfloat16), .sh_down = try p.t(&.{ 1, 64 }, .bfloat16), .sg_logit = try p.t(&.{1}, .bfloat16), .y_out = try p.t(&.{ 1, 64 }, .bfloat16) });
        const logits = try p.t(&.{ 3, 131 }, .float32);
        const mask = try p.t(&.{131}, .uint8);
        _ = try d.encodeArgmaxFiniteF32Stage1(dev, pc, &enc, .{ .logits = logits, .part_val = try p.t(&.{ 3, 64 }, .float32), .part_idx = try p.t(&.{ 3, 64 }, .int32), .nonfinite_flag = try p.t(&.{1}, .uint32), .suppress_mask = mask });
        _ = try d.encodeArgmaxFiniteF32(dev, pc, &enc, .{ .logits = logits, .part_val = try p.t(&.{ 3, 64 }, .float32), .part_idx = try p.t(&.{ 3, 64 }, .int32), .out_ids = try p.t(&.{5}, .int32), .nonfinite_flag = try p.t(&.{1}, .uint32), .dst_offset = 2, .suppress_mask = mask });
        _ = try d.encodeTopKFiniteF32(dev, pc, &enc, .{ .logits = logits, .part_val = try p.t(&.{ 3, 256 }, .float32), .part_idx = try p.t(&.{ 3, 256 }, .int32), .out_val = try p.t(&.{ 3, 4 }, .float32), .out_idx = try p.t(&.{ 3, 4 }, .int32), .nonfinite_flag = try p.t(&.{1}, .uint32), .k_req = 4, .suppress_mask = mask });
        const idx6 = try p.fill(&.{ 3, 2 }, .uint32, u32, 3);
        _ = try d.encodeHint8MoeDecodeS1(dev, pc, &enc, .{ .x_rot = try p.t(&.{ 3, 256 }, .bfloat16), .w_q = try p.t(&.{ 4, 64, 256 }, .int8), .w_s = try p.t(&.{ 4, 1, 64 }, .float32), .inds = idx6, .y_out = try p.t(&.{ 6, 64 }, .bfloat16) });
        _ = try d.encodeHint8MoeDecodeS2WsumShared(dev, pc, &enc, .{ .act_rot = try p.t(&.{ 6, 256 }, .bfloat16), .w_q = try p.t(&.{ 4, 64, 256 }, .int8), .w_s = try p.t(&.{ 4, 1, 64 }, .float32), .inds = idx6, .scores = try p.t(&.{ 3, 2 }, .bfloat16), .sh_down = try p.t(&.{ 3, 64 }, .bfloat16), .sg_logit = try p.t(&.{3}, .bfloat16), .y_out = try p.t(&.{ 3, 64 }, .bfloat16) });
        _ = try d.encodePleTreeConvAdd(dev, pc, &enc, .{ .conv_cat = try p.t(&.{ 5, 64 }, .bfloat16), .conv_w = try p.t(&.{ 64, 4 }, .bfloat16), .tap_idx = try p.fill(&.{12}, .int32, i32, 4), .gv = try p.t(&.{ 3, 64 }, .bfloat16), .stream_in = try p.t(&.{ 3, 64 }, .bfloat16), .out = try p.t(&.{ 3, 64 }, .bfloat16), .src_rows = 5, .w_nodes = 3, .ch = 64, .k_size = 4 });
        _ = try d.encodeRowGatherBf16(dev, pc, &enc, .{ .src = try p.t(&.{ 5, 67 }, .bfloat16), .row_idx = try p.fill(&.{3}, .int32, i32, 4), .dst = try p.t(&.{ 3, 67 }, .bfloat16), .src_rows = 5, .n_rows = 3, .width = 67 });
        _ = try d.encodeKvPathGatherAppend(dev, pc, &enc, .{ .cand_k = try p.t(&.{ 1, 2, 5, 64 }, .bfloat16), .cand_v = try p.t(&.{ 1, 2, 5, 64 }, .bfloat16), .cand_kraw = try p.t(&.{ 5, 32 }, .bfloat16), .path = try p.fill(&.{3}, .int32, i32, 4), .kv_k_dst = try p.t(&.{ 1, 2, 7, 64 }, .bfloat16), .kv_v_dst = try p.t(&.{ 1, 2, 7, 64 }, .bfloat16), .kraw_dst = try p.t(&.{ 3, 32 }, .bfloat16), .k_commit = 3, .hkv = 2, .hd = 64, .qsa_hd = 32, .active_len = 5, .ctx_win = 7, .base_pos = 4 });
        _ = try d.encodeQsaPoolKPrep(dev, pc, &enc, .{ .k_cat = try p.t(&.{ 12, 128 }, .bfloat16), .norm_w = try p.t(&.{128}, .bfloat16), .k_pool = try p.t(&.{ 8, 128 }, .bfloat16), .n_blocks = 3, .ratio = 4, .nb_cached = 5, .rope_dims = 64, .eps = 1e-6, .rope_theta = 10_000_000.0 });
        _ = try d.encodeDenseSdpaTreeD256(dev, pc, &enc, .{ .q = try p.t(&.{ 1, 4, 5, 256 }, .bfloat16), .k_hist = try p.t(&.{ 1, 2, 19, 256 }, .bfloat16), .v_hist = try p.t(&.{ 1, 2, 19, 256 }, .bfloat16), .k_cand = try p.t(&.{ 1, 2, 5, 256 }, .bfloat16), .v_cand = try p.t(&.{ 1, 2, 5, 256 }, .bfloat16), .anc_masks = try p.t(&.{5}, .uint32), .out = try p.t(&.{ 1, 4, 5, 256 }, .bfloat16), .kv_pos = 19, .scale = 0.0625 });
        try finishClean("contracts_19_to_32", &cb, &enc);
    }

    // 33-36. Issue #144: Q6G64ToQ2G64, CastBf16ToF16, Q2Top32RerankQ6G64, MtpOq4ePrepQk.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try d.encodeQ6G64ToQ2G64(dev, pc, &enc, .{
            .w_q = try p.t(&.{ 7, 48 }, .uint32),
            .scales = try p.t(&.{ 7, 4 }, .bfloat16),
            .biases = try p.t(&.{ 7, 4 }, .bfloat16),
            .wq_q2 = try p.t(&.{ 7, 64 }, .uint8),
            .ws_q2 = try p.t(&.{ 7, 4 }, .float16),
            .wb_q2 = try p.t(&.{ 7, 4 }, .float16),
        });
        _ = try d.encodeCastBf16ToF16(dev, pc, &enc, .{
            .x_bf16 = try p.t(&.{ 3, 131 }, .bfloat16),
            .x_f16 = try p.t(&.{ 3, 131 }, .float16),
        });
        _ = try d.encodeQ2Top32RerankQ6G64(dev, pc, &enc, .{
            .x_bf16 = try p.t(&.{ 3, 256 }, .bfloat16),
            .w_q = try p.t(&.{ 64, 48 }, .uint32),
            .scales = try p.t(&.{ 64, 4 }, .bfloat16),
            .biases = try p.t(&.{ 64, 4 }, .bfloat16),
            .out_v = try p.t(&.{ 3, 8, 4 }, .float32),
            .out_i = try p.fill(&.{ 3, 8, 4 }, .int32, i32, 63),
            .top_ids = try p.t(&.{3}, .int32),
            .nonfinite_flag = try p.t(&.{1}, .uint32),
        });
        _ = try d.encodeMtpOq4ePrepQkDyn(dev, pc, &enc, .{
            .q_proj = try p.t(&.{ 1, 8192 }, .bfloat16),
            .k_proj = try p.t(&.{ 1, 512 }, .bfloat16),
            .v_proj = try p.t(&.{ 1, 512 }, .bfloat16),
            .q_scale = try p.t(&.{256}, .float32),
            .k_scale = try p.t(&.{256}, .float32),
            .inv_freq = try p.t(&.{32}, .float32),
            .pos_dev = try p.fill(&.{1}, .int32, i32, 7),
            .queries = try p.t(&.{ 1, 16, 1, 256 }, .bfloat16),
            .kv_k_cache = try p.t(&.{ 1, 2, 7, 256 }, .bfloat16),
            .kv_v_cache = try p.t(&.{ 1, 2, 7, 256 }, .bfloat16),
            .gate_sig = try p.t(&.{ 1, 4096 }, .bfloat16),
            .rope_pos_delta = 1,
            .kv_write_pos = 6,
            .eps = 1e-6,
        });
        _ = try d.encodeMtpLazyVerdict(dev, pc, &enc, .{
            .verify_argmax = try p.fill(&.{5}, .int32, i32, 7),
            .draft_ids_in = try p.fill(&.{5}, .int32, i32, 7),
            .verify_nonfinite = try p.t(&.{1}, .uint32),
            .eos_ids = try p.fill(&.{4}, .uint32, u32, 99),
            .out_next_draft_ids = try p.t(&.{5}, .int32),
            .out_ctrl = try p.t(&.{136}, .int32),
            .out_ancb = try p.t(&.{4}, .uint32),
            .out_gids = try p.t(&.{4 * 64}, .int32),
            .out_vflags = try p.t(&.{4 * 64}, .int32),
            .active_len = 5,
            .d_next = 4,
            .p0 = 2055,
            .pos_base = 1,
            .n_htail = 3,
            .n_extra_max = 3,
            .n_eos = 4,
            .vocab_size = 128,
        });
        _ = try d.encodeQsaQNormRopeDev(dev, pc, &enc, .{
            .q_in = try p.t(&.{ 4, 128 }, .bfloat16),
            .norm_w = try p.t(&.{128}, .bfloat16),
            .pos_dev = try p.fill(&.{1}, .int32, i32, 2059),
            .q_out = try p.t(&.{ 1, 4, 1, 128 }, .bfloat16),
            .n_heads = 4,
            .pos_delta = 2,
            .rope_dims = 64,
            .eps = 1e-6,
            .rope_theta = 10_000_000.0,
        });
        _ = try d.encodeKvPathGatherAppendDyn(dev, pc, &enc, .{
            .cand_k = try p.t(&.{ 1, 2, 5, 64 }, .bfloat16),
            .cand_v = try p.t(&.{ 1, 2, 5, 64 }, .bfloat16),
            .cand_kraw = try p.t(&.{ 5, 32 }, .bfloat16),
            .path = try p.fill(&.{5}, .int32, i32, 4),
            .n_path = try p.fill(&.{1}, .int32, i32, 3),
            .kv_k_dst = try p.t(&.{ 1, 2, 9, 64 }, .bfloat16),
            .kv_v_dst = try p.t(&.{ 1, 2, 9, 64 }, .bfloat16),
            .kraw_dst = try p.t(&.{ 5, 32 }, .bfloat16),
            .max_k_commit = 5,
            .hkv = 2,
            .hd = 64,
            .qsa_hd = 32,
            .active_len = 5,
            .ctx_win = 9,
            .base_pos = 4,
        });
        _ = try d.encodeSpecVerifyGreedy(dev, pc, &enc, .{
            .verify_in_i32 = try p.t(&.{80}, .int32),
            .verify_argmax = try p.fill(&.{8}, .int32, i32, 7),
            .verify_nonfinite = try p.t(&.{1}, .uint32),
            .out_path = try p.t(&.{8}, .int32),
            .out_n_path = try p.t(&.{1}, .int32),
            .out_conv_rows = try p.t(&.{3}, .int32),
            .out_ple_rows = try p.t(&.{6}, .int32),
            .out_df2_pos = try p.t(&.{2}, .int32),
            .out_df2_draft_ids = try p.t(&.{8}, .int32),
            .out_df2_q_pos = try p.t(&.{1}, .int32),
            .out_df2_attn_meta = try p.t(&.{5}, .int32),
            .out_meta = try p.t(&.{16}, .uint32),
            .active_len = 8,
            .vocab_size = 128,
            .n_eos = 2,
            .rem_budget = 16,
            .max_tokens_rem = 16,
            .base_pos = 0,
            .ple_state_len = 6,
            .df2_head = 0,
            .df2_ctx_len = 16,
            .df2_base_pos = 0,
            .df2_ring_cap = 512,
            .df2_sliding_window = 512,
            .df2_q_len = 8,
            .df2_attn_want = 64,
        });
        // Contracts 42..43: BF16 uint4 Stage-1 Argmax & TopK (k=1, k=8) on tight odd-vocab (1029) buffers
        // exercising both the 8-element uint4 main loop and scalar tail.
        const bf16_logits_odd = try p.t(&.{ 2, 1029 }, .bfloat16);
        const bf16_mask_odd = try p.t(&.{1029}, .uint8);
        _ = try d.encodeArgmaxFiniteBf16(dev, pc, &enc, .{
            .logits = bf16_logits_odd,
            .part_val = try p.t(&.{ 2, 64 }, .float32),
            .part_idx = try p.t(&.{ 2, 64 }, .int32),
            .out_ids = try p.t(&.{2}, .int32),
            .nonfinite_flag = try p.t(&.{1}, .uint32),
            .suppress_mask = bf16_mask_odd,
        });
        _ = try d.encodeTopKFiniteBf16(dev, pc, &enc, .{
            .logits = bf16_logits_odd,
            .part_val = try p.t(&.{ 2, 64 }, .float32),
            .part_idx = try p.t(&.{ 2, 64 }, .int32),
            .out_val = try p.t(&.{ 2, 1 }, .float32),
            .out_idx = try p.t(&.{ 2, 1 }, .int32),
            .nonfinite_flag = try p.t(&.{1}, .uint32),
            .k_req = 1,
            .suppress_mask = bf16_mask_odd,
        });
        _ = try d.encodeTopKFiniteBf16(dev, pc, &enc, .{
            .logits = bf16_logits_odd,
            .part_val = try p.t(&.{ 2, 64 * 8 }, .float32),
            .part_idx = try p.t(&.{ 2, 64 * 8 }, .int32),
            .out_val = try p.t(&.{ 2, 8 }, .float32),
            .out_idx = try p.t(&.{ 2, 8 }, .int32),
            .nonfinite_flag = try p.t(&.{1}, .uint32),
            .k_req = 8,
            .suppress_mask = bf16_mask_odd,
        });
        _ = try d.encodeVisionQkvTurn(dev, pc, &enc, .{
            .qkv = try p.t(&.{ 3, 3456 }, .bfloat16),
            .turns = try p.t(&.{ 3, 36, 2 }, .float32),
            .q = try p.t(&.{ 3, 16, 72 }, .bfloat16),
            .k = try p.t(&.{ 3, 16, 72 }, .bfloat16),
            .v = try p.t(&.{ 3, 16, 72 }, .bfloat16),
            .patches = 3,
        });
        try finishClean("contracts_33_to_44", &cb, &enc);
    }
}
