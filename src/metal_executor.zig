// SPDX-License-Identifier: Apache-2.0
//! Full End-to-End Single-CommandBuffer (`cmd_bufs == 1`, zero `syncAll`/`commitAndWait` drains)
//! Metal 4.0 GPU Executor for `quicksilver-ai/qwen4` (`routes/hint8` AND `routes/oq4e`).
//!
//! Zero MLX, zero vendored TurboNAX code:
//!   - Opens real SafeTensors checkpoints directly via `checkpoint_loader` + `model_weights`
//!   - Allocates weights, per-slot KV/GDN/conv/QSA state, and step scratch ONCE at `init`
//!   - Encodes every `prefill`, `decodeStep`, and `verifyStep` forward pass into ONE active
//!     `qs.Encoder` (`cmd_bufs == 1`, `host_sync_drains == 0`) via `forward_dataflow`
//!   - Verifies fail-closed `CallTelemetry` hot-path floors on EVERY step
//!   - Exposes host-visible F32 `QsLogitsView` buffers with zero per-step heap allocations.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_hc = @import("turbonax_hc");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_quant = @import("turbonax_quant");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const qwen4_model = @import("qwen4_model");

const config = @import("config.zig");
const route = @import("route.zig");
const kv_cache = @import("kv_cache.zig");
const ckpt = @import("shared/checkpoint_loader.zig");
const pack_fs = @import("shared/pack_fs.zig");
const mw = @import("shared/metal_weights.zig");
const model_weights = @import("shared/model_weights.zig");
const forward_plan = @import("routes/forward_plan.zig");
const forward_dataflow = @import("routes/forward_dataflow.zig");
const gpu_step = @import("routes/gpu_step.zig");
const telemetry_mod = @import("shared/call_telemetry.zig");
const ple_hash = @import("shared/ple_hash.zig");
const quickweights = @import("shared/quickweights.zig");
const spec_tree = @import("shared/spec_tree.zig");
const spec_decode = @import("shared/spec_decode.zig");
const drafter_mtp = @import("shared/drafter_mtp.zig");
const drafter_dflash2 = @import("shared/drafter_dflash2.zig");
const served_capture = @import("shared/served_capture.zig");
pub const served_aot = @import("qwen4_served_metallib");

fn runtimeCompileCount(dev: qs.Device) u64 {
    if (@hasDecl(qs.Device, "runtimeCompileCount")) {
        return dev.runtimeCompileCount();
    }
    return 0;
}

fn logRuntimeCompiles(dev: qs.Device, since: u64, phase: []const u8) u64 {
    const now = runtimeCompileCount(dev);
    if (now > since and @hasDecl(qs.Device, "runtimeCompileName")) {
        var buf: [128]u8 = undefined;
        var idx: u64 = since;
        while (idx < now) : (idx += 1) {
            const name = dev.runtimeCompileName(idx, &buf);
            std.log.err(
                "qwen4[{s}]: unexpected runtime MSL JIT compile #{d}: fn={s}",
                .{ phase, idx + 1, name },
            );
        }
    }
    return now;
}

/// Pre-compiles model-fixed Metal `[[function_constant]]` pipelines once at model load from the
/// already-registered AOT `.metallib` for all proven M5 Ultra qwen4#73 Tier-1 & Tier-2 kernels
/// (Ranks 1, 2, 3, 5, 6, plus Q4-G64 row-inv, Q2 rerank LSE, Hint8Rot/QuantB256 generic,
/// GDN norm-gate rot/bf16, HC L2 u2v, and QSA decode parts), deduplicating by unique weight
/// shapes so zero pipelines are created during requests and failing load if any prewarm fails.
pub fn warmModelFixedFcPipelines(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    cfg: config.Config,
    weights: *const model_weights.LoadedQwen4Weights,
    dflash2_opt: ?*const drafter_dflash2.DFlash2Weights,
) ExecutorError!usize {
    if (dev.vt.kind != .metal) return 0;
    const before = pcache.count();

    const ShapeNk = struct { n: u32, k: u32 };
    const Group4Key = struct { k: u32, n0: u32, n1: u32, n2: u32, n3: u32 };
    const Hint8MoeKey = struct { e: u32, n: u32, k: u32, h: u32, i: u32, topk: u32 };
    const Q4MoeKey = struct { e: u32, h: u32, i: u32, topk: u32 };
    const GdnBf16Key = struct { hv: u32, dk: u32 };

    var h8_shapes: [48]ShapeNk = undefined;
    var h8_len: usize = 0;
    var q8_shapes: [16]ShapeNk = undefined;
    var q8_len: usize = 0;
    var g4_shapes: [8]Group4Key = undefined;
    var g4_len: usize = 0;
    var q4_shapes: [32]ShapeNk = undefined;
    var q4_len: usize = 0;
    var h8_rot_ks: [16]u32 = undefined;
    var h8_rot_k_len: usize = 0;
    var quant_b256_ks: [16]u32 = undefined;
    var quant_b256_k_len: usize = 0;
    var hint8_moe_shapes: [4]Hint8MoeKey = undefined;
    var hint8_moe_len: usize = 0;
    var q4_moe_shapes: [4]Q4MoeKey = undefined;
    var q4_moe_len: usize = 0;
    var gdn_bf16_shapes: [4]GdnBf16Key = undefined;
    var gdn_bf16_len: usize = 0;

    var has_any_hint8 = false;
    var has_gdn_d1d_joined = false;
    var has_gdn_norm_gate_rot = false;
    var has_hc_l2_u2v = false;
    var has_full_attn = false;

    const addU32 = struct {
        fn push(arr: *[16]u32, len: *usize, v: u32) ExecutorError!void {
            if (v < 256 or (v % 256) != 0) return;
            for (arr[0..len.*]) |x| if (x == v) return;
            if (len.* >= arr.len) return error.InvalidShape;
            arr[len.*] = v;
            len.* += 1;
        }
    }.push;

    const addH8 = struct {
        fn push(
            arr: *[48]ShapeNk,
            len: *usize,
            rot_ks: *[16]u32,
            rot_k_len: *usize,
            qb_ks: *[16]u32,
            qb_k_len: *usize,
            any_h8: *bool,
            lin: model_weights.LinearTensor,
        ) ExecutorError!void {
            if (lin != .hint8) return;
            any_h8.* = true;
            const n_i = lin.hint8.w_q.shape[0];
            const k_i = lin.hint8.w_q.shape[1];
            if (n_i <= 0 or k_i <= 0) return;
            const n: u32 = @intCast(n_i);
            const k: u32 = @intCast(k_i);
            if (!turbonax_quant.hint8_rot.Domain.acceptsK(k)) {
                try addU32(rot_ks, rot_k_len, k);
            }
            try addU32(qb_ks, qb_k_len, k);
            if (n > turbonax_nax_int8.dispatch.MAX_SERVED_NSG4_N or
                k > turbonax_nax_int8.dispatch.MAX_GEMV_K or
                (k % turbonax_nax_int8.dispatch.ALIGN_GEMV_K) != 0) return;
            for (arr[0..len.*]) |s| if (s.n == n and s.k == k) return;
            if (len.* >= arr.len) return error.InvalidShape;
            arr[len.*] = .{ .n = n, .k = k };
            len.* += 1;
        }
    }.push;

    const addQ4 = struct {
        fn push(arr: *[32]ShapeNk, len: *usize, lin: model_weights.LinearTensor) ExecutorError!void {
            if (lin != .q4_g64) return;
            const q4 = lin.q4_g64;
            const n_i = q4.w_q.shape[0];
            const k_pack = q4.w_q.shape[1];
            if (n_i <= 0 or k_pack <= 0) return;
            const n: u32 = @intCast(n_i);
            const k: u32 = @intCast(@as(u64, @intCast(k_pack)) * 8);
            if (k < 64 or (k % 64) != 0) return;
            for (arr[0..len.*]) |s| if (s.n == n and s.k == k) return;
            if (len.* >= arr.len) return error.InvalidShape;
            arr[len.*] = .{ .n = n, .k = k };
            len.* += 1;
        }
    }.push;

    const addLinear = struct {
        fn scan(
            h8_arr: *[48]ShapeNk,
            h8_l: *usize,
            rot_ks: *[16]u32,
            rot_k_l: *usize,
            qb_ks: *[16]u32,
            qb_k_l: *usize,
            any_h8: *bool,
            q4_arr: *[32]ShapeNk,
            q4_l: *usize,
            lin: model_weights.LinearTensor,
        ) ExecutorError!void {
            try addH8(h8_arr, h8_l, rot_ks, rot_k_l, qb_ks, qb_k_l, any_h8, lin);
            try addQ4(q4_arr, q4_l, lin);
        }
    }.scan;

    const addQ8 = struct {
        fn push(arr: *[16]ShapeNk, len: *usize, lin: model_weights.LinearTensor) ExecutorError!void {
            if (lin != .affine) return;
            const af = lin.affine;
            if (af.bits != 8 or af.group_size != 64) return;
            const n_i = af.w_q.shape[0];
            const k_pack = af.w_q.shape[1];
            if (n_i <= 0 or k_pack <= 0) return;
            const n: u32 = @intCast(n_i);
            const k: u32 = @intCast(@as(u64, @intCast(k_pack)) * 4);
            if ((k % 256) != 0) return;
            for (arr[0..len.*]) |s| if (s.n == n and s.k == k) return;
            if (len.* >= arr.len) return error.InvalidShape;
            arr[len.*] = .{ .n = n, .k = k };
            len.* += 1;
        }
    }.push;

    const addG4 = struct {
        fn push(
            arr: *[8]Group4Key,
            len: *usize,
            l0: model_weights.LinearTensor,
            l1: model_weights.LinearTensor,
            l2: model_weights.LinearTensor,
            l3: model_weights.LinearTensor,
        ) ExecutorError!void {
            if (l0 != .affine or l1 != .affine or l2 != .affine or l3 != .affine) return;
            const a0 = l0.affine;
            const a1 = l1.affine;
            const a2 = l2.affine;
            const a3 = l3.affine;
            if (a0.bits != 8 or a0.group_size != 64 or
                a1.bits != 8 or a1.group_size != 64 or
                a2.bits != 8 or a2.group_size != 64 or
                a3.bits != 8 or a3.group_size != 64) return;
            if (a0.w_q.shape[1] <= 0 or a0.w_q.shape[1] != a1.w_q.shape[1] or
                a0.w_q.shape[1] != a2.w_q.shape[1] or a0.w_q.shape[1] != a3.w_q.shape[1]) return;
            if (a0.w_q.shape[0] <= 0 or a1.w_q.shape[0] <= 0 or a2.w_q.shape[0] <= 0 or a3.w_q.shape[0] <= 0) return;
            const k: u32 = @intCast(@as(u64, @intCast(a0.w_q.shape[1])) * 4);
            if ((k % 256) != 0) return;
            const key: Group4Key = .{
                .k = k,
                .n0 = @intCast(a0.w_q.shape[0]),
                .n1 = @intCast(a1.w_q.shape[0]),
                .n2 = @intCast(a2.w_q.shape[0]),
                .n3 = @intCast(a3.w_q.shape[0]),
            };
            for (arr[0..len.*]) |g| {
                if (g.k == key.k and g.n0 == key.n0 and g.n1 == key.n1 and g.n2 == key.n2 and g.n3 == key.n3) return;
            }
            if (len.* >= arr.len) return error.InvalidShape;
            arr[len.*] = key;
            len.* += 1;
        }
    }.push;

    const addMoe = struct {
        fn scan(
            h8_arr: *[4]Hint8MoeKey,
            h8_l: *usize,
            q4_arr: *[4]Q4MoeKey,
            q4_l: *usize,
            any_h8: *bool,
            moe: *const model_weights.MoeTensorBlock,
            topk: u32,
        ) ExecutorError!void {
            if (topk == 0) return;
            switch (moe.experts) {
                .hint8 => |e8| {
                    any_h8.* = true;
                    if (e8.gu_w.ndim == 3 and e8.dn_w.ndim == 3 and
                        e8.gu_w.shape[0] > 0 and e8.gu_w.shape[1] > 0 and e8.gu_w.shape[2] >= 256 and
                        e8.dn_w.shape[1] > 0 and e8.dn_w.shape[2] >= 256)
                    {
                        const k_val: Hint8MoeKey = .{
                            .e = @intCast(e8.gu_w.shape[0]),
                            .n = @intCast(e8.gu_w.shape[1]),
                            .k = @intCast(e8.gu_w.shape[2]),
                            .h = @intCast(e8.dn_w.shape[1]),
                            .i = @intCast(e8.dn_w.shape[2]),
                            .topk = topk,
                        };
                        for (h8_arr[0..h8_l.*]) |x| {
                            if (x.e == k_val.e and x.n == k_val.n and x.k == k_val.k and x.h == k_val.h and x.i == k_val.i and x.topk == k_val.topk) return;
                        }
                        if (h8_l.* >= h8_arr.len) return error.InvalidShape;
                        h8_arr[h8_l.*] = k_val;
                        h8_l.* += 1;
                    }
                },
                .q4_g64 => |q4| {
                    if (q4.gu_w.ndim == 3 and q4.dn_w.ndim == 3 and
                        q4.gu_w.shape[0] > 0 and q4.gu_w.shape[1] > 0 and q4.gu_w.shape[2] > 0 and
                        q4.dn_w.shape[1] > 0 and q4.dn_w.shape[2] > 0)
                    {
                        const h_dim: u32 = @intCast(@as(u64, @intCast(q4.gu_w.shape[2])) * 8);
                        const i_dim: u32 = @intCast(@as(u64, @intCast(q4.dn_w.shape[2])) * 8);
                        if (h_dim >= 64 and (h_dim % 64) == 0 and i_dim >= 64 and (i_dim % 64) == 0) {
                            const k_val: Q4MoeKey = .{
                                .e = @intCast(q4.gu_w.shape[0]),
                                .h = h_dim,
                                .i = i_dim,
                                .topk = topk,
                            };
                            for (q4_arr[0..q4_l.*]) |x| {
                                if (x.e == k_val.e and x.h == k_val.h and x.i == k_val.i and x.topk == k_val.topk) return;
                            }
                            if (q4_l.* >= q4_arr.len) return error.InvalidShape;
                            q4_arr[q4_l.*] = k_val;
                            q4_l.* += 1;
                        }
                    }
                },
                .hint4l => {
                    any_h8.* = true;
                },
                .bf16 => {},
            }
        }
    }.scan;

    const checkHcBlock = struct {
        fn hasU2v(hc: model_weights.HcTensorBlock) bool {
            return hc.down == .hint8 and hc.up == .hint8 and hc.up_jhs_q != null and hc.up_jhs_s != null;
        }
    }.hasU2v;

    if (checkHcBlock(weights.final_mixer)) has_hc_l2_u2v = true;

    for (weights.layers) |lw| {
        if (checkHcBlock(lw.hc_attn) or checkHcBlock(lw.hc_mlp)) has_hc_l2_u2v = true;
        switch (lw.attn) {
            .linear => |g| {
                if (g.in_proj_qkvz) |qkvz| {
                    try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, qkvz);
                    if (g.a_log_bf16) |alb| {
                        if (g.in_proj_ab_t != null and
                            qkvz == .hint8 and
                            qkvz.hint8.w_q.shape[0] == @as(i32, @intCast(turbonax_gdn.graphs.SUPPORTED_QKV_STRIDE)) and
                            alb.shape[0] == @as(i32, @intCast(turbonax_gdn.decode_1disp.SUPPORTED_HV)) and
                            g.conv1d_w.shape[0] == @as(i32, @intCast(turbonax_gdn.decode_1disp.SUPPORTED_CONV_DIM)) and
                            g.norm_w.shape[0] == @as(i32, @intCast(turbonax_gdn.decode_1disp.SUPPORTED_DV)))
                        {
                            has_gdn_d1d_joined = true;
                        }
                    }
                } else {
                    try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, g.in_proj_qkv);
                    try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, g.in_proj_z);
                    try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, g.in_proj_a);
                    try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, g.in_proj_b);
                }
                try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, g.out_proj);
                try addQ8(&q8_shapes, &q8_len, g.out_proj);
                try addG4(&g4_shapes, &g4_len, g.in_proj_qkv, g.in_proj_z, g.in_proj_b, g.in_proj_a);

                const gdn_hv: u32 = if (g.a_log.shape[0] > 0) @intCast(g.a_log.shape[0]) else 0;
                const gdn_dk: u32 = if (g.norm_w.shape[0] > 0) @intCast(g.norm_w.shape[0]) else 0;
                if (g.out_proj == .hint8) {
                    if (gdn_hv == turbonax_gdn.norm_gate_rot.SUPPORTED_HV and gdn_dk == turbonax_gdn.norm_gate_rot.SUPPORTED_DV) {
                        has_gdn_norm_gate_rot = true;
                    }
                } else if (gdn_hv > 0 and gdn_dk > 0 and (gdn_dk % 128) == 0) {
                    var dup = false;
                    for (gdn_bf16_shapes[0..gdn_bf16_len]) |x| {
                        if (x.hv == gdn_hv and x.dk == gdn_dk) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        if (gdn_bf16_len >= gdn_bf16_shapes.len) return error.InvalidShape;
                        gdn_bf16_shapes[gdn_bf16_len] = .{ .hv = gdn_hv, .dk = gdn_dk };
                        gdn_bf16_len += 1;
                    }
                }
            },
            .full => |f| {
                has_full_attn = true;
                if (f.joined_qkvi) |qkvi| {
                    try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, qkvi);
                } else {
                    try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, f.q_proj);
                    try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, f.k_proj);
                    try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, f.v_proj);
                    try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, f.idx_qk);
                }
                try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, f.o_proj);
                try addQ8(&q8_shapes, &q8_len, f.o_proj);
                try addG4(&g4_shapes, &g4_len, f.q_proj, f.k_proj, f.v_proj, f.idx_qk);
            },
        }
        if (lw.ple) |ple| {
            if (ple.joined_kv) |jkv| {
                try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, jkv);
            } else {
                try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, ple.key_proj);
                try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, ple.value_proj);
            }
        }
        if (lw.moe.shared_gate_up) |sgu| {
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, sgu);
        } else {
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, lw.moe.shared_gate);
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, lw.moe.shared_up);
        }
        try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, lw.moe.shared_down);
        try addMoe(&hint8_moe_shapes, &hint8_moe_len, &q4_moe_shapes, &q4_moe_len, &has_any_hint8, &lw.moe, cfg.num_experts_per_tok);
    }

    if (weights.mtp) |mtp| {
        if (checkHcBlock(mtp.hc_attn) or checkHcBlock(mtp.hc_mlp) or checkHcBlock(mtp.mixer)) has_hc_l2_u2v = true;
        try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mtp.fc_emb);
        try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mtp.fc_hid);
        if (mtp.self_attn.joined_qkvi) |qkvi| {
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, qkvi);
        } else {
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mtp.self_attn.q_proj);
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mtp.self_attn.k_proj);
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mtp.self_attn.v_proj);
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mtp.self_attn.idx_qk);
        }
        try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mtp.self_attn.o_proj);
        try addQ8(&q8_shapes, &q8_len, mtp.self_attn.o_proj);
        if (mtp.moe.shared_gate_up) |sgu| {
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, sgu);
        } else {
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mtp.moe.shared_gate);
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mtp.moe.shared_up);
        }
        try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mtp.moe.shared_down);
        try addMoe(&hint8_moe_shapes, &hint8_moe_len, &q4_moe_shapes, &q4_moe_len, &has_any_hint8, &mtp.moe, cfg.num_experts_per_tok);
    }

    if (dflash2_opt) |dw| {
        try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, dw.fc);
        for (dw.layers) |dlw| {
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, dlw.qkv_proj);
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, dlw.kv_proj);
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, dlw.o_proj);
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, dlw.gate_up_proj);
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, dlw.mlp_down);
            if (dlw.attention_conv) |ac| {
                try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, ac.kernel_projection);
            }
            if (dlw.mlp_conv) |mc| {
                try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, mc.kernel_projection);
            }
        }
        if (dw.selector) |sel| {
            try addLinear(&h8_shapes, &h8_len, &h8_rot_ks, &h8_rot_k_len, &quant_b256_ks, &quant_b256_k_len, &has_any_hint8, &q4_shapes, &q4_len, sel.hidden_projection);
        }
    }

    if (weights.lm_head == .q4_g64) {
        try addQ4(&q4_shapes, &q4_len, weights.lm_head);
    } else if (weights.lm_head == .hint8) {
        has_any_hint8 = true;
        const k_lm: u32 = @intCast(weights.lm_head.hint8.w_q.shape[1]);
        if (!turbonax_quant.hint8_rot.Domain.acceptsK(k_lm)) {
            try addU32(&h8_rot_ks, &h8_rot_k_len, k_lm);
        }
        try addU32(&quant_b256_ks, &quant_b256_k_len, k_lm);
    }
    if (has_any_hint8) {
        if (!turbonax_quant.hint8_rot.Domain.acceptsK(cfg.moe_intermediate_size)) {
            try addU32(&h8_rot_ks, &h8_rot_k_len, cfg.moe_intermediate_size);
        }
        try addU32(&quant_b256_ks, &quant_b256_k_len, cfg.moe_intermediate_size);
        try addU32(&quant_b256_ks, &quant_b256_k_len, cfg.hidden_size);
    }

    const FcTask = union(enum) {
        gemv: struct { bm: u32, n: u32, k: u32, y_dtype: qs.op_contract.DType },
        hint8_moe_s1: struct { e: u32, n: u32, k: u32, topk: u32 },
        hint8_moe_s2: struct { e: u32, h: u32, i: u32, topk: u32 },
        q4_moe_s1: Q4MoeKey,
        q4_moe_s2: Q4MoeKey,
        q8_single: struct { m_rep: u32, n: u32, k: u32 },
        q8_group4_m1: Group4Key,
        q4_row_inv: ShapeNk,
        q2_rerank_lse: turbonax_nax_int8.q2_lm_head.Q2RerankBlkFcKey,
        hint8_rot_generic: struct { k: u32, out_dtype: qs.op_contract.DType },
        quant_b256_generic: u32,
        gdn_d1d_tl1: turbonax_gdn.Decode1DispFcKey,
        gdn_norm_gate_rot: turbonax_gdn.NormGateRotFcKey,
        gdn_bf16_norm_gate: GdnBf16Key,
        hc_l2_u2v: struct { bm: u32, with_inj: bool },
        qsa_decode_parts: turbonax_qsa.DecodePartsFcKey,
    };

    var tasks: [256]FcTask = undefined;
    var n_tasks: usize = 0;
    const pushTask = struct {
        fn add(arr: *[256]FcTask, len: *usize, t: FcTask) ExecutorError!void {
            if (len.* >= arr.len) return error.InvalidShape;
            arr[len.*] = t;
            len.* += 1;
        }
    }.add;

    // Tier-1 Rank 1: NaxInt8GemvCore across all compiled decode/verify widths (M=1..12),
    // including the served HINT8 LM head (bm=1 bf16 + bm=1..12 f32) so encodeGemvFc covers every
    // served NaxInt8GemvCore call site fail-closed with zero runtime fallback.
    for (h8_shapes[0..h8_len]) |s| {
        var bm: u32 = 1;
        while (bm <= turbonax_nax_int8.dispatch.MAX_COMPILED_BM) : (bm += 1) {
            try pushTask(&tasks, &n_tasks, .{ .gemv = .{ .bm = bm, .n = s.n, .k = s.k, .y_dtype = .bfloat16 } });
        }
    }
    if (weights.lm_head == .hint8) {
        const n_lm: u32 = @intCast(weights.lm_head.hint8.w_q.shape[0]);
        const k_lm: u32 = @intCast(weights.lm_head.hint8.w_q.shape[1]);
        if (turbonax_nax_int8.dispatch.isServedLmHeadPair(1, n_lm, k_lm, .bfloat16)) {
            try pushTask(&tasks, &n_tasks, .{ .gemv = .{ .bm = 1, .n = n_lm, .k = k_lm, .y_dtype = .bfloat16 } });
        }
        var bm: u32 = 1;
        while (bm <= turbonax_nax_int8.dispatch.MAX_COMPILED_BM) : (bm += 1) {
            if (turbonax_nax_int8.dispatch.isServedLmHeadPair(bm, n_lm, k_lm, .float32)) {
                try pushTask(&tasks, &n_tasks, .{ .gemv = .{ .bm = bm, .n = n_lm, .k = k_lm, .y_dtype = .float32 } });
            }
        }
    }

    // Tier-1 Rank 2: Hint8MoeDecode S1 & S2 (2 pipelines per unique shape, covering all M=1..16).
    for (hint8_moe_shapes[0..hint8_moe_len]) |m| {
        try pushTask(&tasks, &n_tasks, .{ .hint8_moe_s1 = .{ .e = m.e, .n = m.n, .k = m.k, .topk = m.topk } });
        try pushTask(&tasks, &n_tasks, .{ .hint8_moe_s2 = .{ .e = m.e, .h = m.h, .i = m.i, .topk = m.topk } });
    }

    // Tier-2 Rank 5: Q4G64MoeDecode S1 & S2 (2 pipelines per unique shape).
    for (q4_moe_shapes[0..q4_moe_len]) |m| {
        try pushTask(&tasks, &n_tasks, .{ .q4_moe_s1 = m });
        try pushTask(&tasks, &n_tasks, .{ .q4_moe_s2 = m });
    }

    // Tier-1 Rank 3a: RowExactAffineQmvCore single Q8-G64 (all 3 width kernels: r1_rps1, r2_rps2, r4_rps2).
    for (q8_shapes[0..q8_len]) |s| {
        for ([_]u32{ 1, 2, 4 }) |m_rep| {
            try pushTask(&tasks, &n_tasks, .{ .q8_single = .{ .m_rep = m_rep, .n = s.n, .k = s.k } });
        }
    }
    // Tier-1 Rank 3b: RowExactAffineQmvCore Group4 Q8-G64 M=1 pipeline ONLY (r2/r4 stay runtime).
    for (g4_shapes[0..g4_len]) |g| {
        try pushTask(&tasks, &n_tasks, .{ .q8_group4_m1 = g });
    }

    // Tier-2: Q4G64RowInvariantGemvCore (shared expert / MTP / DFlash2 Q4 projections).
    for (q4_shapes[0..q4_len]) |s| {
        try pushTask(&tasks, &n_tasks, .{ .q4_row_inv = s });
    }

    // Tier-2: Q2Top32RerankBlkCore LSE only (both GEMV M<=3 and NAX M>=4 num_tgs; nolse_k16 stays runtime).
    if (weights.lm_head_q2) |q2| {
        const nt_gemv = turbonax_nax_int8.q2_lm_head.numTgsForGemv(q2.vocab);
        const nt_nax = turbonax_nax_int8.q2_lm_head.numTgsForNaxSmallM(q2.vocab);
        if (forward_dataflow.q2RerankK32Enabled()) {
            try pushTask(&tasks, &n_tasks, .{ .q2_rerank_lse = .{ .vocab = q2.vocab, .num_tgs = nt_gemv, .n_tot = q2.vocab, .k_dim = q2.k_dim, .topk = 1 } });
            if (nt_nax != nt_gemv) {
                try pushTask(&tasks, &n_tasks, .{ .q2_rerank_lse = .{ .vocab = q2.vocab, .num_tgs = nt_nax, .n_tot = q2.vocab, .k_dim = q2.k_dim, .topk = 1 } });
            }
        }
        if (dflash2_opt) |dw| {
            if (dw.selector != null) {
                const k_sel: u32 = @min(@max(dw.config.selector_top_k, 1), 16);
                if (k_sel != 1 or !forward_dataflow.q2RerankK32Enabled()) {
                    try pushTask(&tasks, &n_tasks, .{ .q2_rerank_lse = .{ .vocab = q2.vocab, .num_tgs = nt_gemv, .n_tot = q2.vocab, .k_dim = q2.k_dim, .topk = k_sel } });
                    if (nt_nax != nt_gemv) {
                        try pushTask(&tasks, &n_tasks, .{ .q2_rerank_lse = .{ .vocab = q2.vocab, .num_tgs = nt_nax, .n_tot = q2.vocab, .k_dim = q2.k_dim, .topk = k_sel } });
                    }
                }
            }
        }
        if (!turbonax_quant.hint8_rot.Domain.acceptsK(q2.k_dim)) {
            try pushTask(&tasks, &n_tasks, .{ .hint8_rot_generic = .{ .k = q2.k_dim, .out_dtype = .float16 } });
        }
    }

    // Tier-2: Hint8RotGenericCore (non-2048/1024 K) & QuantB256GenericCore.
    for (h8_rot_ks[0..h8_rot_k_len]) |k| {
        try pushTask(&tasks, &n_tasks, .{ .hint8_rot_generic = .{ .k = k, .out_dtype = .bfloat16 } });
    }
    for (quant_b256_ks[0..quant_b256_k_len]) |k| {
        try pushTask(&tasks, &n_tasks, .{ .quant_b256_generic = k });
    }

    // Tier-1 Rank 6: GdnDecode1DispCore tl=1 (joined qkvz=12288, separate a/b=32, z_off=8192).
    if (has_gdn_d1d_joined and !cfg.gdn_state_f32) {
        try pushTask(&tasks, &n_tasks, .{ .gdn_d1d_tl1 = .{
            .qs_stride = turbonax_gdn.graphs.SUPPORTED_QKV_STRIDE,
            .ab_stride = turbonax_gdn.decode_1disp.SUPPORTED_HV,
            .a_off = 0,
            .b_off = 0,
            .z_off = turbonax_gdn.graphs.SUPPORTED_Z_OFF,
            .z_stride = turbonax_gdn.graphs.SUPPORTED_Z_STRIDE,
            .eps_bits = @bitCast(cfg.rms_norm_eps),
        } });
    }

    // Tier-2: GdnNormGateRotCore (z_off=0, z_stride=4096) & GdnBf16NormGateCore.
    if (has_gdn_norm_gate_rot) {
        try pushTask(&tasks, &n_tasks, .{ .gdn_norm_gate_rot = .{
            .hv = turbonax_gdn.norm_gate_rot.SUPPORTED_HV,
            .z_off = 0,
            .z_stride = turbonax_gdn.norm_gate_rot.SUPPORTED_ROW_DIM,
            .eps_bits = @bitCast(cfg.rms_norm_eps),
        } });
    }
    for (gdn_bf16_shapes[0..gdn_bf16_len]) |g| {
        try pushTask(&tasks, &n_tasks, .{ .gdn_bf16_norm_gate = g });
    }

    // Tier-2: HcL2U2vCore (`bm=1..8`, `with_inj={false, true}`, `n_parts=4`, `inj_dim2=4`).
    if (has_hc_l2_u2v and cfg.hc_count == 4 and cfg.hidden_size == 2048 and
        @as(u32, @bitCast(cfg.rms_norm_eps)) == turbonax_hc.graphs.SUPPORTED_EPS_BITS)
    {
        var bm: u32 = 1;
        while (bm <= turbonax_hc.graphs.SUPPORTED_L2_MAX_BM) : (bm += 1) {
            try pushTask(&tasks, &n_tasks, .{ .hc_l2_u2v = .{ .bm = bm, .with_inj = false } });
            try pushTask(&tasks, &n_tasks, .{ .hc_l2_u2v = .{ .bm = bm, .with_inj = true } });
        }
    }

    // Tier-2: QsaDecodePartsCore (ratio=4, kb=512, bl_s2=1, q_s1=256, q_s3=1, k/v_s2=256, k/v_s3=1).
    if (has_full_attn and cfg.num_attention_heads == 16 and cfg.num_key_value_heads == 2 and
        cfg.head_dim == 256 and @max(cfg.qsa.compress_ratio, 1) == 4)
    {
        try pushTask(&tasks, &n_tasks, .{ .qsa_decode_parts = .{
            .ratio = 4,
            .kb = 512,
            .bl_s2 = 1,
            .q_s1 = 256,
            .q_s3 = 1,
            .k_s2 = 256,
            .k_s3 = 1,
            .v_s2 = 256,
            .v_s3 = 1,
        } });
    }

    const runTask = struct {
        fn exec(d: qs.Device, pc: *qs.PipelineCache, t: FcTask) ExecutorError!void {
            switch (t) {
                .gemv => |g| _ = try turbonax_nax_int8.prewarmGemvFc(d, pc, g.bm, g.n, g.k, g.y_dtype),
                .hint8_moe_s1 => |s1| _ = try qwen4_model.dispatch.prewarmHint8MoeDecodeS1Fc(d, pc, s1.e, s1.n, s1.k, s1.topk),
                .hint8_moe_s2 => |s2| _ = try qwen4_model.dispatch.prewarmHint8MoeDecodeS2Fc(d, pc, s2.e, s2.h, s2.i, s2.topk),
                .q4_moe_s1 => |m| _ = try qwen4_model.dispatch.prewarmQ4G64MoeDecodeS1Fc(d, pc, m.e, m.i, m.h, m.topk),
                .q4_moe_s2 => |m| _ = try qwen4_model.dispatch.prewarmQ4G64MoeDecodeS2Fc(d, pc, m.e, m.h, m.i, m.topk),
                .q8_single => |q| _ = try turbonax_nax_bf16.prewarmQ8G64Fc(d, pc, q.m_rep, q.n, q.k),
                .q8_group4_m1 => |g4| _ = try turbonax_nax_bf16.prewarmGroup4Q8G64M1Fc(d, pc, g4.k, g4.n0, g4.n1, g4.n2, g4.n3),
                .q4_row_inv => |q4| _ = try turbonax_nax_bf16.q4_row_inv.prewarmQ4RowInvFc(d, pc, .bf16, q4.n, q4.k),
                .q2_rerank_lse => |rk| _ = try turbonax_nax_int8.q2_lm_head.prewarmQ2RerankBlkLseFc(d, pc, .float16, rk),
                .hint8_rot_generic => |hr| _ = try turbonax_quant.prewarmHint8RotGenericFc(d, pc, hr.k, hr.out_dtype),
                .quant_b256_generic => |k| _ = try turbonax_quant.prewarmQuantB256GenericFc(d, pc, k),
                .gdn_d1d_tl1 => |dk| _ = try turbonax_gdn.prewarmDecode1DispTl1Fc(d, pc, dk),
                .gdn_norm_gate_rot => |ng| _ = try turbonax_gdn.prewarmNormGateRotFc(d, pc, ng),
                .gdn_bf16_norm_gate => |gb| _ = try turbonax_gdn.prewarmBf16GdnNormGateFc(d, pc, gb.hv, gb.dk),
                .hc_l2_u2v => |hc| _ = try turbonax_hc.prewarmHcL2U2vFc(d, pc, hc.bm, hc.with_inj, turbonax_hc.l2_u2v.SUPPORTED_HC, turbonax_hc.l2_u2v.SUPPORTED_HC),
                .qsa_decode_parts => |qp| _ = try turbonax_qsa.prewarmDecodePartsFc(d, pc, qp),
            }
        }
    }.exec;

    const work_slice = tasks[0..n_tasks];
    const n_workers: usize = @min(n_tasks, 8);
    if (n_workers <= 1) {
        for (work_slice) |t| try runTask(dev, pcache, t);
    } else {
        const WorkerState = struct {
            dev: qs.Device,
            pcache: *qs.PipelineCache,
            tasks: []const FcTask,
            next_idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
            first_err: ?ExecutorError = null,
            err_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,

            fn run(self: *@This()) void {
                while (true) {
                    const idx = self.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= self.tasks.len) break;
                    runTask(self.dev, self.pcache, self.tasks[idx]) catch |err| {
                        _ = std.c.pthread_mutex_lock(&self.err_mu);
                        if (self.first_err == null) self.first_err = err;
                        _ = std.c.pthread_mutex_unlock(&self.err_mu);
                        break;
                    };
                }
            }
        };
        var wst: WorkerState = .{ .dev = dev, .pcache = pcache, .tasks = work_slice };
        var threads: [8]?std.Thread = @splat(null);
        var spawned: usize = 0;
        for (0..n_workers) |wi| {
            threads[wi] = std.Thread.spawn(.{}, WorkerState.run, .{&wst}) catch null;
            if (threads[wi] != null) spawned += 1;
        }
        if (spawned == 0) {
            wst.run();
        } else {
            for (threads[0..n_workers]) |mt| {
                if (mt) |t| t.join();
            }
        }
        if (wst.first_err) |err| return err;
    }

    return pcache.count() -| before;
}

/// Registers the build-time AOT `.metallib` archive(s) (`qwen4_served.metallib`) and manifests
/// on `dev` so all served `qwen4` + `turbonax` kernels load from the shared `MTLLibrary`.
pub fn registerServedMetallib(dev: qs.Device) qs.Error!void {
    if (!served_aot.enabled) return;
    if (@hasDecl(qs, "PrecompiledEntry") and @hasDecl(qs.Device, "registerPrecompiledLibrary")) {
        for (served_aot.archives) |arch| {
            if (arch.metallib.len == 0 or arch.manifest.len == 0) continue;
            const entries: []const qs.PrecompiledEntry = @ptrCast(arch.manifest);
            try dev.registerPrecompiledLibrary(arch.metallib, entries);
        }
    }
}

pub const SlotGpuState = forward_dataflow.SlotDataflowState;

pub const ExecutorError = qs.Error || ckpt.LoadIndexError || model_weights.LoadModelError || forward_dataflow.DataflowError || drafter_mtp.MtpError || drafter_dflash2.DFlash2Error || error{
    MetalNaxUnavailable,
    InvalidSlot,
    InvalidTokenSpan,
    InvalidTokenCount,
    BatchTooLarge,
    MemoryBudgetExceeded,
    NoActiveVerifyCapture,
    InvalidAcceptedCount,
    /// The PLE table folder is configured and present, but cannot be read.
    PleTableUnreadable,
    OutOfMemory,
};

pub const MAX_STEP_TOKENS: u32 = 64;
pub const MAX_PREFILL_CHUNK: u32 = route.DEFAULT_PREFILL_CHUNK;
const MIN_QSA_POOL_BLOCKS: u32 = 16;

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

/// Exact GPU arena capacity rounded to `qs.Arena.init`'s page quantum (`qs.APPLE_PAGE_SIZE`, 16 KiB)
/// so `planOpen.total_gpu_bytes` (`cLoadBytes`) matches `allocatedGpuArenaBytes()` byte-for-byte (P11).
fn alignArenaCapacity(n: u64) u64 {
    const page: u64 = qs.types.APPLE_PAGE_SIZE;
    return alignUp(@max(n, page), page);
}

pub const SlotStateSpec = struct {
    max_concurrent: u32,
    active_route: route.ActiveRoute = .hint8,
    gdn_layers: usize,
    full_attn_layers: usize,
    use_gdn_pingpong: bool,
    gdn_state_f32: bool = false,
    gdn_hv: u32,
    gdn_hk: u32 = 16,
    gdn_dk: u32,
    conv_hist: i32,
    gdn_qkv_dim: u32,
    num_key_value_heads: u32,
    kv_cap: u32,
    head_dim: u32,
    qsa_pool_blocks: u32,
    qsa_hd: u32,
    qsa_blk_sz: u32,
    has_ple_layer: bool,
    ple_state_len: u32,
    ple_c_tot: u32,
    vocab_size: u32,
    has_mtp: bool = false,
    has_dflash2: bool = false,
    df2_layers: u32 = 0,
    df2_hkv: u32 = 2,
    df2_head_dim: u32 = 128,
    df2_ring_cap: u32 = 0,
    df2_sliding_window: u32 = 0,
    df2_num_taps: u32 = 0,
    hc_count: u32 = 4,
    hidden_size: u32 = 2048,
};

const StateArenaSink = union(enum) {
    load: *qs.Arena,
    plan: u64,

    fn isPlan(self: *const StateArenaSink) bool {
        return self.* == .plan;
    }

    fn allocTensor(self: *StateArenaSink, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
        switch (self.*) {
            .load => |arena| return arena.allocTensor(dims, dtype),
            .plan => |*off| {
                const t = try qs.Tensor.initContiguous(null, 0, null, dims, dtype);
                const start = std.mem.alignForward(u64, off.*, qs.arena.ARENA_ALIGN);
                off.* = start + t.nbytes();
                return t;
            },
        }
    }
};

fn freeSlotStateSlices(allocator: Allocator, sl: *SlotGpuState) void {
    allocator.free(sl.gdn_states);
    allocator.free(sl.gdn_conv_states);
    if (sl.gdn_states_alt) |a| allocator.free(a);
    if (sl.gdn_conv_states_alt) |a| allocator.free(a);
    allocator.free(sl.kv_k_caches);
    allocator.free(sl.kv_v_caches);
    allocator.free(sl.qsa_k_pools);
    allocator.free(sl.qsa_k_raw_tails);
    allocator.free(sl.qsa_k_tail_lens);
    allocator.free(sl.qsa_nb_cached);
    if (sl.verify_capture) |*vc| vc.deinitSlices(allocator);
}

fn buildSlotStatesWithSink(
    allocator: Allocator,
    sink: *StateArenaSink,
    spec: SlotStateSpec,
) ExecutorError![]SlotGpuState {
    const slot_states = try allocator.alloc(SlotGpuState, spec.max_concurrent);
    var init_slots: usize = 0;
    errdefer {
        for (slot_states[0..init_slots]) |*sl| freeSlotStateSlices(allocator, sl);
        allocator.free(slot_states);
    }

    for (0..spec.max_concurrent) |si| {
        const gdn_arr = try allocator.alloc(quickweights.GdnStateDvDk, spec.gdn_layers);
        errdefer allocator.free(gdn_arr);
        const conv_arr = try allocator.alloc(qs.Tensor, spec.gdn_layers);
        errdefer allocator.free(conv_arr);
        const gdn_alt_arr: ?[]quickweights.GdnStateDvDk = if (spec.use_gdn_pingpong)
            try allocator.alloc(quickweights.GdnStateDvDk, spec.gdn_layers)
        else
            null;
        errdefer if (gdn_alt_arr) |a| allocator.free(a);
        const conv_alt_arr: ?[]qs.Tensor = if (spec.use_gdn_pingpong)
            try allocator.alloc(qs.Tensor, spec.gdn_layers)
        else
            null;
        errdefer if (conv_alt_arr) |a| allocator.free(a);
        const kvk_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        errdefer allocator.free(kvk_arr);
        const kvv_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        errdefer allocator.free(kvv_arr);
        const qsa_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        errdefer allocator.free(qsa_arr);
        const qsa_tail_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        errdefer allocator.free(qsa_tail_arr);
        const qsa_tail_lens = try allocator.alloc(u32, spec.full_attn_layers);
        errdefer allocator.free(qsa_tail_lens);
        const qsa_nb_arr = try allocator.alloc(u32, spec.full_attn_layers);
        errdefer allocator.free(qsa_nb_arr);
        @memset(qsa_tail_lens, 0);
        @memset(qsa_nb_arr, 0);

        const gdn_dt: qs.DType = if (spec.gdn_state_f32) .float32 else .bfloat16;
        for (gdn_arr, conv_arr, 0..) |*st, *cs, li| {
            // Match plugin `MLX_SERVE_GDN_STATE_F32=0` (BF16 SSM state by default; F32 opt-in) so
            // prefill `wy_state_out_v6_dv8_bf16` and decode `decode_1disp_strided_tl{1,8}_bf16`
            // are 0-ULP bit-equal with zero mid-step state copy when ping-pong is active.
            const raw_st = try sink.allocTensor(&.{ 1, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk), @intCast(spec.gdn_dk) }, gdn_dt);
            if (!sink.isPlan()) {
                if (gdn_dt == .bfloat16) @memset(raw_st.hostSlice(u16).?, 0) else @memset(raw_st.hostSlice(f32).?, 0.0);
            }
            st.* = .{ .raw = raw_st };
            cs.* = try sink.allocTensor(&.{ spec.conv_hist, @intCast(spec.gdn_qkv_dim) }, .bfloat16);
            if (!sink.isPlan()) @memset(cs.hostSlice(u16).?, 0);
            if (spec.use_gdn_pingpong) {
                const raw_st_alt = try sink.allocTensor(&.{ 1, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk), @intCast(spec.gdn_dk) }, gdn_dt);
                if (!sink.isPlan()) {
                    if (gdn_dt == .bfloat16) @memset(raw_st_alt.hostSlice(u16).?, 0) else @memset(raw_st_alt.hostSlice(f32).?, 0.0);
                }
                gdn_alt_arr.?[li] = .{ .raw = raw_st_alt };
                const cs_alt = try sink.allocTensor(&.{ spec.conv_hist, @intCast(spec.gdn_qkv_dim) }, .bfloat16);
                if (!sink.isPlan()) @memset(cs_alt.hostSlice(u16).?, 0);
                conv_alt_arr.?[li] = cs_alt;
            }
        }
        for (kvk_arr, kvv_arr, qsa_arr, qsa_tail_arr) |*kc, *vc, *kp, *kt| {
            // KV/QSA caches are strictly indexed up to `kv_pos` / `qsa_nb_cached` / `qsa_k_tail_lens`;
            // do not zero the 640 MB tail at startup or slot reset (proven by NaN-tail parity test).
            kc.* = try sink.allocTensor(&.{ 1, @intCast(spec.num_key_value_heads), @intCast(spec.kv_cap), @intCast(spec.head_dim) }, .bfloat16);
            vc.* = try sink.allocTensor(&.{ 1, @intCast(spec.num_key_value_heads), @intCast(spec.kv_cap), @intCast(spec.head_dim) }, .bfloat16);
            kp.* = try sink.allocTensor(&.{ @intCast(spec.qsa_pool_blocks), @intCast(spec.qsa_hd) }, .bfloat16);
            kt.* = try sink.allocTensor(&.{ @intCast(spec.qsa_blk_sz), @intCast(spec.qsa_hd) }, .bfloat16);
        }
        var ple_cs: ?qs.Tensor = null;
        if (spec.has_ple_layer) {
            const pcs = try sink.allocTensor(&.{ 1, @intCast(spec.ple_state_len), @intCast(spec.ple_c_tot) }, .bfloat16);
            if (!sink.isPlan()) @memset(pcs.hostSlice(u16).?, 0);
            ple_cs = pcs;
        }
        const logits_t = try sink.allocTensor(&.{ @intCast(MAX_STEP_TOKENS), @intCast(spec.vocab_size) }, .float32);
        if (!sink.isPlan()) @memset(logits_t.hostSlice(f32).?, 0.0);

        var verify_cap_opt: ?spec_decode.VerifyCaptureState = null;
        var mtp_st_opt: ?spec_decode.MtpSlotState = null;
        errdefer if (verify_cap_opt) |*vc| vc.deinitSlices(allocator);
        if (spec.has_mtp or spec.has_dflash2) {
            const vmax: i32 = @intCast(spec_decode.MAX_VERIFY_TOKENS);
            const dmax: i32 = @intCast(spec_decode.MAX_DRAFT_TOKENS);
            const kh: i32 = @intCast(@max(spec.hc_count, 1) * spec.hidden_size);

            const is_oq4e_slot = spec.active_route == .oq4e;
            const gdn_pk: []qs.Tensor = if (!is_oq4e_slot) try allocator.alloc(qs.Tensor, spec.gdn_layers) else &.{};
            errdefer if (gdn_pk.len > 0) allocator.free(gdn_pk);
            const gdn_pv: []qs.Tensor = if (!is_oq4e_slot) try allocator.alloc(qs.Tensor, spec.gdn_layers) else &.{};
            errdefer if (gdn_pv.len > 0) allocator.free(gdn_pv);
            const gdn_pg: []qs.Tensor = if (!is_oq4e_slot) try allocator.alloc(qs.Tensor, spec.gdn_layers) else &.{};
            errdefer if (gdn_pg.len > 0) allocator.free(gdn_pg);
            const gdn_ci: []qs.Tensor = if (!is_oq4e_slot) try allocator.alloc(qs.Tensor, spec.gdn_layers) else &.{};
            errdefer if (gdn_ci.len > 0) allocator.free(gdn_ci);
            if (!is_oq4e_slot) {
                for (0..spec.gdn_layers) |gi| {
                    gdn_pk[gi] = try sink.allocTensor(&.{ vmax, @intCast(spec.gdn_hk), @intCast(spec.gdn_dk) }, .float32);
                    gdn_pv[gi] = try sink.allocTensor(&.{ vmax, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk) }, .float32);
                    gdn_pg[gi] = try sink.allocTensor(&.{ vmax, @intCast(spec.gdn_hv), 2 }, .float32);
                    gdn_ci[gi] = try sink.allocTensor(&.{ spec.conv_hist + vmax, @intCast(spec.gdn_qkv_dim) }, .bfloat16);
                }
            }

            const oq4e_qkv: []qs.Tensor = if (is_oq4e_slot) try allocator.alloc(qs.Tensor, spec.gdn_layers) else &.{};
            errdefer if (oq4e_qkv.len > 0) allocator.free(oq4e_qkv);
            const oq4e_z: []qs.Tensor = if (is_oq4e_slot) try allocator.alloc(qs.Tensor, spec.gdn_layers) else &.{};
            errdefer if (oq4e_z.len > 0) allocator.free(oq4e_z);
            const oq4e_b: []qs.Tensor = if (is_oq4e_slot) try allocator.alloc(qs.Tensor, spec.gdn_layers) else &.{};
            errdefer if (oq4e_b.len > 0) allocator.free(oq4e_b);
            const oq4e_a: []qs.Tensor = if (is_oq4e_slot) try allocator.alloc(qs.Tensor, spec.gdn_layers) else &.{};
            errdefer if (oq4e_a.len > 0) allocator.free(oq4e_a);
            if (is_oq4e_slot) {
                for (0..spec.gdn_layers) |gi| {
                    oq4e_qkv[gi] = try sink.allocTensor(&.{ vmax, @intCast(spec.gdn_qkv_dim) }, .bfloat16);
                    oq4e_z[gi] = try sink.allocTensor(&.{ vmax, @intCast(spec.gdn_hv * spec.gdn_dk) }, .bfloat16);
                    oq4e_b[gi] = try sink.allocTensor(&.{ vmax, @intCast(spec.gdn_hv) }, .bfloat16);
                    oq4e_a[gi] = try sink.allocTensor(&.{ vmax, @intCast(spec.gdn_hv) }, .bfloat16);
                }
            }

            const cand_k = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
            errdefer allocator.free(cand_k);
            const cand_v = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
            errdefer allocator.free(cand_v);
            const cand_kr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
            errdefer allocator.free(cand_kr);
            for (0..spec.full_attn_layers) |fi| {
                cand_k[fi] = try sink.allocTensor(&.{ 1, @intCast(spec.num_key_value_heads), vmax, @intCast(spec.head_dim) }, .bfloat16);
                cand_v[fi] = try sink.allocTensor(&.{ 1, @intCast(spec.num_key_value_heads), vmax, @intCast(spec.head_dim) }, .bfloat16);
                cand_kr[fi] = try sink.allocTensor(&.{ vmax, @intCast(spec.qsa_hd) }, .bfloat16);
            }

            const ple_cat_opt: ?qs.Tensor = if (spec.has_ple_layer)
                try sink.allocTensor(&.{ 1, @as(i32, @intCast(spec.ple_state_len)) + vmax, @intCast(spec.ple_c_tot) }, .bfloat16)
            else
                null;
            const vh_stream = try sink.allocTensor(&.{ vmax, kh }, .bfloat16);

            var vc_val: spec_decode.VerifyCaptureState = .{
                .max_verify = spec_decode.MAX_VERIFY_TOKENS,
                .gdn_pk = gdn_pk,
                .gdn_pv = gdn_pv,
                .gdn_pg = gdn_pg,
                .gdn_conv_in = gdn_ci,
                .oq4e_gdn_qkv = oq4e_qkv,
                .oq4e_gdn_z = oq4e_z,
                .oq4e_gdn_b = oq4e_b,
                .oq4e_gdn_a = oq4e_a,
                .attn_cand_k = cand_k,
                .attn_cand_v = cand_v,
                .attn_cand_kraw = cand_kr,
                .ple_conv_cat = ple_cat_opt,
                .verify_h_stream = vh_stream,
                .has_verify_h_stream = true,
            };
            if (spec.has_dflash2 and spec.df2_num_taps > 0) {
                const n_taps = @min(@as(usize, spec.df2_num_taps), spec_decode.MAX_DFLASH2_TAPS);
                for (0..n_taps) |ti| {
                    vc_val.dflash2_taps[ti] = try sink.allocTensor(&.{ vmax, @intCast(spec.hidden_size) }, .bfloat16);
                }
                vc_val.dflash2_num_taps = n_taps;
            }
            verify_cap_opt = vc_val;

            if (spec.has_mtp) {
                const mk = try sink.allocTensor(&.{ 1, @intCast(spec.num_key_value_heads), @intCast(spec.kv_cap), @intCast(spec.head_dim) }, .bfloat16);
                const mv = try sink.allocTensor(&.{ 1, @intCast(spec.num_key_value_heads), @intCast(spec.kv_cap), @intCast(spec.head_dim) }, .bfloat16);
                const mpool = try sink.allocTensor(&.{ @intCast(spec.qsa_pool_blocks), @intCast(spec.qsa_hd) }, .bfloat16);
                const mtail = try sink.allocTensor(&.{ @intCast(spec.qsa_blk_sz), @intCast(spec.qsa_hd) }, .bfloat16);
                const mlast = try sink.allocTensor(&.{ 1, kh }, .bfloat16);
                const mdk = try sink.allocTensor(&.{ 1, @intCast(spec.num_key_value_heads), dmax, @intCast(spec.head_dim) }, .bfloat16);
                const mdv = try sink.allocTensor(&.{ 1, @intCast(spec.num_key_value_heads), dmax, @intCast(spec.head_dim) }, .bfloat16);
                const mdkr = try sink.allocTensor(&.{ dmax, @intCast(spec.qsa_hd) }, .bfloat16);
                const mdst = try sink.allocTensor(&.{ 1, kh }, .bfloat16);
                mtp_st_opt = .{
                    .k_cache = mk,
                    .v_cache = mv,
                    .qsa_k_pool = mpool,
                    .qsa_k_raw_tail = mtail,
                    .last_stream = mlast,
                    .draft_k = mdk,
                    .draft_v = mdv,
                    .draft_kraw = mdkr,
                    .draft_stream = mdst,
                };
            }
        }

        slot_states[si] = .{
            .gdn_states = gdn_arr,
            .gdn_conv_states = conv_arr,
            .gdn_states_alt = gdn_alt_arr,
            .gdn_conv_states_alt = conv_alt_arr,
            .gdn_buf_idx = 0,
            .kv_k_caches = kvk_arr,
            .kv_v_caches = kvv_arr,
            .qsa_k_pools = qsa_arr,
            .qsa_k_raw_tails = qsa_tail_arr,
            .qsa_k_tail_lens = qsa_tail_lens,
            .qsa_nb_cached = qsa_nb_arr,
            .ple_conv_state = ple_cs,
            .ple_conv_valid = false,
            .ple_prev_toks = @splat(0),
            .ple_prev_valid = false,
            .kv_pos = 0,
            .dirty = false,
            .logits_f32 = logits_t,
            .verify_capture = verify_cap_opt,
            .mtp = mtp_st_opt,
        };
        init_slots = si + 1;
    }
    return slot_states;
}

fn buildDFlash2SlotsWithSink(
    allocator: Allocator,
    sink: *StateArenaSink,
    spec: SlotStateSpec,
) ExecutorError![]drafter_dflash2.DFlash2SlotState {
    if (!spec.has_dflash2 or spec.df2_layers == 0) return &.{};
    const out = try allocator.alloc(drafter_dflash2.DFlash2SlotState, spec.max_concurrent);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |*s| s.deinitSlices(allocator);
        allocator.free(out);
    }
    for (0..spec.max_concurrent) |si| {
        const k_rings = try allocator.alloc(qs.Tensor, spec.df2_layers);
        errdefer allocator.free(k_rings);
        const v_rings = try allocator.alloc(qs.Tensor, spec.df2_layers);
        errdefer allocator.free(v_rings);
        const prefill_taps = try allocator.alloc(qs.Tensor, spec.df2_num_taps);
        errdefer allocator.free(prefill_taps);

        for (0..spec.df2_layers) |li| {
            k_rings[li] = try sink.allocTensor(&.{ @intCast(spec.df2_hkv), @intCast(spec.df2_ring_cap), @intCast(spec.df2_head_dim) }, .bfloat16);
            v_rings[li] = try sink.allocTensor(&.{ @intCast(spec.df2_hkv), @intCast(spec.df2_ring_cap), @intCast(spec.df2_head_dim) }, .bfloat16);
        }
        for (0..spec.df2_num_taps) |ti| {
            prefill_taps[ti] = try sink.allocTensor(&.{ @intCast(spec.df2_sliding_window), @intCast(spec.hidden_size) }, .bfloat16);
        }
        out[si] = .{
            .k_rings = k_rings,
            .v_rings = v_rings,
            .prefill_taps = prefill_taps,
            .ring_cap = spec.df2_ring_cap,
            .sliding_window = spec.df2_sliding_window,
        };
        built = si + 1;
    }
    return out;
}

/// Computes the exact byte size required in `state_arena` from the same single-owner
/// allocator loop as `buildSlotStatesWithSink`. Guaranteed byte-for-byte lockstep.
pub fn planStateArenaBytes(allocator: Allocator, spec: SlotStateSpec) ExecutorError!u64 {
    var sink: StateArenaSink = .{ .plan = 0 };
    const planned = try buildSlotStatesWithSink(allocator, &sink, spec);
    defer {
        for (planned) |*sl| freeSlotStateSlices(allocator, sl);
        allocator.free(planned);
    }
    const planned_df2 = try buildDFlash2SlotsWithSink(allocator, &sink, spec);
    defer {
        for (planned_df2) |*s| s.deinitSlices(allocator);
        if (planned_df2.len > 0) allocator.free(planned_df2);
    }
    return sink.plan;
}

fn sliceRowF32(t: qs.Tensor, row: usize, cols: usize) ?[]f32 {
    const all = t.hostSlice(f32) orelse return null;
    const off = row * cols;
    if (off + cols > all.len) return null;
    return all[off .. off + cols];
}

fn countActiveResidencySlots(ctx: *const qs.Context) usize {
    const hc = ctx.holdContext();
    _ = std.c.pthread_mutex_lock(&hc.residency_mu);
    defer _ = std.c.pthread_mutex_unlock(&hc.residency_mu);
    var wired: usize = 0;
    for (hc.residency_slots.items) |slot| {
        if (slot.isWired()) wired += 1;
    }
    return wired;
}

const ArenaResidencyReport = struct {
    wired_count: usize = 0,
    total_count: usize = 0,
    rset_slots: usize = 0,
    wired_bytes: u64 = 0,
    wired_limit: u64 = 0,

    fn statusTag(self: ArenaResidencyReport) []const u8 {
        if (self.wired_count == self.total_count and self.total_count > 0) return "all_wired";
        if (self.wired_count == 0) return "unwired";
        return "partial_limit_refused";
    }
};

fn inspectArenaResidency(
    ctx: *const qs.Context,
    arenas: []const *const qs.Arena,
) ArenaResidencyReport {
    var wired_count: usize = 0;
    for (arenas) |a| {
        if (a.buf.isWired()) wired_count += 1;
    }
    const hc = ctx.holdContext();
    return .{
        .wired_count = wired_count,
        .total_count = arenas.len,
        .rset_slots = countActiveResidencySlots(ctx),
        .wired_bytes = hc.wiredBytes(),
        .wired_limit = hc.wiredLimit(),
    };
}

fn prefaultArenaPages(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    arena_to_touch: *const qs.Arena,
    sink_arena: *qs.Arena,
) ExecutorError!void {
    const cap = arena_to_touch.capacity();
    const num_pages_u64 = cap / 16384;
    if (num_pages_u64 == 0 or num_pages_u64 > std.math.maxInt(u32)) return;
    const num_pages: u32 = @intCast(num_pages_u64);
    const grid_x: u32 = (num_pages + 255) / 256;
    const sink_elems: i32 = @intCast(@as(u64, grid_x) * 8);
    const out_sink = try sink_arena.allocTensor(&.{sink_elems}, .uint32);
    var src_u32 = try qs.Tensor.initContiguous(
        arena_to_touch.buf.raw,
        0,
        arena_to_touch.buf.ptr,
        &.{ @intCast(num_pages), 4096 },
        .uint32,
    );
    src_u32.owner = arena_to_touch.ownerHold();
    _ = try qwen4_model.dispatch.encodeGpuPrefaultPages(dev, pcache, enc, .{
        .src_u32 = src_u32,
        .out_sink = out_sink,
        .num_pages = num_pages,
    });
}

fn writeTouchArenaPages(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    arena_to_touch: *const qs.Arena,
) ExecutorError!void {
    const cap = arena_to_touch.capacity();
    if (cap < 4) return;
    const num_pages_u64 = (cap + 16383) / 16384;
    if (num_pages_u64 == 0 or num_pages_u64 > std.math.maxInt(u32)) return;
    const total_u32 = cap / 4;
    var dst_u32 = if (total_u32 <= std.math.maxInt(i32))
        try qs.Tensor.initContiguous(
            arena_to_touch.buf.raw,
            0,
            arena_to_touch.buf.ptr,
            &.{@intCast(total_u32)},
            .uint32,
        )
    else
        try qs.Tensor.initContiguous(
            arena_to_touch.buf.raw,
            0,
            arena_to_touch.buf.ptr,
            &.{ @intCast(cap / 4096), 1024 },
            .uint32,
        );
    dst_u32.owner = arena_to_touch.ownerHold();
    _ = try qwen4_model.dispatch.encodeGpuWriteTouchPages(dev, pcache, enc, .{
        .dst_u32 = dst_u32,
        .num_pages = @intCast(num_pages_u64),
    });
}

/// Faults every 16 KiB physical page covered by `t` via 1-word-per-page GPU writes
/// (`qwen4_gpu_write_touch_pages_u32`, 4,096x less write traffic than full zero-fill, `qwen4#72`).
/// Tiny tensors (`< 16 KiB`, e.g. 1 KiB `qsa_k_raw_tail`) still run `fillTensorZeroU32`.
pub fn writeTouchTensorPages(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    t: qs.Tensor,
) ExecutorError!void {
    const nb = t.nbytes();
    if (nb < 4 or (nb & 3) != 0) return;
    if (nb < 16384) {
        try fillTensorZeroU32(dev, pcache, enc, t);
        return;
    }
    const start: u64 = t.byteOffset();
    const end: u64 = start + nb;
    var cur_off: usize = 0;
    if ((start & 16383) != 0) {
        var first_view = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), &.{1}, .uint32);
        first_view.owner = t.owner;
        _ = try qwen4_model.dispatch.encodeGpuWriteTouchPages(dev, pcache, enc, .{
            .dst_u32 = first_view,
            .num_pages = 1,
        });
        const next_aligned = alignUp(start, 16384);
        if (next_aligned >= end) return;
        cur_off = @intCast(next_aligned - start);
    }
    const rem: u64 = nb - @as(u64, cur_off);
    if (rem < 4) return;
    const num_pages_u64 = (rem + 16383) / 16384;
    if (num_pages_u64 == 0 or num_pages_u64 > std.math.maxInt(u32)) return;
    const adv = if (cur_off == 0) t else try t.advanceBytes(cur_off);
    const rem_u32 = rem / 4;
    var rem_view = if (rem_u32 <= std.math.maxInt(i32))
        try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{@intCast(rem_u32)}, .uint32)
    else
        try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ @intCast(rem / 256), 64 }, .uint32);
    rem_view.owner = t.owner;
    _ = try qwen4_model.dispatch.encodeGpuWriteTouchPages(dev, pcache, enc, .{
        .dst_u32 = rem_view,
        .num_pages = @intCast(num_pages_u64),
    });
}

fn fillTensorZeroU32(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    t: qs.Tensor,
) qs.Error!void {
    const nb = t.nbytes();
    if (nb < 4 or (nb & 3) != 0) return;
    const count = nb / 4;
    if (count > std.math.maxInt(i32)) {
        // Chunk >8 GiB tensors into 4096-byte rows.
        const rows = nb / 4096;
        if (rows == 0 or rows > std.math.maxInt(i32)) return error.InvalidShape;
        var view = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), &.{ @intCast(rows), 1024 }, .uint32);
        view.owner = t.owner;
        try qs.ops.fillU32(dev, pcache, enc, view, 0);
        return;
    }
    var view = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), &.{@intCast(count)}, .uint32);
    view.owner = t.owner;
    try qs.ops.fillU32(dev, pcache, enc, view, 0);
}

fn linearOutDim(lin: model_weights.LinearTensor) u32 {
    return switch (lin) {
        .bf16 => |w| @intCast(w.shape[0]),
        .hint8 => |h8| @intCast(h8.w_q.shape[0]),
        .q4_g64 => |q4| @intCast(q4.w_q.shape[0]),
        .affine => |af| @intCast(af.w_q.shape[0]),
    };
}

/// Streams pending load-time BF16 MTP weights directly from SafeTensors shards through
/// `scratch` (chunked to `<= scratch.capacity() / 2`), quantizes them on GPU via
/// `qwen4_model.dispatch.encodeQuantBf16ToQ4G64` into permanent `weights_arena` Q4-G64 tensors,
/// and clears `weights.pending_mtp_q4_len = 0`. Raw BF16 MTP bytes never reside in `weights_arena`.
pub fn executePendingMtpQ4Jobs(
    ctx: *qs.Context,
    scratch: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    weights: *model_weights.LoadedQwen4Weights,
) ExecutorError!void {
    const n_jobs: usize = weights.pending_mtp_q4_len;
    if (n_jobs == 0) return;
    var shard_cache = try mw.ShardFileCache.init(idx.allocator, idx);
    defer shard_cache.deinit();

    for (weights.pending_mtp_q4[0..n_jobs]) |job| {
        const total_rows: usize = @intCast(job.rows);
        const k_u: usize = @intCast(job.k_dim);
        const row_bytes: usize = k_u * 2;
        if (job.byte_len != @as(u64, total_rows) * @as(u64, row_bytes)) {
            return error.ByteLengthMismatch;
        }
        const kp: i32 = @divExact(job.k_dim, 8);
        const kg: i32 = @divExact(job.k_dim, 64);
        const wq_row_b: usize = @as(usize, @intCast(kp)) * 4;
        const sb_row_b: usize = @as(usize, @intCast(kg)) * 2;

        const max_stage_bytes: usize = @max(scratch.capacity() / 2, row_bytes);
        const chunk_rows: usize = @min(total_rows, @max(max_stage_bytes / row_bytes, 1));

        var row_off: usize = 0;
        while (row_off < total_rows) {
            const this_rows = @min(chunk_rows, total_rows - row_off);
            const this_i32: i32 = @intCast(this_rows);
            try scratch.reset();
            const stage_bf16 = try scratch.allocTensor(&.{ this_i32, job.k_dim }, .bfloat16);
            const dst_bytes = stage_bf16.hostSlice(u8) orelse return error.HostSliceUnavailable;
            const read_len = this_rows * row_bytes;
            try shard_cache.readExactAt(job.shard_index, job.file_offset + @as(u64, row_off) * @as(u64, row_bytes), dst_bytes[0..read_len]);

            const wq_adv = try job.dst_w_q.advanceBytes(row_off * wq_row_b);
            var dst_wq_sl = try qs.Tensor.initContiguous(wq_adv.mtlBuf(), wq_adv.byteOffset(), wq_adv.hostPtr(), &.{ this_i32, kp }, .uint32);
            dst_wq_sl.owner = job.dst_w_q.owner;

            const sc_adv = try job.dst_scales.advanceBytes(row_off * sb_row_b);
            var dst_sc_sl = try qs.Tensor.initContiguous(sc_adv.mtlBuf(), sc_adv.byteOffset(), sc_adv.hostPtr(), &.{ this_i32, kg }, .bfloat16);
            dst_sc_sl.owner = job.dst_scales.owner;

            const bi_adv = try job.dst_biases.advanceBytes(row_off * sb_row_b);
            var dst_bi_sl = try qs.Tensor.initContiguous(bi_adv.mtlBuf(), bi_adv.byteOffset(), bi_adv.hostPtr(), &.{ this_i32, kg }, .bfloat16);
            dst_bi_sl.owner = job.dst_biases.owner;

            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginCompute();
            errdefer enc.end();
            _ = try qwen4_model.dispatch.encodeQuantBf16ToQ4G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = stage_bf16,
                .w_q = dst_wq_sl,
                .scales = dst_sc_sl,
                .biases = dst_bi_sl,
            });
            enc.end();
            _ = try cb.commitAndWait();
            try scratch.reset();
            row_off += this_rows;
        }
    }
    weights.pending_mtp_q4_len = 0;
}

/// Quantizes resident HINT8 `lm_head` once at load time into the pre-allocated Q2-G64
/// buffers (`weights.lm_head_q2`) on GPU (`hint8_to_q2_g64`, ~152 MiB, ~1 ms).
pub fn executeLmHeadQ2Quant(
    ctx: *qs.Context,
    weights: *const model_weights.LoadedQwen4Weights,
) ExecutorError!void {
    const q2 = weights.lm_head_q2 orelse return;
    if (weights.lm_head != .hint8) return;
    const h8 = weights.lm_head.hint8;
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_nax_int8.q2_lm_head.hint8_to_q2_bundle);
    var cb = try ctx.beginCommandBuffer(false);
    errdefer cb.release();
    var enc = try cb.beginCompute();
    errdefer enc.end();
    try turbonax_nax_int8.q2_lm_head.encodeHint8ToQ2WithPso(
        &enc,
        pso,
        .{ .n_rows = q2.vocab, .k_dim = q2.k_dim },
        h8.w_q,
        h8.w_s,
        q2.wq_q2,
        q2.ws_q2,
        q2.wb_q2,
    );
    enc.end();
    _ = try cb.commitAndWait();
}

pub const GreedySpecRoundResult = struct {
    n_draft: u32,
    receipt: ?gpu_step.StepReceipt = null,
};

pub const MetalExecutor = struct {
    allocator: Allocator,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    context_window: u32,
    prefill_chunk: u32,
    max_concurrent: u32,
    ctx: qs.Context,
    weights_arena: qs.Arena,
    ple_arena: ?qs.Arena = null,
    state_arena: qs.Arena,
    scratch_arena: qs.Arena,
    weights: model_weights.LoadedQwen4Weights,
    dflash2: ?drafter_dflash2.DFlash2Weights = null,
    dflash2_path: ?[]u8 = null,
    dflash2_missing_path: ?[]u8 = null,
    dflash2_unsupported_reason: ?[]u8 = null,
    dflash2_slots: []drafter_dflash2.DFlash2SlotState = &.{},
    dflash2_tap_mode: spec_decode.DFlash2TapMode = .attn_mix,
    dflash2_layer_shift: i32 = 1,
    slot_states: []SlotGpuState,
    last_receipt: ?gpu_step.StepReceipt = null,
    last_runtime_compile_count: u64 = 0,
    step_log_count: u32 = 0,
    verify_profile_calls: u32 = 0,
    verify_ready: bool = false,
    /// Logged once when an oQ4e request reaches an unproved verify context range and decodes plain.
    oq4e_unproved_range_logged: bool = false,
    /// Startup-measured (or env-pinned) speculative round latency ladder for `quickdraft.RoundSession`.
    round_ladder: ?spec_decode.quickdraft.RoundLadder = null,

    /// Maximum total KV keys (`kv_pos + m_verify`) currently proved bit-exact for oQ4e linear MTP
    /// verify. Deliverable 1 proves `<= 2048` (prompts up to 1,024 + 1,024 decode tokens including
    /// the 1,024-key dense SDPA straddle). Beyond this range, oQ4e decodes without drafting and
    /// logs once (never drafts unproved).
    pub const PROVED_OQ4E_VERIFY_MAX_KEYS: u32 = 2048;

    /// Initializes the live Metal 4.0 executor from a real SafeTensors checkpoint directory.
    /// Pre-allocates weight arena, persistent per-slot state arena, and reusable scratch arena once.
    /// Single-owner open plan computed once from headers and config BEFORE any weight bytes are
    /// read or GPU arenas allocated (`work/quicksilver-bees/recipes/designs/qwen4-plan-load.md`).
    pub const OpenPlan = struct {
        allocator: Allocator,
        idx: ckpt.CheckpointIndex,
        resolved_cfg: config.Config,
        active_route: route.ActiveRoute,
        resolved_chunk: u32,
        prefix: []const u8,
        load_opts: model_weights.LoadOptions,
        /// The PLE table folder outside the checkpoint, already open.
        ext_ple_index: ?ckpt.CheckpointIndex = null,
        ext_ple_prefix: ?[]const u8 = null,
        ple_arena_bytes: u64 = 0,
        weights_arena_bytes: u64,
        gdn_hv: u32,
        gdn_hk: u32,
        gdn_dk: u32,
        gdn_qkv_dim: u32,
        gdn_conv_k: u32,
        sh_inter: u32,
        ple_emb_dim: u32,
        ple_k_size: u32,
        has_ple_layer: bool,
        ple_n_heads: u32,
        qsa_pool_blocks: u32,
        fast_caps: forward_dataflow.FastWeightCaps,
        mtp_depth: u32,
        df2_path: ?[]u8 = null,
        df2_missing_path: ?[]u8 = null,
        df2_unsupported_reason: ?[]u8 = null,
        df2_q4: bool = true,
        df2_tap_mode: spec_decode.DFlash2TapMode = .attn_mix,
        df2_layer_shift: i32 = 1,
        df2_plan: ?drafter_dflash2.DFlash2OpenPlan = null,
        dflash2_arena_bytes: u64 = 0,
        verify_ready: bool,
        state_spec: SlotStateSpec,
        state_arena_bytes: u64,
        scratch_arena_bytes: u64,
        drafter_standalone_scratch_bytes: u64,
        drafter_chained_scratch_bytes: u64,
        total_gpu_bytes: u64,

        pub fn deinit(self: *OpenPlan) void {
            if (self.ext_ple_index) |*ix| ix.deinit();
            self.idx.deinit();
            if (self.df2_path) |p| self.allocator.free(p);
            if (self.df2_missing_path) |p| self.allocator.free(p);
            if (self.df2_unsupported_reason) |r| self.allocator.free(r);
        }
    };

    /// Makes sure that the refusal text names the draft model folder, and returns `err`.
    fn refuseDraftModel(refusal_out: ?*model_weights.Refusal, dir: []const u8, err: drafter_dflash2.DFlash2Error) drafter_dflash2.DFlash2Error {
        const prev = if (refusal_out) |r| r.slice() else "";
        if (prev.len == 0) {
            model_weights.Refusal.setOpt(refusal_out, "qwen4 draft_model '{s}' failed to load: {s}", .{ dir, @errorName(err) });
        } else if (std.mem.indexOf(u8, prev, dir) == null) {
            var prev_copy: [256]u8 = undefined;
            const n = @min(prev.len, prev_copy.len);
            @memcpy(prev_copy[0..n], prev[0..n]);
            model_weights.Refusal.setOpt(refusal_out, "qwen4 draft_model '{s}': {s}", .{ dir, prev_copy[0..n] });
        }
        return err;
    }

    /// Opens the PLE table folder from `MLX_SERVE_QWEN4_NGRAM_TABLE`, or else from `config.json`.
    /// Returns null if none is configured, or the configured one is absent or holds no weights.
    /// A folder that the operator named must exist.
    fn openExternalPleIndex(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: *const config.Config,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!?ckpt.CheckpointIndex {
        const env_dir: ?[]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_NGRAM_TABLE")) |raw|
            (if (std.mem.span(raw).len > 0) std.mem.span(raw) else null)
        else
            null;
        const shown = env_dir orelse cfg.pleTableDir() orelse return null;
        const open = struct {
            fn run(alloc: Allocator, env: ?[]const u8, model: []const u8, name: []const u8) pack_fs.Error!?pack_fs.ModelPack {
                if (env) |dir| return try pack_fs.ModelPack.open(alloc, dir);
                return pack_fs.openPleTable(alloc, model, name);
            }
        }.run;
        const pack = (open(allocator, env_dir, model_dir, shown) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            model_weights.Refusal.setOpt(refusal_out, "PLE table folder '{s}' cannot be opened: {s}", .{ shown, @errorName(err) });
            return error.PleTableUnreadable;
        }) orelse return null;
        return ckpt.indexCheckpointPack(allocator, pack) catch |err| switch (err) {
            error.NoSafetensorsFound => null,
            error.OutOfMemory => error.OutOfMemory,
            else => |e| {
                model_weights.Refusal.setOpt(refusal_out, "PLE table folder '{s}' cannot be read: {s}", .{ shown, @errorName(e) });
                return error.PleTableUnreadable;
            },
        };
    }

    /// Single-owner open planner (`planOpen`): reads every setting once (P21, P22), validates
    /// target/PLE/hash/DFlash2 headers and `verifyReady` before reading weight bytes (P01-P03,
    /// P06-P08, P12, P14, P30, P32), sums weights + PLE + state + scratch + drafter (P09, P27, P31),
    /// and enforces `memory_budget_bytes` before any allocation or weight I/O (P10).
    pub fn planOpen(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        context_window: u32,
        prefill_chunk: u32,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!OpenPlan {
        return planOpenWithRouter(
            allocator,
            model_dir,
            cfg,
            active_route,
            context_window,
            prefill_chunk,
            route.DEFAULT_PREFILL_ROUTER,
            max_concurrent,
            memory_budget_bytes,
            ple_ngram,
            device_profile_opt,
            supports_nax,
            draft_model_path,
            refusal_out,
        );
    }

    pub fn planOpenWithRouter(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        context_window: u32,
        prefill_chunk: u32,
        prefill_router: route.PrefillRouter,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!OpenPlan {
        const resolved_chunk: u32 = route.resolvePrefillChunk(prefill_chunk, context_window);
        const profile: turbonax_nax_bf16.affine_matmul.DeviceProfile = device_profile_opt orelse .{ .arch_size = 'd', .gpu_cores = 80 };

        // 1. Read every environment/runtime setting ONCE so plan and load never split (P22).
        const q2_enabled = model_weights.q2LmHeadEnabled();
        const mtp_q4_enabled = model_weights.mtpQ4Enabled();
        const mtp_depth = configuredMtpDepthForRoute(active_route);
        const df2_tap_mode = spec_decode.DFlash2TapMode.fromEnv();
        const df2_layer_shift = spec_decode.DFlash2TapMode.layerShiftFromEnv();
        const df2_q4 = drafter_dflash2.configuredQ4();
        var df2_path_owned: ?[]u8 = try route.resolveDraftModelPath(allocator, model_dir, draft_model_path);
        errdefer if (df2_path_owned) |p| allocator.free(p);
        var df2_missing_path_owned: ?[]u8 = null;
        errdefer if (df2_missing_path_owned) |p| allocator.free(p);
        var df2_unsupported_reason_owned: ?[]u8 = null;
        errdefer if (df2_unsupported_reason_owned) |r| allocator.free(r);

        var idx = try ckpt.indexCheckpointDir(allocator, model_dir);
        errdefer idx.deinit();

        // 2. Resolve norm convention ONCE with a single 4 KiB read when `.unknown` (P21).
        const prefix = model_weights.probeModelPrefix(&idx) orelse return error.MissingModelPrefix;
        var resolved_cfg = cfg;
        if (resolved_cfg.norm_convention == .unknown) {
            resolved_cfg.norm_convention = try model_weights.resolveNormConvention(&idx, prefix, cfg);
        }
        const load_opts: model_weights.LoadOptions = .{
            .lm_head_q2_enabled = q2_enabled,
            .mtp_q4_enabled = mtp_q4_enabled,
            .norm_convention_override = resolved_cfg.norm_convention,
            .prefill_router = prefill_router,
        };
        var plan_load_opts = load_opts;
        plan_load_opts.refusal = refusal_out;

        // 3. Plan target weights + kernel servability + plain dtypes + embed shape + P30 + P32.
        var planned_w = try model_weights.planServableWeightsDetailed(allocator, &idx, resolved_cfg, active_route, null, .{
            .profile = profile,
            .max_rows = @max(resolved_chunk, MAX_STEP_TOKENS),
        }, plan_load_opts);
        defer planned_w.deinit();
        const weights = &planned_w.weights;
        const w_arena_bytes = alignArenaCapacity(planned_w.planned_bytes);

        // 4. External PLE table planning via `mw.planWrappedPleTableAny` (P06), P07 missing-table
        //    refusal, and P08 hash override header validation — all BEFORE reading any weights.
        var ext_ple_index: ?ckpt.CheckpointIndex = null;
        errdefer if (ext_ple_index) |*ix| ix.deinit();
        var ext_ple_prefix: ?[]const u8 = null;
        var ple_arena_bytes: u64 = 0;
        var has_ple_table = (weights.ple_table != null);
        if (resolved_cfg.has_ple and !has_ple_table) {
            ext_ple_index = try openExternalPleIndex(allocator, model_dir, &resolved_cfg, refusal_out);
            if (ext_ple_index) |*ext_idx| {
                var lb_ext: [256]u8 = undefined;
                const ple_li: u32 = resolved_cfg.ple_layer_idx orelse 1;
                const ext_prefixes = [_][]const u8{ weights.prefix, "model.language_model", "language_model.model", "model" };
                for (ext_prefixes) |epfx| {
                    const lbase = std.fmt.bufPrint(&lb_ext, "{s}.layers.{d}", .{ epfx, ple_li }) catch continue;
                    if (try mw.planWrappedPleTableAny(ext_idx, lbase)) |res| {
                        ple_arena_bytes = alignArenaCapacity(res.table.nbytes());
                        ext_ple_prefix = epfx;
                        has_ple_table = true;
                        break;
                    }
                }
            }
        }
        if (resolved_cfg.has_ple and !has_ple_table) {
            model_weights.Refusal.setOpt(refusal_out, "config has PLE layers (ple_layer_idx={d}) but no PLE ngram embedding table was found", .{resolved_cfg.ple_layer_idx orelse 1});
            return error.MissingPleTable;
        }
        const ple_n_heads: u32 = if (ple_ngram) |nh| nh.n_heads else @max(resolved_cfg.ple.heads_per_ngram * @max(resolved_cfg.ple.ngram_size -| 1, 1), 1);
        const ple_ngram_size: u32 = if (ple_ngram) |nh| nh.ngram_size else @max(resolved_cfg.ple.ngram_size, 2);
        if (resolved_cfg.has_ple) {
            var lb: [256]u8 = undefined;
            const ple_li: u32 = resolved_cfg.ple_layer_idx orelse 1;
            const lbase = std.fmt.bufPrint(&lb, "{s}.layers.{d}", .{ weights.prefix, ple_li }) catch return error.InvalidPleHashOverride;
            try model_weights.validatePleHashOverride(&idx, lbase, ple_ngram_size, ple_n_heads, refusal_out);
        }

        // 5. Infer exact geometry from planned weight headers (no data read).
        var gdn_hv: u32 = @max(resolved_cfg.num_attention_heads * 2, 4);
        var gdn_hk: u32 = @max(gdn_hv / 2, 2);
        var gdn_dk: u32 = @min(resolved_cfg.head_dim, 128);
        var gdn_qkv_dim: u32 = (2 * gdn_hk + gdn_hv) * gdn_dk;
        var gdn_conv_k: u32 = 4;
        var sh_inter: u32 = @max(resolved_cfg.shared_expert_intermediate_size, resolved_cfg.moe_intermediate_size);
        var ple_emb_dim: u32 = resolved_cfg.hidden_size;
        var ple_k_size: u32 = @max(resolved_cfg.ple_conv_kernel, 2);
        var has_ple_layer = resolved_cfg.has_ple;
        for (weights.layers) |lw| {
            sh_inter = linearOutDim(lw.moe.shared_gate);
            if (lw.ple) |pw| {
                has_ple_layer = true;
                ple_k_size = @intCast(pw.conv_w.shape[1]);
                ple_emb_dim = switch (pw.key_proj) {
                    .bf16 => |w| @intCast(w.shape[1]),
                    .hint8 => |h8| @intCast(h8.w_q.shape[1]),
                    .q4_g64 => |q4| @intCast(q4.w_q.shape[1] * 8),
                    .affine => |af| @intCast(af.scales.shape[1] * @as(i32, af.group_size)),
                };
            }
            switch (lw.attn) {
                .linear => |g| {
                    gdn_hv = linearOutDim(g.in_proj_a);
                    const z_dim = linearOutDim(g.in_proj_z);
                    gdn_dk = z_dim / gdn_hv;
                    gdn_qkv_dim = linearOutDim(g.in_proj_qkv);
                    gdn_hk = (gdn_qkv_dim - z_dim) / (2 * gdn_dk);
                    gdn_conv_k = if (g.conv1d_w.ndim >= 2) @intCast(g.conv1d_w.shape[1]) else 4;
                },
                .full => {},
            }
        }

        const budget = kv_cache.estimateSlotBudget(resolved_cfg, context_window);
        const kv_cap: u32 = @max(context_window, resolved_chunk);
        const qsa_blk_sz: u32 = @max(resolved_cfg.qsa.compress_ratio, 1);
        const qsa_hd: u32 = @max(resolved_cfg.qsa.head_dim, 128);
        const qsa_pool_blocks: u32 = @max((kv_cap + qsa_blk_sz - 1) / qsa_blk_sz, MIN_QSA_POOL_BLOCKS);
        const ple_dilation: u32 = @max(resolved_cfg.ple.ngram_size, 1);
        const ple_state_len: u32 = @max((ple_k_size -| 1) * ple_dilation, 1);
        const ple_c_tot: u32 = @max(resolved_cfg.hc_count, 1) * resolved_cfg.hidden_size;
        const use_gdn_pingpong = (active_route == .hint8 or active_route == .oq4e) and gdn_hv == 32 and gdn_dk == 128;
        const conv_hist: i32 = @intCast(@max(gdn_conv_k -| 1, 1));

        // 6. Plan & validate DFlash2 drafter (geometry + headers + exact arena size, P02/P12)
        //    and check `verifyReady` (V01-V06, B1/B2) BEFORE reading any target weights.
        //    Policy for `serve.engine_options.draft_model`:
        //    - Missing folder (`error.NotFound`): start without DFlash2 and report
        //      `drafter=<active> (draft_model not found: <path>)` in the startup line.
        //    - Unreadable folder, non-directory path, or broken config/weights: refuse at load,
        //      naming `<path>` (for both verifiable and non-verifiable formats).
        //    - Valid folder on a pack/route that cannot verify (e.g. `oQ4e` with the shared recipe):
        //      start without DFlash2 (`dflash2_arena_bytes = 0`) and report the reason in the
        //      startup line (`drafter=<active> (dflash2: <reason>)`).
        const vr = forward_dataflow.verifyReady(active_route, resolved_cfg, weights, qsa_pool_blocks);
        const is_verify_ready = (vr == .ready);
        var df2_plan_opt: ?drafter_dflash2.DFlash2OpenPlan = null;
        if (df2_path_owned) |df2_dir| {
            if (pack_fs.ModelPack.open(allocator, df2_dir)) |opened| {
                var df2_pack = opened;
                defer df2_pack.deinit();
                // Branching/DFlash2 stays disabled on oQ4e (linear MTP only); also disable if trunk cannot verify.
                if (!is_verify_ready or active_route == .oq4e) {
                    const dcfg = drafter_dflash2.readDrafterConfig(allocator, &df2_pack, refusal_out) catch |err|
                        return refuseDraftModel(refusal_out, df2_dir, err);
                    dcfg.validateTrunkLayers(resolved_cfg.num_hidden_layers, df2_layer_shift) catch |err|
                        return refuseDraftModel(refusal_out, df2_dir, err);
                    var rbuf: [256]u8 = undefined;
                    const reason: []const u8 = if (!is_verify_ready)
                        vr.unsupported.formatMessage(&rbuf)
                    else
                        "route oq4e supports linear MTP only (DFlash2 disabled)";
                    df2_unsupported_reason_owned = try allocator.dupe(u8, reason);
                    allocator.free(df2_dir);
                    df2_path_owned = null;
                } else {
                    df2_plan_opt = drafter_dflash2.planFromDir(allocator, df2_dir, active_route, df2_q4, resolved_cfg.num_hidden_layers, df2_layer_shift, refusal_out) catch |err|
                        return refuseDraftModel(refusal_out, df2_dir, err);
                }
            } else |err| switch (err) {
                error.NotFound => {
                    df2_missing_path_owned = df2_dir;
                    df2_path_owned = null;
                },
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    model_weights.Refusal.setOpt(refusal_out, "qwen4 draft_model '{s}' is not a readable directory ({s})", .{ df2_dir, @errorName(err) });
                    return error.DFlash2DirNotFound;
                },
            }
        }
        const has_dflash2_cfg = df2_path_owned != null;
        const drafter_configured = has_dflash2_cfg or (weights.mtp != null and mtp_depth > 0);
        if (drafter_configured and !is_verify_ready) {
            var rbuf: [256]u8 = undefined;
            const reason = vr.unsupported.formatMessage(&rbuf);
            model_weights.Refusal.setOpt(refusal_out, "drafter configured but pack cannot verify: {s}", .{reason});
            return error.VerifyUnsupported;
        }
        const df2_arena_bytes: u64 = if (df2_plan_opt) |dp| dp.arena_bytes else 0;

        // 7. Compute exact state arena + scratch arena (including verify P31 + drafter P27).
        const state_spec: SlotStateSpec = .{
            .max_concurrent = max_concurrent,
            .active_route = active_route,
            .gdn_layers = budget.gdn_layers,
            .full_attn_layers = budget.full_attn_layers,
            .use_gdn_pingpong = use_gdn_pingpong,
            .gdn_state_f32 = resolved_cfg.gdn_state_f32,
            .gdn_hv = gdn_hv,
            .gdn_hk = gdn_hk,
            .gdn_dk = gdn_dk,
            .conv_hist = conv_hist,
            .gdn_qkv_dim = gdn_qkv_dim,
            .num_key_value_heads = resolved_cfg.num_key_value_heads,
            .kv_cap = kv_cap,
            .head_dim = resolved_cfg.head_dim,
            .qsa_pool_blocks = qsa_pool_blocks,
            .qsa_hd = qsa_hd,
            .qsa_blk_sz = qsa_blk_sz,
            .has_ple_layer = has_ple_layer,
            .ple_state_len = ple_state_len,
            .ple_c_tot = ple_c_tot,
            .vocab_size = resolved_cfg.vocab_size,
            .has_mtp = !has_dflash2_cfg and weights.mtp != null and mtp_depth > 0,
            .has_dflash2 = df2_plan_opt != null,
            .df2_layers = if (df2_plan_opt) |dp| dp.config.num_hidden_layers else 0,
            .df2_hkv = if (df2_plan_opt) |dp| dp.config.num_key_value_heads else 2,
            .df2_head_dim = if (df2_plan_opt) |dp| dp.config.head_dim else 128,
            .df2_ring_cap = if (df2_plan_opt) |dp| dp.config.sliding_window else 0,
            .df2_sliding_window = if (df2_plan_opt) |dp| dp.config.sliding_window else 0,
            .df2_num_taps = if (df2_plan_opt) |dp| @intCast(dp.config.num_target_layers) else 0,
            .hc_count = resolved_cfg.hc_count,
            .hidden_size = resolved_cfg.hidden_size,
        };
        const total_state_bytes = alignArenaCapacity(try planStateArenaBytes(allocator, state_spec));

        const fast_caps = forward_dataflow.FastWeightCaps.fromWeights(weights, supports_nax);
        var drafter_standalone_scratch: u64 = 0;
        var drafter_chained_scratch: u64 = 0;
        if (df2_plan_opt) |dp| {
            const max_append_rows = @min(dp.config.sliding_window, @max(resolved_chunk, MAX_STEP_TOKENS));
            const app_b = drafter_dflash2.maxAppendScratchBytes(dp.config, active_route, max_append_rows);
            const drf_b = drafter_dflash2.maxDraftScratchBytes(dp.config, active_route, drafter_dflash2.MAX_BLOCK_SIZE);
            drafter_standalone_scratch = app_b;
            drafter_chained_scratch = app_b + drf_b;
        } else if (state_spec.has_mtp) {
            // HINT8 keeps 16 MiB (`MAX_OBSERVE_ROWS = 1024`); oQ4e needs 64 MiB + 8 MiB split-K
            // for 1-CB draft chain (<= 24 MiB) and in-CB `encodeObserveTrunk` (`MAX_OBSERVE_ROWS_OQ4E = 256`, ~48 MiB).
            drafter_chained_scratch = if (active_route == .oq4e)
                alignUp(64 * 1024 * 1024 + 8 * 1024 * 1024, 4096)
            else
                16 * 1024 * 1024;
        }

        const scratch_bytes = alignArenaCapacity(forward_dataflow.computeExecutorScratchBytesFull(
            resolved_cfg,
            active_route,
            context_window,
            resolved_chunk,
            MAX_STEP_TOKENS,
            gdn_hv,
            gdn_hk,
            gdn_dk,
            sh_inter,
            ple_emb_dim,
            ple_k_size,
            has_ple_layer,
            ple_n_heads,
            fast_caps,
            drafter_standalone_scratch,
            drafter_chained_scratch,
            prefill_router,
        ));

        // Prove inside `planOpen` (before allocating or reading weights) that `scratch_bytes`
        // covers every step regime AND drafter standalone/chained scratch (P27, P31, NB3).
        {
            const prefill_spec: forward_dataflow.StepScratchSpec = .{
                .cfg = resolved_cfg,
                .active_route = active_route,
                .regime = .prefill,
                .tokens_in_step = resolved_chunk,
                .qsa_nb = qsa_pool_blocks,
                .gdn_hv = gdn_hv,
                .gdn_hk = gdn_hk,
                .gdn_dk = gdn_dk,
                .sh_inter = sh_inter,
                .ple_emb_dim = ple_emb_dim,
                .ple_k_size = ple_k_size,
                .has_ple = has_ple_layer,
                .ple_n_heads = ple_n_heads,
                .ple_ngram_size = @max(resolved_cfg.ple.ngram_size, 2),
                .emit_logits = true,
                .fast_caps = fast_caps,
                .prefill_router = prefill_router,
            };
            var verify_spec = prefill_spec;
            verify_spec.regime = .tree_verify;
            verify_spec.tokens_in_step = MAX_STEP_TOKENS;
            var verify8_spec = prefill_spec;
            verify8_spec.regime = .tree_verify;
            verify8_spec.tokens_in_step = @min(MAX_STEP_TOKENS, 8);
            var decode_spec = prefill_spec;
            decode_spec.regime = .decode_batch;
            decode_spec.tokens_in_step = 1;
            var sub_unpack_spec = prefill_spec;
            sub_unpack_spec.regime = .prefill;
            sub_unpack_spec.tokens_in_step = @min(resolved_chunk, forward_dataflow.HINT4L_UNPACK_MIN_M - 1);
            var router_splitk_bytes: u64 = 0;
            if (active_route == .hint8 and prefill_router == .bf16 and resolved_chunk >= 65) {
                var splitk_spec = prefill_spec;
                splitk_spec.regime = .prefill;
                splitk_spec.tokens_in_step = @min(resolved_chunk, 1023);
                router_splitk_bytes = forward_dataflow.exactStepScratchBytes(splitk_spec);
            }

            const verify8_chained = alignUp(
                forward_dataflow.exactStepPersistentBytes(verify8_spec) + drafter_chained_scratch,
                4096,
            );
            const prefill_mtp_observe: u64 = if (drafter_standalone_scratch == 0 and drafter_chained_scratch > 0)
                alignUp(forward_dataflow.exactStepPersistentBytes(prefill_spec) + drafter_chained_scratch, 4096)
            else
                0;
            const needed_scratch = @max(
                @max(forward_dataflow.exactStepScratchBytes(prefill_spec), forward_dataflow.exactStepScratchBytes(verify_spec)),
                @max(
                    @max(forward_dataflow.exactStepScratchBytes(decode_spec), @max(forward_dataflow.exactStepScratchBytes(sub_unpack_spec), router_splitk_bytes)),
                    @max(@max(verify8_chained, alignUp(drafter_standalone_scratch, 4096)), prefill_mtp_observe),
                ),
            );
            std.debug.assert(scratch_bytes >= needed_scratch);
            if (scratch_bytes < needed_scratch) return error.ArenaOutOfMemory;
        }

        // 8. Total memory budget check INCLUDING drafter BEFORE allocating or reading any weights (P09, P10).
        const total_gpu_bytes: u64 = w_arena_bytes + ple_arena_bytes + total_state_bytes + scratch_bytes + df2_arena_bytes;
        if (memory_budget_bytes > 0 and total_gpu_bytes > memory_budget_bytes) {
            model_weights.Refusal.setOpt(
                refusal_out,
                "memory budget exceeded for ctx={d} chunk={d}: needed={d} (weights={d} ple={d} state={d} scratch={d} drafter={d}) > budget={d}",
                .{ context_window, resolved_chunk, total_gpu_bytes, w_arena_bytes, ple_arena_bytes, total_state_bytes, scratch_bytes, df2_arena_bytes, memory_budget_bytes },
            );
            return error.MemoryBudgetExceeded;
        }

        return .{
            .allocator = allocator,
            .idx = idx,
            .resolved_cfg = resolved_cfg,
            .active_route = active_route,
            .resolved_chunk = resolved_chunk,
            .prefix = prefix,
            .load_opts = load_opts,
            .ext_ple_index = ext_ple_index,
            .ext_ple_prefix = ext_ple_prefix,
            .ple_arena_bytes = ple_arena_bytes,
            .weights_arena_bytes = w_arena_bytes,
            .gdn_hv = gdn_hv,
            .gdn_hk = gdn_hk,
            .gdn_dk = gdn_dk,
            .gdn_qkv_dim = gdn_qkv_dim,
            .gdn_conv_k = gdn_conv_k,
            .sh_inter = sh_inter,
            .ple_emb_dim = ple_emb_dim,
            .ple_k_size = ple_k_size,
            .has_ple_layer = has_ple_layer,
            .ple_n_heads = ple_n_heads,
            .qsa_pool_blocks = qsa_pool_blocks,
            .fast_caps = fast_caps,
            .mtp_depth = mtp_depth,
            .df2_path = df2_path_owned,
            .df2_missing_path = df2_missing_path_owned,
            .df2_unsupported_reason = df2_unsupported_reason_owned,
            .df2_q4 = df2_q4,
            .df2_tap_mode = df2_tap_mode,
            .df2_layer_shift = df2_layer_shift,
            .df2_plan = df2_plan_opt,
            .dflash2_arena_bytes = df2_arena_bytes,
            .verify_ready = is_verify_ready,
            .state_spec = state_spec,
            .state_arena_bytes = total_state_bytes,
            .scratch_arena_bytes = scratch_bytes,
            .drafter_standalone_scratch_bytes = drafter_standalone_scratch,
            .drafter_chained_scratch_bytes = drafter_chained_scratch,
            .total_gpu_bytes = total_gpu_bytes,
        };
    }

    pub fn init(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        context_window: u32,
        prefill_chunk: u32,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        ple_ngram_mut: ?*ple_hash.NgramHash,
        draft_model_path: ?[]const u8,
    ) ExecutorError!MetalExecutor {
        return initWithSuppressMask(
            allocator,
            model_dir,
            cfg,
            active_route,
            context_window,
            prefill_chunk,
            max_concurrent,
            memory_budget_bytes,
            ple_ngram_mut,
            null,
            draft_model_path,
            null,
        );
    }

    pub fn initWithSuppressMask(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        context_window: u32,
        prefill_chunk: u32,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        ple_ngram_mut: ?*ple_hash.NgramHash,
        suppress_mask_host: ?[]const bool,
        draft_model_path: ?[]const u8,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!MetalExecutor {
        return initWithOptions(
            allocator,
            model_dir,
            cfg,
            active_route,
            context_window,
            prefill_chunk,
            route.DEFAULT_PREFILL_ROUTER,
            max_concurrent,
            memory_budget_bytes,
            ple_ngram_mut,
            suppress_mask_host,
            draft_model_path,
            refusal_out,
        );
    }

    pub fn initWithOptions(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        context_window: u32,
        prefill_chunk: u32,
        prefill_router: route.PrefillRouter,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        ple_ngram_mut: ?*ple_hash.NgramHash,
        suppress_mask_host: ?[]const bool,
        draft_model_path: ?[]const u8,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!MetalExecutor {
        var ctx = try qs.Context.init(allocator);
        errdefer ctx.deinit();
        if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) {
            return error.MetalNaxUnavailable;
        }

        // Single-owner open plan BEFORE warming PSOs, allocating arenas, or reading any weight bytes.
        var open_plan = try planOpenWithRouter(
            allocator,
            model_dir,
            cfg,
            active_route,
            context_window,
            prefill_chunk,
            prefill_router,
            max_concurrent,
            memory_budget_bytes,
            if (ple_ngram_mut) |p| p else null,
            .fromDevice(&ctx.dev),
            ctx.dev.info.supportsNax(),
            draft_model_path,
            refusal_out,
        );
        defer open_plan.deinit();

        const resolved_chunk = open_plan.resolved_chunk;
        const resolved_cfg = open_plan.resolved_cfg;
        const t_init_0 = gpu_step.monotonicNowNs();
        try registerServedMetallib(ctx.dev);
        const t_after_metallib = gpu_step.monotonicNowNs();
        const rt_before_load = runtimeCompileCount(ctx.dev);
        var warmed_psos: usize = 0;
        if (served_capture.warmServedPipelines(allocator, &ctx, active_route)) |n| {
            warmed_psos = n;
        } else |err| {
            std.log.warn("qwen4: served pipeline load-time creation skipped ({s})", .{@errorName(err)});
        }
        const t_after_warm = gpu_step.monotonicNowNs();
        const rt_after_load = logRuntimeCompiles(ctx.dev, rt_before_load, "load");

        // Reuse the single `CheckpointIndex` already built by `planOpen` (`qwen4#72`, zero double header scan).
        const idx = &open_plan.idx;

        const w_arena_bytes = open_plan.weights_arena_bytes;
        var weights_arena = try ctx.createArena(@intCast(w_arena_bytes));
        errdefer weights_arena.deinit();
        // Wire weights_arena into MTLResidencySet under MemoryLedger's wired_limit BEFORE the
        // first GPU command buffer (`prep_cb`); if the limit refuses, continue unwired and
        // report `wired_arenas=N/M` in `qwen4[init_timing]`.
        _ = weights_arena.buf.wire();

        var real_load_opts = open_plan.load_opts;
        real_load_opts.refusal = refusal_out;
        var weights = try model_weights.loadModelWeightsWithOptions(allocator, &weights_arena, idx, resolved_cfg, active_route, null, real_load_opts);
        errdefer weights.deinit();
        weights.setSuppressMask(suppress_mask_host, null);
        const t_after_weights = gpu_step.monotonicNowNs();

        // Optional external PLE table directory (exact planned size & cached index from `open_plan`, P06, `#72`).
        var ple_arena_opt: ?qs.Arena = null;
        errdefer if (ple_arena_opt) |*pa| pa.deinit();
        if (open_plan.ext_ple_index) |*ext_idx| {
            var pa = try ctx.createArena(@intCast(open_plan.ple_arena_bytes));
            errdefer pa.deinit();
            var lb_ext: [256]u8 = undefined;
            const ple_li: u32 = resolved_cfg.ple_layer_idx orelse 1;
            const epfx = open_plan.ext_ple_prefix orelse weights.prefix;
            const lbase = std.fmt.bufPrint(&lb_ext, "{s}.layers.{d}", .{ epfx, ple_li }) catch return error.MissingPleTable;
            const res = (try mw.loadWrappedPleTableAny(&pa, ext_idx, lbase)) orelse return error.MissingPleTable;
            weights.ple_table = res.table;
            weights.ple_format = res.format;
            weights.ple_row_bytes = res.row_bytes;
            weights.loaded_tensors += res.shard_count;
            weights.resident_bytes += res.table.nbytes();
            _ = pa.buf.wire();
            ple_arena_opt = pa;
        }

        if (ple_ngram_mut) |nh| {
            if (resolved_cfg.has_ple) {
                var lb: [256]u8 = undefined;
                const ple_li: u32 = resolved_cfg.ple_layer_idx orelse 1;
                const lbase = std.fmt.bufPrint(&lb, "{s}.layers.{d}", .{ weights.prefix, ple_li }) catch return error.InvalidPleHashOverride;
                try model_weights.maybeOverridePleHash(idx, lbase, nh, refusal_out);
            }
        }
        const t_after_ple = gpu_step.monotonicNowNs();

        const gdn_hv = open_plan.gdn_hv;
        const gdn_hk = open_plan.gdn_hk;
        const gdn_dk = open_plan.gdn_dk;
        const sh_inter = open_plan.sh_inter;
        const ple_emb_dim = open_plan.ple_emb_dim;
        const ple_k_size = open_plan.ple_k_size;
        const has_ple_layer = open_plan.has_ple_layer;
        const ple_n_heads = open_plan.ple_n_heads;
        const qsa_pool_blocks = open_plan.qsa_pool_blocks;
        const df2_tap_mode = open_plan.df2_tap_mode;
        const df2_layer_shift = open_plan.df2_layer_shift;
        const is_verify_ready = open_plan.verify_ready;
        const state_spec = open_plan.state_spec;
        const total_state_bytes = open_plan.state_arena_bytes;
        const fast_caps = open_plan.fast_caps;
        const scratch_bytes = open_plan.scratch_arena_bytes;

        var state_arena = try ctx.createArena(@intCast(total_state_bytes));
        errdefer state_arena.deinit();
        _ = state_arena.buf.wire();

        var scratch_arena = ctx.createArena(@intCast(scratch_bytes)) catch |err| {
            std.log.err(
                "qwen4: scratch arena alloc failed for ctx={d} chunk={d}: requested={d} bytes ({s})",
                .{ context_window, resolved_chunk, scratch_bytes, @errorName(err) },
            );
            return err;
        };
        errdefer scratch_arena.deinit();
        _ = scratch_arena.buf.wire();

        // Startup invariant check: `planOpen` already proved `scratch_bytes` covers every regime
        // and drafter scratch before weights were read; dry-run assert on the live arena.
        const prefill_spec: forward_dataflow.StepScratchSpec = .{
            .cfg = resolved_cfg,
            .active_route = active_route,
            .regime = .prefill,
            .tokens_in_step = resolved_chunk,
            .qsa_nb = qsa_pool_blocks,
            .gdn_hv = gdn_hv,
            .gdn_hk = gdn_hk,
            .gdn_dk = gdn_dk,
            .sh_inter = sh_inter,
            .ple_emb_dim = ple_emb_dim,
            .ple_k_size = ple_k_size,
            .has_ple = has_ple_layer,
            .ple_n_heads = ple_n_heads,
            .ple_ngram_size = @max(resolved_cfg.ple.ngram_size, 2),
            .emit_logits = true,
            .fast_caps = fast_caps,
            .prefill_router = prefill_router,
        };
        _ = forward_dataflow.dryRunVerifyScratch(&scratch_arena, prefill_spec) catch unreachable;
        if (active_route == .hint8 and prefill_router == .bf16 and resolved_chunk >= 65) {
            var splitk_spec = prefill_spec;
            splitk_spec.regime = .prefill;
            splitk_spec.tokens_in_step = @min(resolved_chunk, 1023);
            _ = forward_dataflow.dryRunVerifyScratch(&scratch_arena, splitk_spec) catch unreachable;
        }
        var verify_spec = prefill_spec;
        verify_spec.regime = .tree_verify;
        verify_spec.tokens_in_step = MAX_STEP_TOKENS;
        _ = forward_dataflow.dryRunVerifyScratch(&scratch_arena, verify_spec) catch unreachable;
        var verify8_spec = prefill_spec;
        verify8_spec.regime = .tree_verify;
        verify8_spec.tokens_in_step = @min(MAX_STEP_TOKENS, 8);
        _ = forward_dataflow.dryRunVerifyScratchWithExtra(&scratch_arena, verify8_spec, open_plan.drafter_chained_scratch_bytes) catch unreachable;
        std.debug.assert(open_plan.drafter_standalone_scratch_bytes <= scratch_arena.capacity());
        var decode_spec = prefill_spec;
        decode_spec.regime = .decode_batch;
        decode_spec.tokens_in_step = 1;
        _ = forward_dataflow.dryRunVerifyScratch(&scratch_arena, decode_spec) catch unreachable;
        var sub_unpack_spec = prefill_spec;
        sub_unpack_spec.regime = .prefill;
        sub_unpack_spec.tokens_in_step = @min(resolved_chunk, forward_dataflow.HINT4L_UNPACK_MIN_M - 1);
        _ = forward_dataflow.dryRunVerifyScratch(&scratch_arena, sub_unpack_spec) catch unreachable;
        const t_after_alloc = gpu_step.monotonicNowNs();

        // Load-time GPU pre-quantization of MoE routers (staged through `scratch_arena` instead of
        // keeping 40 MiB of orphaned `router_ek` permanently in `weights_arena`, `qwen4#72`),
        // H=256 rotation of `shared_expert_gate`, and RoPE `inv_freq` via `#49` `turbonax_quant`.
        const pre_first_cb_rset_slots = countActiveResidencySlots(&ctx);
        const pre_first_cb_wired_bytes = ctx.holdContext().wiredBytes();
        const t_prep_0 = gpu_step.monotonicNowNs();
        {
            const router_stage_bytes: usize = 256 * 2048 * 2 + qs.arena.ARENA_ALIGN;
            const max_batch: usize = @max(scratch_arena.capacity() / router_stage_bytes, 1);
            var layer_idx: usize = 0;
            var did_rope = (weights.attn_rope_inv_freq_f32 == null);
            while (!did_rope or layer_idx < weights.layers.len) {
                var batch_has_work = !did_rope;
                const scan_start = layer_idx;
                var queued_routers: usize = 0;
                var scan = scan_start;
                while (scan < weights.layers.len and queued_routers < max_batch) : (scan += 1) {
                    const lw = weights.layers[scan];
                    if (lw.moe.router_q != null and lw.moe.router_s != null and lw.moe.sg_rot_f32 != null and
                        lw.moe.router == .bf16 and lw.moe.shared_expert_gate == .bf16)
                    {
                        batch_has_work = true;
                        queued_routers += 1;
                    }
                }
                if (!batch_has_work) break;

                try scratch_arena.reset();
                var prep_cb = try ctx.beginCommandBuffer(false);
                errdefer prep_cb.release();
                var prep_enc = try prep_cb.beginComputeConcurrent();
                errdefer prep_enc.end();
                if (!did_rope) {
                    if (weights.attn_rope_inv_freq_f32) |inv_f32| {
                        _ = try qwen4_model.dispatch.encodeRopeInvFreqF32(ctx.dev, &ctx.pipelines, &prep_enc, .{
                            .out_f32 = inv_f32,
                            .theta = resolved_cfg.rope_theta,
                        });
                    }
                    did_rope = true;
                }
                for (weights.layers[scan_start..scan]) |lw| {
                    const rq = lw.moe.router_q orelse continue;
                    const rs = lw.moe.router_s orelse continue;
                    const sgr = lw.moe.sg_rot_f32 orelse continue;
                    const seg_bf16 = switch (lw.moe.shared_expert_gate) {
                        .bf16 => |t| t,
                        else => continue,
                    };
                    const r_src: qs.Tensor = if (lw.moe.router_ek) |rek| rek else blk_stage: {
                        const rke = switch (lw.moe.router) {
                            .bf16 => |t| t,
                            else => continue,
                        };
                        if (rke.ndim != 2 or rke.shape[0] != 2048 or rke.shape[1] != 256) continue;
                        const st_ek = try scratch_arena.allocTensor(&.{ 256, 2048 }, .bfloat16);
                        const src_s = rke.hostSlice(u16) orelse return error.HostSliceUnavailable;
                        const dst_s = st_ek.hostSlice(u16) orelse return error.HostSliceUnavailable;
                        for (0..256) |e| {
                            for (0..2048) |k| {
                                dst_s[e * 2048 + k] = src_s[k * 256 + e];
                            }
                        }
                        break :blk_stage st_ek;
                    };
                    _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &prep_enc, .{
                        .x = r_src,
                        .q = rq,
                        .s = rs,
                        .variant = .r1,
                    });
                    var seg_2d = try qs.Tensor.initContiguous(seg_bf16.mtlBuf(), seg_bf16.byteOffset(), seg_bf16.hostPtr(), &.{ 1, 2048 }, .bfloat16);
                    seg_2d.owner = seg_bf16.owner;
                    var sgr_2d = try qs.Tensor.initContiguous(sgr.mtlBuf(), sgr.byteOffset(), sgr.hostPtr(), &.{ 1, 2048 }, .float32);
                    sgr_2d.owner = sgr.owner;
                    _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &prep_enc, .{
                        .x = seg_2d,
                        .x_rot = sgr_2d,
                    });
                }
                prep_enc.end();
                _ = try prep_cb.commitAndWait();
                try scratch_arena.reset();
                layer_idx = scan;
            }
        }
        const t_prep_1 = gpu_step.monotonicNowNs();

        // Execute pending load-time BF16 -> Q4-G64 MTP quantization jobs via `scratch_arena`
        // AND load-time HINT8 -> Q2-G64 LM-head quantization BEFORE prefault so all quantized
        // weights are populated and resident in `weights_arena`.
        try executePendingMtpQ4Jobs(&ctx, &scratch_arena, idx, &weights);
        const t_after_mtp_q4 = gpu_step.monotonicNowNs();
        try executeLmHeadQ2Quant(&ctx, &weights);
        const t_after_lm_q2 = gpu_step.monotonicNowNs();

        var dflash2_opt: ?drafter_dflash2.DFlash2Weights = if (open_plan.df2_path) |df2_dir|
            try drafter_dflash2.loadFromDirWithPlan(allocator, &ctx, &scratch_arena, df2_dir, active_route, open_plan.df2_q4, open_plan.df2_plan.?)
        else
            null;
        errdefer if (dflash2_opt) |*dw| dw.deinit();
        if (dflash2_opt) |*dw| {
            if (dw.arena) |*da| {
                _ = da.buf.wire();
            }
        }
        const t_after_dflash2 = gpu_step.monotonicNowNs();
        const fc_warmed_psos = try warmModelFixedFcPipelines(
            ctx.dev,
            &ctx.pipelines,
            resolved_cfg,
            &weights,
            if (dflash2_opt) |*dw| dw else null,
        );
        weights.fc_pipelines_prewarmed = (ctx.dev.vt.kind == .metal);
        if (dflash2_opt) |*dw| dw.fc_pipelines_prewarmed = (ctx.dev.vt.kind == .metal);
        const t_after_fc_warm = gpu_step.monotonicNowNs();

        var state_sink: StateArenaSink = .{ .load = &state_arena };
        const slot_states = try buildSlotStatesWithSink(allocator, &state_sink, state_spec);
        errdefer {
            for (slot_states) |*sl| freeSlotStateSlices(allocator, sl);
            allocator.free(slot_states);
        }
        const dflash2_slots = try buildDFlash2SlotsWithSink(allocator, &state_sink, state_spec);
        errdefer {
            for (dflash2_slots) |*ds| ds.deinitSlices(allocator);
            if (dflash2_slots.len > 0) allocator.free(dflash2_slots);
        }

        var live_arenas_buf: [5]*const qs.Arena = undefined;
        var live_arenas_len: usize = 0;
        live_arenas_buf[live_arenas_len] = &weights_arena;
        live_arenas_len += 1;
        if (ple_arena_opt) |*pa| {
            live_arenas_buf[live_arenas_len] = pa;
            live_arenas_len += 1;
        }
        if (dflash2_opt) |*dw| {
            if (dw.arena) |*da| {
                live_arenas_buf[live_arenas_len] = da;
                live_arenas_len += 1;
            }
        }
        live_arenas_buf[live_arenas_len] = &state_arena;
        live_arenas_len += 1;
        live_arenas_buf[live_arenas_len] = &scratch_arena;
        live_arenas_len += 1;
        const residency_audit = inspectArenaResidency(&ctx, live_arenas_buf[0..live_arenas_len]);

        // Load-time GPU prefault + residency flush AFTER every arena exists (`weights_arena`,
        // optional `ple_arena`, optional `dflash2.arena`, `state_arena`, `scratch_arena`).
        //   1. Read-only 1-word-per-16KiB-page GPU touch across `weights_arena`, `ple_arena`,
        //      `dflash2.arena`, and `state_arena` maps all resident GPU page-table entries (`IOPT`) at load.
        //   2. 1-word-per-16KiB-page GPU write-touch (`qwen4_gpu_write_touch_pages_u32`, `qwen4#72`)
        //      across `scratch_arena` + KV/QSA/DFlash2 caches faults all demand-zero physical pages
        //      with 4,096x less write traffic than full zero-fill (tiny `< 16 KiB` tails still zero-filled).
        //   3. Single `commitAndWait()` flushes `MTLResidencySet` (`st->dirty = 0`) before Request #1.
        const t_before_prefault = gpu_step.monotonicNowNs();
        {
            try scratch_arena.reset();
            var pf_cb = try ctx.beginCommandBuffer(false);
            errdefer pf_cb.release();
            var pf_enc = try pf_cb.beginComputeConcurrent();
            errdefer pf_enc.end();
            try prefaultArenaPages(ctx.dev, &ctx.pipelines, &pf_enc, &weights_arena, &scratch_arena);
            if (ple_arena_opt) |*pa| {
                try prefaultArenaPages(ctx.dev, &ctx.pipelines, &pf_enc, pa, &scratch_arena);
            }
            if (dflash2_opt) |*dw| {
                if (dw.arena) |*da| {
                    try prefaultArenaPages(ctx.dev, &ctx.pipelines, &pf_enc, da, &scratch_arena);
                }
            }
            try prefaultArenaPages(ctx.dev, &ctx.pipelines, &pf_enc, &state_arena, &scratch_arena);
            pf_enc.memoryBarrierBuffers();
            try writeTouchArenaPages(ctx.dev, &ctx.pipelines, &pf_enc, &scratch_arena);
            for (slot_states) |sl| {
                for (sl.kv_k_caches) |t| try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, t);
                for (sl.kv_v_caches) |t| try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, t);
                for (sl.qsa_k_pools) |t| try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, t);
                for (sl.qsa_k_raw_tails) |t| try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, t);
                if (sl.mtp) |ms| {
                    try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, ms.k_cache);
                    try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, ms.v_cache);
                    try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, ms.qsa_k_pool);
                    try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, ms.qsa_k_raw_tail);
                }
            }
            for (dflash2_slots) |ds| {
                for (ds.k_rings) |t| try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, t);
                for (ds.v_rings) |t| try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, t);
                for (ds.prefill_taps) |t| try writeTouchTensorPages(ctx.dev, &ctx.pipelines, &pf_enc, t);
            }
            pf_enc.end();
            _ = try pf_cb.commitAndWait();
            try scratch_arena.reset();
        }
        const t_after_prefault = gpu_step.monotonicNowNs();

        const rt_after_init = logRuntimeCompiles(ctx.dev, rt_after_load, "init");
        const t_init_done = gpu_step.monotonicNowNs();
        const trunk_moe_tag: []const u8 = if (weights.layers.len > 0) @tagName(weights.layers[0].moe.experts) else "none";
        const mtp_moe_tag: []const u8 = if (weights.mtp) |mw_b| switch (mw_b.moe.experts) {
            .hint4l => "hint4l_fast_dec",
            .q4_g64 => "q4_g64_fast_dec",
            .hint8 => "hint8_fast_dec",
            .bf16 => "bf16_generic_SLOW",
        } else "none";
        const q2_tag: []const u8 = if (weights.lm_head_q2 != null)
            (if (forward_dataflow.q2RerankK32Enabled()) "on(k=32)" else "on(k=16)")
        else
            "off";
        const gib_div: f64 = 1024.0 * 1024.0 * 1024.0;
        std.debug.print(
            "qwen4[init_timing]: metallib_ms={d:.2} warm_pso_ms={d:.2} warmed={d} fc_warm_ms={d:.2} fc_warmed={d} weights_ms={d:.2} unpack_ms={d:.2} state_scratch_ms={d:.2} prefault_ms={d:.2} total_ms={d:.2} scratch_mb={d:.1} rt_jit={d} ple_ms={d:.2} alloc_ms={d:.2} mtp_q4_ms={d:.2} lm_q2_ms={d:.2} dflash2_ms={d:.2} slots_ms={d:.2} pre_first_cb_rset={d} pre_first_cb_wired_gib={d:.2} rset_slots={d} wired_arenas={d}/{d} wired_gib={d:.2} wired_limit_gib={d:.2} wired_status={s}\n",
            .{
                gpu_step.elapsedMs(t_init_0, t_after_metallib),
                gpu_step.elapsedMs(t_after_metallib, t_after_warm),
                warmed_psos,
                gpu_step.elapsedMs(t_after_dflash2, t_after_fc_warm),
                fc_warmed_psos,
                gpu_step.elapsedMs(t_after_warm, t_after_weights),
                gpu_step.elapsedMs(t_prep_0, t_prep_1),
                gpu_step.elapsedMs(t_after_weights, t_before_prefault),
                gpu_step.elapsedMs(t_before_prefault, t_after_prefault),
                gpu_step.elapsedMs(t_init_0, t_init_done),
                @as(f64, @floatFromInt(scratch_bytes)) / (1024.0 * 1024.0),
                rt_after_init -| rt_before_load,
                gpu_step.elapsedMs(t_after_weights, t_after_ple),
                gpu_step.elapsedMs(t_after_ple, t_after_alloc),
                gpu_step.elapsedMs(t_prep_1, t_after_mtp_q4),
                gpu_step.elapsedMs(t_after_mtp_q4, t_after_lm_q2),
                gpu_step.elapsedMs(t_after_lm_q2, t_after_dflash2),
                gpu_step.elapsedMs(t_after_fc_warm, t_before_prefault),
                pre_first_cb_rset_slots,
                @as(f64, @floatFromInt(pre_first_cb_wired_bytes)) / gib_div,
                residency_audit.rset_slots,
                residency_audit.wired_count,
                residency_audit.total_count,
                @as(f64, @floatFromInt(residency_audit.wired_bytes)) / gib_div,
                @as(f64, @floatFromInt(residency_audit.wired_limit)) / gib_div,
                residency_audit.statusTag(),
            },
        );
        var df2_tag_buf: [128]u8 = undefined;
        const df2_tag: []const u8 = if (dflash2_opt) |dw|
            std.fmt.bufPrint(&df2_tag_buf, "dflash2(L={d},W={d},q4={},tap={s},shift={d},mb={d:.1})", .{
                dw.config.num_hidden_layers,
                drafter_dflash2.configuredMaxDraft(dw.config.draftCount()) + 1,
                dw.quantized_q4,
                @tagName(df2_tap_mode),
                df2_layer_shift,
                @as(f64, @floatFromInt(dw.resident_bytes)) / (1024.0 * 1024.0),
            }) catch "dflash2"
        else
            "off";
        std.debug.print(
            "qwen4[route_audit]: route={s} prefill_chunk={d} prefill_router={s} trunk_moe={s} mtp_moe={s} dflash2={s} lm_head={s} q2_lm_head={s} fallback_debug={s} rt_jit={d}\n",
            .{
                @tagName(active_route),
                resolved_chunk,
                if (active_route == .hint8) prefill_router.name() else "bf16",
                trunk_moe_tag,
                mtp_moe_tag,
                df2_tag,
                @tagName(weights.lm_head),
                q2_tag,
                @tagName(forward_dataflow.fallbackDebugMode()),
                rt_after_init -| rt_before_load,
            },
        );

        const dflash2_path_owned: ?[]u8 = if (open_plan.df2_path) |p| try allocator.dupe(u8, p) else null;
        errdefer if (dflash2_path_owned) |p| allocator.free(p);
        const dflash2_missing_owned: ?[]u8 = if (open_plan.df2_missing_path) |p| try allocator.dupe(u8, p) else null;
        errdefer if (dflash2_missing_owned) |p| allocator.free(p);
        const dflash2_unsupported_owned: ?[]u8 = if (open_plan.df2_unsupported_reason) |r| try allocator.dupe(u8, r) else null;
        errdefer if (dflash2_unsupported_owned) |r| allocator.free(r);

        return .{
            .allocator = allocator,
            .cfg = resolved_cfg,
            .active_route = active_route,
            .context_window = context_window,
            .prefill_chunk = resolved_chunk,
            .max_concurrent = max_concurrent,
            .ctx = ctx,
            .weights_arena = weights_arena,
            .ple_arena = ple_arena_opt,
            .state_arena = state_arena,
            .scratch_arena = scratch_arena,
            .weights = weights,
            .dflash2 = dflash2_opt,
            .dflash2_path = dflash2_path_owned,
            .dflash2_missing_path = dflash2_missing_owned,
            .dflash2_unsupported_reason = dflash2_unsupported_owned,
            .dflash2_slots = dflash2_slots,
            .dflash2_tap_mode = df2_tap_mode,
            .dflash2_layer_shift = df2_layer_shift,
            .slot_states = slot_states,
            .last_runtime_compile_count = rt_after_init,
            .verify_ready = is_verify_ready,
        };
    }

    /// Total GPU arena bytes actually allocated by `init` across weights, external PLE, slot state,
    /// scratch, and optional DFlash2 drafter (matches `planOpen.total_gpu_bytes` / `cLoadBytes`, P11).
    pub fn allocatedGpuArenaBytes(self: *const MetalExecutor) u64 {
        var total: u64 = self.weights_arena.capacity() +
            self.state_arena.capacity() +
            self.scratch_arena.capacity();
        if (self.ple_arena) |pa| total += pa.capacity();
        if (self.dflash2) |dw| {
            if (dw.arena) |da| total += da.capacity();
        }
        return total;
    }

    pub fn deinit(self: *MetalExecutor) void {
        if (self.dflash2_path) |p| self.allocator.free(p);
        if (self.dflash2_missing_path) |p| self.allocator.free(p);
        if (self.dflash2_unsupported_reason) |r| self.allocator.free(r);
        for (self.dflash2_slots) |*ds| ds.deinitSlices(self.allocator);
        if (self.dflash2_slots.len > 0) self.allocator.free(self.dflash2_slots);
        if (self.dflash2) |*dw| dw.deinit();
        for (self.slot_states) |*sl| freeSlotStateSlices(self.allocator, sl);
        self.allocator.free(self.slot_states);
        self.weights.deinit();
        self.scratch_arena.deinit();
        self.state_arena.deinit();
        if (self.ple_arena) |*pa| pa.deinit();
        self.weights_arena.deinit();
        self.ctx.deinit();
    }

    pub fn resetSlotState(self: *MetalExecutor, slot: u32) void {
        if (slot >= self.slot_states.len) return;
        const sl = &self.slot_states[slot];
        sl.dflash2_tap_enabled = true;
        if (!sl.dirty and sl.kv_pos == 0) return;
        for (sl.gdn_states) |st| {
            if (st.raw.dtype == .bfloat16) {
                @memset(st.raw.hostSlice(u16).?, 0);
            } else {
                @memset(st.raw.hostSlice(f32).?, 0.0);
            }
        }
        for (sl.gdn_conv_states) |cs| @memset(cs.hostSlice(u16).?, 0);
        if (sl.gdn_states_alt) |alts| {
            for (alts) |st| {
                if (st.raw.dtype == .bfloat16) {
                    @memset(st.raw.hostSlice(u16).?, 0);
                } else {
                    @memset(st.raw.hostSlice(f32).?, 0.0);
                }
            }
        }
        if (sl.gdn_conv_states_alt) |calts| {
            for (calts) |cs| @memset(cs.hostSlice(u16).?, 0);
        }
        sl.gdn_buf_idx = 0;
        // KV caches (`kv_k_caches`, `kv_v_caches`) and QSA pools/tails (`qsa_k_pools`, `qsa_k_raw_tails`)
        // are never read past `kv_pos` / `qsa_nb_cached` / `qsa_k_tail_lens`, so skipping the 640 MB
        // zero-fill avoids multi-millisecond host memset stalls on every request.
        @memset(sl.qsa_k_tail_lens, 0);
        @memset(sl.qsa_nb_cached, 0);
        if (sl.ple_conv_state) |pcs| @memset(pcs.hostSlice(u16).?, 0);
        sl.ple_conv_valid = false;
        sl.ple_prev_toks = @splat(0);
        sl.ple_prev_valid = false;
        @memset(sl.logits_f32.hostSlice(f32).?, 0.0);
        if (sl.verify_capture) |*vc| vc.clearActive();
        if (sl.mtp) |*ms| {
            ms.reset();
            @memset(ms.last_stream.hostSlice(u16).?, 0);
            @memset(ms.draft_stream.hostSlice(u16).?, 0);
            @memset(ms.draft_k.hostSlice(u16).?, 0);
            @memset(ms.draft_v.hostSlice(u16).?, 0);
            @memset(ms.draft_kraw.hostSlice(u16).?, 0);
            @memset(ms.qsa_k_raw_tail.hostSlice(u16).?, 0);
        }
        if (slot < self.dflash2_slots.len) {
            self.dflash2_slots[slot].reset();
        }
        sl.dflash2_tap = null;
        sl.dflash2_tap_captured_rows = 0;
        sl.dflash2_tap_enabled = true;
        sl.mtp_observe_enabled = true;
        sl.kv_pos = 0;
        sl.dirty = false;
    }

    /// Gates per-request DFlash2 target-layer tap capture & append work on `slot`.
    /// Set to `false` on non-speculative requests (`no_drafts`, `temperature > 0`, `logprobs > 0`)
    /// or leading prefill chunks completely evicted by later chunks.
    pub fn setSlotDFlash2TapEnabled(self: *MetalExecutor, slot: u32, enabled: bool) void {
        if (slot < self.slot_states.len) {
            self.slot_states[slot].dflash2_tap_enabled = enabled;
        }
    }

    /// Enables/disables per-slot MTP trunk observation (`encodeObserveTrunk`).
    /// Set to `false` on non-speculative requests and on oQ4e prompts past
    /// `PROVED_OQ4E_VERIFY_MAX_KEYS` so 16K prompts pay zero observe overhead.
    pub fn setSlotMtpObserveEnabled(self: *MetalExecutor, slot: u32, enabled: bool) void {
        if (slot < self.slot_states.len) {
            self.slot_states[slot].mtp_observe_enabled = enabled;
        }
    }

    pub fn dflash2SlidingWindow(self: *const MetalExecutor) u32 {
        return if (self.dflash2) |dw| dw.config.sliding_window else 0;
    }

    pub fn rewindSlotState(self: *MetalExecutor, slot: u32, new_len: u32) void {
        if (slot >= self.slot_states.len) return;
        if (new_len == 0) {
            self.resetSlotState(slot);
            return;
        }
        const sl = &self.slot_states[slot];
        if (new_len <= sl.kv_pos) {
            sl.kv_pos = new_len;
            const qsa_blk_sz: u32 = @max(self.cfg.qsa.compress_ratio, 1);
            const keep_nb: u32 = new_len / qsa_blk_sz;
            const keep_rem: u32 = new_len % qsa_blk_sz;
            for (sl.qsa_nb_cached, sl.qsa_k_tail_lens) |*nb, *tl| {
                if (keep_nb < nb.*) {
                    nb.* = keep_nb;
                    tl.* = 0;
                } else if (keep_nb == nb.* and keep_rem < tl.*) {
                    tl.* = keep_rem;
                }
            }
        }
    }

    pub fn weightsResidentBytes(self: *const MetalExecutor) u64 {
        return self.weights.resident_bytes;
    }

    /// Single source of truth for splitting a prefill-with-logits call into Phase 1A (prefix
    /// chunks with `.prefill`, `emit_logits=false`) + Phase 1B (final prompt token alone with
    /// `.decode_batch`, `m=1`, `emit_logits=true`), matching upstream `qwen4_hint8`
    /// (`plugins/qwen4_hint8/src/qs_engine_v1.zig:1058-1176`) and `mlx-serve`
    /// (`generate/init.zig:573`, `plugin/driver.zig:1356-1361,1600-1619`).
    pub const PrefillSplit = struct {
        prefix_len: usize,
        tail_decode_one: bool,
    };

    pub fn planPrefillSplit(regime: forward_plan.ExecRegime, emit_logits: bool, token_len: usize) PrefillSplit {
        if (regime == .prefill and emit_logits and token_len > 0) {
            return .{
                .prefix_len = token_len - 1,
                .tail_decode_one = true,
            };
        }
        return .{
            .prefix_len = token_len,
            .tail_decode_one = false,
        };
    }

    fn logStepTiming(
        self: *MetalExecutor,
        phase: []const u8,
        m: usize,
        kv_pos_before: u32,
        emit_logits: bool,
        rcpt: gpu_step.StepReceipt,
        rt_before: u64,
    ) void {
        const rt_after = logRuntimeCompiles(self.ctx.dev, rt_before, phase);
        self.last_runtime_compile_count = rt_after;
        const rt_delta = rt_after -| rt_before;
        const call_idx = self.step_log_count;
        self.step_log_count +|= 1;
        if (call_idx < 16 or m >= 512 or rt_delta > 0) {
            const commit_wait_ms = rcpt.wall_elapsed_ms - rcpt.encode_elapsed_ms;
            const host_overhead_ms = commit_wait_ms - rcpt.gpu_elapsed_ms;
            std.debug.print(
                "qwen4[step_timing]: call={d} phase={s} m={d} kv_pos={d} emit={} encode_ms={d:.2} gpu_ms={d:.2} wall_ms={d:.2} commit_wait_ms={d:.2} host_overhead_ms={d:.2} rt_jit_delta={d}\n",
                .{
                    call_idx,
                    phase,
                    m,
                    kv_pos_before,
                    emit_logits,
                    rcpt.encode_elapsed_ms,
                    rcpt.gpu_elapsed_ms,
                    rcpt.wall_elapsed_ms,
                    commit_wait_ms,
                    host_overhead_ms,
                    rt_delta,
                },
            );
        }
    }

    const DFlash2TapPolicy = struct {
        allow_tap: bool = true,
        defer_append: bool = false,
        max_rows_override: ?u32 = null,
        tap_row_offset: u32 = 0,
    };

    const PreparedPendingDFlash2Append = struct {
        ds_before: drafter_dflash2.DFlash2SlotState,
        ds_after: drafter_dflash2.DFlash2SlotState,
        n_rows: u32,
        pos_arr: qs.Tensor,
    };

    /// Prepares a deferred prefill DFlash2 context append inside an already-reset `scratch_arena`
    /// BEFORE `beginCommandBuffer`, returning `null` when no pending prefill rows exist.
    fn preparePendingDFlash2Append(
        self: *MetalExecutor,
        slot: u32,
    ) ExecutorError!?PreparedPendingDFlash2Append {
        if (self.dflash2 == null or slot >= self.dflash2_slots.len) return null;
        const dw = &self.dflash2.?;
        const ds = &self.dflash2_slots[slot];
        if (ds.pending_append_rows == 0) return null;

        var ds_before = ds.*;
        if (ds_before.ctx_len == 0 or
            ds.pending_append_first_pos > ds_before.absLen() or
            ds.pending_append_rows >= dw.config.sliding_window)
        {
            ds_before.reset();
            ds_before.base_pos = ds.pending_append_first_pos;
        }
        const plan = try ds_before.planAppend(ds.pending_append_rows);
        const keep_in: u32 = plan.first_len + plan.wrap_len;
        const drop_in: u32 = ds.pending_append_rows -| keep_in;
        var ds_after = ds_before;
        ds_after.commitAppendPlan(plan);

        const pos_arr = try self.scratch_arena.allocTensor(&.{2}, .int32);
        const ps = pos_arr.hostSlice(i32).?;
        ps[0] = @intCast(ds.pending_append_first_pos + drop_in);
        ps[1] = @intCast(keep_in);

        return .{
            .ds_before = ds_before,
            .ds_after = ds_after,
            .n_rows = ds.pending_append_rows,
            .pos_arr = pos_arr,
        };
    }

    fn flushPendingDFlash2AppendSync(self: *MetalExecutor, slot: u32) ExecutorError!void {
        if (self.dflash2 == null or slot >= self.dflash2_slots.len) return;
        const ds = &self.dflash2_slots[slot];
        if (ds.pending_append_rows == 0) return;

        try self.scratch_arena.reset();
        const prep = (try self.preparePendingDFlash2Append(slot)) orelse return;
        const dw = &self.dflash2.?;
        var sc_cur = drafter_dflash2.ScratchCursor.fromArena(&self.scratch_arena);
        var cb = try self.ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        errdefer enc.end();
        _ = try drafter_dflash2.encodeAppendContext(
            self.ctx.dev,
            &self.ctx.pipelines,
            &enc,
            &sc_cur,
            prep.pos_arr,
            dw,
            &prep.ds_before,
            ds.prefill_taps,
            prep.n_rows,
        );
        enc.end();
        _ = try cb.commitAndWait();
        ds.* = prep.ds_after;
        ds.pending_append_rows = 0;
        ds.pending_append_first_pos = 0;
    }

    fn executeForwardAndUpdateDFlash2(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        regime: forward_plan.ExecRegime,
        emit_logits: bool,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
        tap_policy: DFlash2TapPolicy,
    ) ExecutorError!gpu_step.StepReceipt {
        return self.executeForwardAndUpdateDFlash2WithTopK(
            slot,
            tokens,
            regime,
            emit_logits,
            null,
            ple_ngram,
            telemetry,
            tap_policy,
        );
    }

    fn executeForwardAndUpdateDFlash2WithTopK(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        regime: forward_plan.ExecRegime,
        emit_logits: bool,
        topk_out_opt: ?forward_dataflow.TopKOutSpec,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
        tap_policy: DFlash2TapPolicy,
    ) ExecutorError!gpu_step.StepReceipt {
        const sl = &self.slot_states[slot];
        const kv0 = sl.kv_pos;
        const do_df2_tap = (regime != .tree_verify and
            sl.dflash2_tap_enabled and
            tap_policy.allow_tap and
            self.dflash2 != null and
            slot < self.dflash2_slots.len);
        var tap_views: [spec_decode.MAX_DFLASH2_TAPS]qs.Tensor = undefined;
        if (do_df2_tap) {
            const dw = &self.dflash2.?;
            const ds = &self.dflash2_slots[slot];
            if (!tap_policy.defer_append and ds.pending_append_rows > 0) {
                try self.flushPendingDFlash2AppendSync(slot);
            }
            const win = dw.config.sliding_window;
            const avail_rows: u32 = win -| tap_policy.tap_row_offset;
            const max_rows: u32 = @min(tap_policy.max_rows_override orelse win, avail_rows);
            if (max_rows > 0) {
                const row_off_b: usize = @as(usize, tap_policy.tap_row_offset) * @as(usize, dw.config.hidden_size) * 2;
                for (0..dw.config.num_target_layers) |ti| {
                    tap_views[ti] = if (row_off_b > 0)
                        try ds.prefill_taps[ti].advanceBytes(row_off_b)
                    else
                        ds.prefill_taps[ti];
                }
                sl.dflash2_tap = dw.config.toTapSpec(
                    self.dflash2_tap_mode,
                    self.dflash2_layer_shift,
                    max_rows,
                    tap_views[0..dw.config.num_target_layers],
                );
            } else {
                sl.dflash2_tap = null;
            }
            sl.dflash2_tap_captured_rows = 0;
        }
        defer if (do_df2_tap) {
            sl.dflash2_tap = null;
        };

        const rcpt = try forward_dataflow.executeForwardStepTreeWithTopK(
            &self.ctx,
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            regime,
            tokens,
            null,
            sl,
            emit_logits,
            topk_out_opt,
            null,
            ple_ngram,
            telemetry,
        );

        if (do_df2_tap and sl.dflash2_tap_captured_rows > 0) {
            const dw = &self.dflash2.?;
            const ds = &self.dflash2_slots[slot];
            const full_n: u32 = @intCast(tokens.len);
            const cap_n: u32 = sl.dflash2_tap_captured_rows;
            const drop_n: u32 = full_n -| cap_n;
            const rope_first_pos: u32 = kv0 + drop_n;
            if (tap_policy.defer_append) {
                if (tap_policy.tap_row_offset == 0) {
                    if (kv0 == 0 and ds.ctx_len > 0) ds.reset();
                    ds.pending_append_rows = cap_n;
                    ds.pending_append_first_pos = rope_first_pos;
                } else {
                    ds.pending_append_rows += cap_n;
                }
                return rcpt;
            }
            if (kv0 == 0 and ds.ctx_len > 0) ds.reset();
            if (ds.ctx_len == 0) ds.base_pos = kv0;
            try self.scratch_arena.reset();
            const pos_arr = try self.scratch_arena.allocTensor(&.{2}, .int32);
            const ps = pos_arr.hostSlice(i32).?;
            ps[0] = @intCast(rope_first_pos);
            ps[1] = @intCast(cap_n);

            var sc_cur = drafter_dflash2.ScratchCursor.fromArena(&self.scratch_arena);
            var cb = try self.ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            errdefer enc.end();
            var plan = try drafter_dflash2.encodeAppendContext(
                self.ctx.dev,
                &self.ctx.pipelines,
                &enc,
                &sc_cur,
                pos_arr,
                dw,
                ds,
                ds.prefill_taps,
                cap_n,
            );
            enc.end();
            _ = try cb.commitAndWait();
            // Account for any leading prompt tokens trimmed beyond `sliding_window` during capture.
            plan.next_base_pos += drop_n;
            ds.commitAppendPlan(plan);
        }
        return rcpt;
    }

    /// Executes a single-CommandBuffer (`cmd_bufs == 1`, `drains == 0`) real mathematical
    /// forward pass for `tokens` on `slot`, updating persistent GDN/conv/KV/QSA state,
    /// recording `telemetry`, verifying fail-closed hot-path call floors, and populating
    /// `slot_states[slot].logits_f32`.
    pub fn runForwardStep(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        regime: forward_plan.ExecRegime,
        emit_logits: bool,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        if (tokens.len == 0) return error.InvalidTokenSpan;
        if (regime != .prefill and tokens.len > MAX_STEP_TOKENS) return error.BatchTooLarge;
        if (@as(u64, self.slot_states[slot].kv_pos) + @as(u64, tokens.len) > @as(u64, self.context_window)) {
            return error.ContextOverflow;
        }
        if (regime == .tree_verify and !self.oq4eCanVerifyAt(self.slot_states[slot].kv_pos, @intCast(tokens.len))) {
            return error.VerifyUnsupported;
        }
        self.slot_states[slot].dirty = true;

        const df2_win = self.dflash2SlidingWindow();
        const split = planPrefillSplit(regime, emit_logits, tokens.len);
        if (split.tail_decode_one) {
            // Phase 1A: prefill prefix tokens[0 .. tokens.len - 1] in chunks of self.prefill_chunk.
            // Defer DFlash2 context KV projection off the TTFT critical path: capture trailing
            // `min(sliding_window - 1, prefix_len)` rows into `ds.prefill_taps[0..cap_a]`, then
            // capture Phase 1B's final token into `ds.prefill_taps[cap_a]` so token 0 emits with
            // ZERO DFlash2 append CBs and Round 0 flushes all `cap_a + 1` rows in ONE fused CB!
            const prefix = tokens[0..split.prefix_len];
            var pos: usize = 0;
            while (pos < prefix.len) {
                const end = @min(pos + self.prefill_chunk, prefix.len);
                const rem_after_chunk: usize = (prefix.len - end) + 1;
                const is_last_prefix_chunk = (end == prefix.len);
                const tap_policy: DFlash2TapPolicy = if (df2_win > 0 and rem_after_chunk >= df2_win)
                    .{ .allow_tap = false }
                else if (is_last_prefix_chunk and df2_win > 1)
                    .{
                        .allow_tap = true,
                        .defer_append = true,
                        .max_rows_override = df2_win - 1,
                        .tap_row_offset = 0,
                    }
                else
                    .{};
                const kv0 = self.slot_states[slot].kv_pos;
                const rt0 = self.last_runtime_compile_count;
                const chunk_rcpt = try self.executeForwardAndUpdateDFlash2(
                    slot,
                    prefix[pos..end],
                    .prefill,
                    false,
                    ple_ngram,
                    telemetry,
                    tap_policy,
                );
                self.logStepTiming("prefill_1a", end - pos, kv0, false, chunk_rcpt, rt0);
                pos = end;
            }
            // Phase 1B: forward final prompt token alone (`m = 1`, `.decode_batch`, `emit_logits = true`).
            const ds_pending: u32 = if (slot < self.dflash2_slots.len) self.dflash2_slots[slot].pending_append_rows else 0;
            const tail_policy: DFlash2TapPolicy = if (df2_win > 0 and ds_pending < df2_win)
                .{
                    .allow_tap = true,
                    .defer_append = true,
                    .max_rows_override = 1,
                    .tap_row_offset = ds_pending,
                }
            else
                .{};
            const kv1 = self.slot_states[slot].kv_pos;
            const rt1 = self.last_runtime_compile_count;
            const rcpt = try self.executeForwardAndUpdateDFlash2(
                slot,
                tokens[tokens.len - 1 .. tokens.len],
                .decode_batch,
                true,
                ple_ngram,
                telemetry,
                tail_policy,
            );
            self.last_receipt = rcpt;
            self.logStepTiming("prefill_1b", 1, kv1, true, rcpt, rt1);
            return rcpt;
        }

        if (regime == .prefill and tokens.len > self.prefill_chunk) {
            var pos: usize = 0;
            var last_rcpt: gpu_step.StepReceipt = undefined;
            while (pos < tokens.len) {
                const end = @min(pos + self.prefill_chunk, tokens.len);
                const chunk_emit = emit_logits and (end == tokens.len);
                const rem_after_chunk: usize = tokens.len - end;
                const tap_policy: DFlash2TapPolicy = if (df2_win > 0 and rem_after_chunk >= df2_win)
                    .{ .allow_tap = false }
                else
                    .{};
                const kv0 = self.slot_states[slot].kv_pos;
                const rt0 = self.last_runtime_compile_count;
                last_rcpt = try self.executeForwardAndUpdateDFlash2(
                    slot,
                    tokens[pos..end],
                    .prefill,
                    chunk_emit,
                    ple_ngram,
                    telemetry,
                    tap_policy,
                );
                self.logStepTiming("prefill", end - pos, kv0, chunk_emit, last_rcpt, rt0);
                pos = end;
            }
            self.last_receipt = last_rcpt;
            return last_rcpt;
        }

        const kv0 = self.slot_states[slot].kv_pos;
        const rt0 = self.last_runtime_compile_count;
        const rcpt = try self.executeForwardAndUpdateDFlash2(
            slot,
            tokens,
            regime,
            emit_logits,
            ple_ngram,
            telemetry,
            .{},
        );
        self.last_receipt = rcpt;
        self.logStepTiming(@tagName(regime), tokens.len, kv0, emit_logits, rcpt, rt0);
        return rcpt;
    }

    /// Diagnostic all-rows prefill step for KLD prompt-logits dumping: runs one prefill chunk
    /// (`tokens.len <= self.prefill_chunk`) through the exact serving trunk and streams every
    /// token row's F32 logits (`[n_rows, vocab_size]`) to `row_sink` without extra GPU arena bytes.
    pub fn runPrefillAllLogits(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
        row_sink: forward_dataflow.PromptLogitsSink,
    ) ExecutorError!gpu_step.StepReceipt {
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        if (tokens.len == 0) return error.InvalidTokenSpan;
        if (tokens.len > self.prefill_chunk) return error.BatchTooLarge;
        if (@as(u64, self.slot_states[slot].kv_pos) + @as(u64, tokens.len) > @as(u64, self.context_window)) {
            return error.ContextOverflow;
        }
        self.slot_states[slot].dirty = true;
        const sl = &self.slot_states[slot];
        const kv0 = sl.kv_pos;
        const rt0 = self.last_runtime_compile_count;
        const rcpt = try forward_dataflow.executePrefillAllLogits(
            &self.ctx,
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            tokens,
            sl,
            null,
            ple_ngram,
            telemetry,
            row_sink,
        );
        self.last_receipt = rcpt;
        self.logStepTiming("prefill_all_logits", tokens.len, kv0, true, rcpt, rt0);
        return rcpt;
    }

    /// Runs a 1-token `.decode_batch` step with fused in-CB GPU Top-K (`k_req in 1..64`) +
    /// non-finite check, eliminating the full-vocab CPU scan on plain sampled decode.
    pub fn runDecodeStepTopK(
        self: *MetalExecutor,
        slot: u32,
        token: u32,
        k_req: u32,
        out_vals: []f32,
        out_ids: []i32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        if (k_req == 0 or k_req > qwen4_model.dispatch.MAX_GPU_TOPK) return error.InvalidShape;
        if (out_vals.len < k_req or out_ids.len < k_req) return error.InvalidShape;
        if (@as(u64, self.slot_states[slot].kv_pos) + 1 > @as(u64, self.context_window)) {
            return error.ContextOverflow;
        }
        self.slot_states[slot].dirty = true;
        const one = [_]u32{token};
        const kv0 = self.slot_states[slot].kv_pos;
        const rt0 = self.last_runtime_compile_count;
        const rcpt = try self.executeForwardAndUpdateDFlash2WithTopK(
            slot,
            &one,
            .decode_batch,
            true,
            .{ .k_req = k_req, .out_vals = out_vals, .out_ids = out_ids },
            ple_ngram,
            telemetry,
            .{},
        );
        self.last_receipt = rcpt;
        self.logStepTiming("decode_topk", 1, kv0, true, rcpt, rt0);
        return rcpt;
    }

    pub fn logitsRowPtr(self: *const MetalExecutor, slot: u32, row: usize) ?*const anyopaque {
        if (slot >= self.slot_states.len) return null;
        const sl = sliceRowF32(self.slot_states[slot].logits_f32, row, self.cfg.vocab_size) orelse return null;
        return @ptrCast(sl.ptr);
    }

    /// Runs a single-CB READ-ONLY speculative verification pass over `SpecTree.fromLinearChain(root_token, draft_tokens)`
    /// (`2..MAX_VERIFY_TOKENS` rows, drafter-agnostic). Live slot state is NOT mutated.
    pub fn verifyLinearChain(
        self: *MetalExecutor,
        slot: u32,
        root_token: u32,
        draft_tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        if (!self.verify_ready) return error.VerifyUnsupported;
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        if (draft_tokens.len == 0 or draft_tokens.len > spec_decode.MAX_DRAFT_TOKENS) return error.VerifyUnsupported;
        if (!self.oq4eCanVerifyAt(self.slot_states[slot].kv_pos, @intCast(1 + draft_tokens.len))) return error.VerifyUnsupported;
        const tree = spec_tree.SpecTree.fromLinearChain(root_token, draft_tokens) catch return error.BatchTooLarge;
        return self.runForwardStep(slot, tree.tokens[0..tree.len], .tree_verify, true, ple_ngram, telemetry);
    }

    /// Reads `MLX_SERVE_QWEN4_MTP_DEPTH` (`0` = OFF; `1..7` = max MTP draft depth).
    /// When unset, defaults to `4` on `routes/oq4e` (dynamically chosen by `quickdraft.RoundSession`
    /// on measured round times) and `0` on `routes/hint8`.
    pub fn configuredMtpDepth() u32 {
        return configuredMtpDepthForRoute(.hint8);
    }

    pub fn configuredMtpDepthForRoute(active_route: route.ActiveRoute) u32 {
        if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEPTH")) |raw| {
            const s = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
            if (std.fmt.parseInt(u32, s, 10)) |d| {
                return @min(d, spec_decode.MAX_DRAFT_TOKENS);
            } else |_| {}
        }
        return if (active_route == .oq4e) 4 else 0;
    }

    /// Configured speculative draft depth (`0` = OFF by default on non-oQ4e routes; opt-in via
    /// `serve.engine_options.draft_model` or `MLX_SERVE_QWEN4_MTP_DEPTH`; on `routes/oq4e` with
    /// MTP weights loaded, defaults to `4` unless overridden by `MLX_SERVE_QWEN4_MTP_DEPTH`).
    pub fn maxDraftTokens(self: *const MetalExecutor) u32 {
        if (!self.verify_ready) return 0;
        if (self.dflash2) |dw| return drafter_dflash2.configuredMaxDraft(dw.config.draftCount());
        if (self.weights.mtp == null) return 0;
        return configuredMtpDepthForRoute(self.active_route);
    }

    /// Single-owner verify range predicate for oQ4e: `false` when `kv_pos + m_verify` exceeds
    /// `PROVED_OQ4E_VERIFY_MAX_KEYS` (enforced fail-closed in verify owners AND called by drafters).
    pub fn oq4eCanVerifyAt(self: *const MetalExecutor, kv_pos: u32, m_verify: u32) bool {
        if (self.active_route != .oq4e) return true;
        return (@as(u64, kv_pos) + @as(u64, m_verify)) <= @as(u64, PROVED_OQ4E_VERIFY_MAX_KEYS);
    }

    /// Returns `false` when an oQ4e prompt is already past the proved verify cap (`prompt_len + 2 > cap`),
    /// meaning no verify step (`m >= 2`) can ever execute for this request so observe/drafting can be skipped.
    pub fn oq4eCanDraftPrompt(self: *const MetalExecutor, prompt_len: u32) bool {
        return self.oq4eCanVerifyAt(prompt_len, 2);
    }

    /// Returns `false` when `slot` has crossed the proved oQ4e verify cap (`kv_pos + 2 > cap`) so the
    /// caller can permanently disable MTP observe/drafting for the remainder of the request.
    pub fn oq4eCanVerifySlot(self: *const MetalExecutor, slot: u32) bool {
        if (slot >= self.slot_states.len) return false;
        return self.oq4eCanVerifyAt(self.slot_states[slot].kv_pos, 2);
    }

    /// Returns the cached `quickdraft.RoundLadder` measured at engine open (never calibrates on request path).
    pub fn getMtpRoundLadder(self: *const MetalExecutor) ?spec_decode.quickdraft.RoundLadder {
        return self.round_ladder;
    }

    /// Fail-closed check: returns `false` (and logs once) when an oQ4e step would verify beyond
    /// `PROVED_OQ4E_VERIFY_MAX_KEYS`, so the server decodes plain there instead of drafting unproved.
    pub fn oq4eCanDraftAt(self: *MetalExecutor, kv_pos: u32, m_verify: u32) bool {
        if (self.oq4eCanVerifyAt(kv_pos, m_verify)) return true;
        if (!self.oq4e_unproved_range_logged) {
            self.oq4e_unproved_range_logged = true;
            std.log.warn(
                "qwen4[oq4e]: context {d} exceeds proved MTP verify range ({d}); decoding without drafting",
                .{ kv_pos + m_verify, PROVED_OQ4E_VERIFY_MAX_KEYS },
            );
        }
        return false;
    }

    /// Returns the measured (or env-pinned) `quickdraft.RoundLadder` for MTP, calibrating once
    /// on slot 0 before real traffic if not yet calibrated. Slot 0 is reset cleanly afterward.
    pub fn ensureMtpRoundLadder(self: *MetalExecutor, slot: u32, ple_ngram: ?*const ple_hash.NgramHash) ?spec_decode.quickdraft.RoundLadder {
        if (self.round_ladder) |lad| return lad;
        if (!self.verify_ready or self.activeDrafterKind() != .mtp) return null;
        if (std.c.getenv("MLX_SERVE_QWEN4_ROUND_LADDER")) |raw| {
            const s = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
            if (s.len > 0) {
                if (spec_decode.quickdraft.RoundLadder.parseFixed(s)) |parsed| {
                    self.round_ladder = parsed;
                    return parsed;
                } else |_| {}
            }
        }
        const max_d = @min(self.maxDraftTokens(), spec_decode.MAX_DRAFT_TOKENS);
        if (max_d == 0 or slot >= self.slot_states.len) return null;

        // Calibrate on a clean temporary reset of `slot` only when slot is idle (`kv_pos == 0`).
        // Caller invokes this BEFORE prefill on the first speculative request so slot state is untouched.
        if (self.slot_states[slot].kv_pos != 0) return null;
        var tel: telemetry_mod.CallTelemetry = .{};
        const seed_toks = [_]u32{ 1, 2, 3, 4 };

        // 1) Measure plain M=1 decode latency (1 warmup + 4 timed reps).
        var plain_ms_sum: f32 = 0;
        var plain_ok: u32 = 0;
        self.resetSlotState(slot);
        _ = self.runForwardStep(slot, &seed_toks, .prefill, true, ple_ngram, &tel) catch {
            self.resetSlotState(slot);
            return null;
        };
        for (0..5) |rep| {
            const one = [_]u32{@intCast(5 + rep)};
            const t0 = gpu_step.monotonicNowNs();
            _ = self.runForwardStep(slot, &one, .decode_batch, true, ple_ngram, &tel) catch {
                self.resetSlotState(slot);
                return null;
            };
            const ms: f32 = @floatCast(gpu_step.elapsedMs(t0, gpu_step.monotonicNowNs()));
            if (rep > 0 and std.math.isFinite(ms) and ms > 0) {
                plain_ms_sum += ms;
                plain_ok += 1;
            }
        }
        if (plain_ok == 0) {
            self.resetSlotState(slot);
            return null;
        }
        const plain_ms = plain_ms_sum / @as(f32, @floatFromInt(plain_ok));

        // 2) Measure full MTP round latency (chained draft+verify + atomic commit) for k = 1..max_d.
        var drafts_ms: [spec_decode.quickdraft.rounds.MAX_ROWS]f32 = @splat(std.math.inf(f32));
        var copies_ms: [spec_decode.quickdraft.rounds.MAX_ROWS]f32 = @splat(std.math.inf(f32));
        copies_ms[0] = plain_ms;
        var d_buf: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0);
        var a_buf: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
        for (1..max_d + 1) |k| {
            self.resetSlotState(slot);
            _ = self.runForwardStep(slot, &seed_toks, .prefill, true, ple_ngram, &tel) catch {
                self.resetSlotState(slot);
                return null;
            };
            var ms_sum: f32 = 0;
            var ms_ok: u32 = 0;
            var cur_tok: u32 = 10;
            for (0..4) |rep| {
                const t0 = gpu_step.monotonicNowNs();
                const rr = self.runGreedySpeculativeRound(slot, cur_tok, @intCast(k), d_buf[0..k], a_buf[0 .. k + 1], ple_ngram, &tel) catch {
                    self.resetSlotState(slot);
                    return null;
                };
                if (rr.n_draft == 0) {
                    self.resetSlotState(slot);
                    return null;
                }
                const ctoks = [_]u32{cur_tok};
                self.commitSpeculativeRound(slot, 0, &ctoks, ple_ngram, &tel) catch {
                    self.resetSlotState(slot);
                    return null;
                };
                const ms: f32 = @floatCast(gpu_step.elapsedMs(t0, gpu_step.monotonicNowNs()));
                if (rep > 0 and std.math.isFinite(ms) and ms > 0) {
                    ms_sum += ms;
                    ms_ok += 1;
                }
                cur_tok = a_buf[0];
            }
            if (ms_ok == 0) {
                self.resetSlotState(slot);
                return null;
            }
            drafts_ms[k] = ms_sum / @as(f32, @floatFromInt(ms_ok));
        }
        drafts_ms[0] = drafts_ms[1];
        self.resetSlotState(slot);

        const lad: spec_decode.quickdraft.RoundLadder = .{
            .plain = plain_ms,
            .copies = copies_ms,
            .drafts = drafts_ms,
            .block = max_d,
        };
        self.round_ladder = lad;
        std.debug.print(
            "qwen4[round_ladder]: route={s} plain_ms={d:.2} draft_ms=[{d:.2},{d:.2},{d:.2},{d:.2}] block={d}\n",
            .{
                @tagName(self.active_route),
                lad.plain,
                lad.drafts[1],
                if (max_d >= 2) lad.drafts[2] else 0.0,
                if (max_d >= 3) lad.drafts[3] else 0.0,
                if (max_d >= 4) lad.drafts[4] else 0.0,
                lad.block,
            },
        );
        return lad;
    }

    pub fn activeDrafterKind(self: *const MetalExecutor) ?spec_decode.DrafterKind {
        if (!self.verify_ready) return null;
        if (self.dflash2 != null and self.maxDraftTokens() > 0) return .dflash2;
        if (self.weights.mtp != null and self.maxDraftTokens() > 0) return .mtp;
        return null;
    }

    pub fn dflash2QuickDraftConfig(self: *const MetalExecutor) ?spec_decode.quickdraft.DFlash2Config {
        if (!self.verify_ready) return null;
        const dw = self.dflash2 orelse return null;
        const max_nodes: u16 = @intCast(@min(self.maxDraftTokens() + 1, spec_decode.MAX_VERIFY_TOKENS));
        return dw.config.toQuickDraftConfig(max_nodes);
    }

    pub fn usesDFlash2SelectorTree(self: *const MetalExecutor) bool {
        return self.verify_ready and
            self.activeDrafterKind() == .dflash2 and
            self.dflash2 != null and
            drafter_dflash2.useSelectorTree(&self.dflash2.?) and
            self.weights.lm_head == .hint8 and
            self.weights.lm_head_q2 != null;
    }

    /// Drafts up to `max_draft` (`1..MAX_DRAFT_TOKENS`) candidate tokens greedily behind the
    /// active drafter interface (MTP first, DFlash2 next); target trunk KV/GDN/QSA/PLE state stays
    /// read-only (Round-0 DFlash2 flushes any deferred prefill append into its own context ring first).
    pub fn draftStep(
        self: *MetalExecutor,
        slot: u32,
        last_token: u32,
        max_draft: u32,
        out_draft_tokens: []u32,
    ) ExecutorError!u32 {
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        const sl = &self.slot_states[slot];
        if (self.weights.mtp == null or sl.mtp == null) return 0;
        const cap = @min(max_draft, spec_decode.MAX_DRAFT_TOKENS);
        if (cap == 0 or out_draft_tokens.len == 0) return 0;
        if (!self.oq4eCanDraftAt(sl.kv_pos, 1 + cap)) return 0;
        if (@as(u64, sl.kv_pos) + 1 + @as(u64, cap) > @as(u64, self.context_window)) {
            const avail = self.context_window -| (sl.kv_pos + 1);
            if (avail == 0) return 0;
            return drafter_mtp.runMtpDraftStep(
                &self.ctx,
                &self.scratch_arena,
                &self.weights,
                &self.weights.mtp.?,
                self.cfg,
                self.active_route,
                &sl.mtp.?,
                sl.logits_f32,
                last_token,
                @min(cap, avail),
                out_draft_tokens,
            );
        }
        return drafter_mtp.runMtpDraftStep(
            &self.ctx,
            &self.scratch_arena,
            &self.weights,
            &self.weights.mtp.?,
            self.cfg,
            self.active_route,
            &sl.mtp.?,
            sl.logits_f32,
            last_token,
            cap,
            out_draft_tokens,
        );
    }

    /// Runs ONE 1-CommandBuffer chained speculative round (`draft_chain -> tree_verify -> GPU argmax+finite`)
    /// with ZERO host readbacks between draft steps or between draft and verify, and ZERO CPU 248K-float scans.
    /// Drafter-agnostic (dispatches via `activeDrafterKind()` so MTP and DFlash2 share the exact same
    /// `draft_ids_gpu -> encodeForwardStepIntoEncoder(DeviceVerifyInput) -> encodeArgmaxFiniteF32` chain).
    /// Strictly READ-ONLY on live slot state; caller commits via `commitSpeculativeRound`.
    pub fn runGreedySpeculativeRound(
        self: *MetalExecutor,
        slot: u32,
        root_token: u32,
        max_draft: u32,
        out_draft_tokens: []u32,
        out_verify_argmax: []u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!GreedySpecRoundResult {
        if (!self.verify_ready) return error.VerifyUnsupported;
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        const sl = &self.slot_states[slot];
        const drafter_kind: spec_decode.DrafterKind = self.activeDrafterKind() orelse blk_dk: {
            if (self.dflash2 != null and slot < self.dflash2_slots.len) break :blk_dk .dflash2;
            if (self.weights.mtp != null and sl.mtp != null) break :blk_dk .mtp;
            return .{ .n_draft = 0, .receipt = null };
        };
        if (sl.verify_capture == null) return error.NoActiveVerifyCapture;
        if (drafter_kind == .mtp and (self.weights.mtp == null or sl.mtp == null or !sl.mtp.?.has_last_stream)) {
            return .{ .n_draft = 0, .receipt = null };
        }
        if (drafter_kind == .dflash2 and (self.dflash2 == null or slot >= self.dflash2_slots.len)) {
            return .{ .n_draft = 0, .receipt = null };
        }
        const avail_draft: u32 = self.context_window -| (sl.kv_pos + 1);
        const cap: u32 = @min(
            max_draft,
            @min(spec_decode.MAX_DRAFT_TOKENS, @min(@as(u32, @intCast(out_draft_tokens.len)), avail_draft)),
        );
        if (cap == 0) return .{ .n_draft = 0, .receipt = null };
        const m_verify: u32 = 1 + cap;
        if (!self.oq4eCanDraftAt(sl.kv_pos, m_verify)) return .{ .n_draft = 0, .receipt = null };
        if (out_verify_argmax.len < m_verify) return error.BatchTooLarge;

        sl.dirty = true;
        const t_start_ns = gpu_step.monotonicNowNs();
        const kv0 = sl.kv_pos;
        const rt0 = self.last_runtime_compile_count;

        try self.scratch_arena.reset();

        // 1. Stage tiny non-overlaid host buffers at offset 0 of `scratch_arena` BEFORE `beginCommandBuffer`.
        var mtp_host_opt: ?drafter_mtp.MtpDraftChainHost = null;
        var df2_pending_opt: ?PreparedPendingDFlash2Append = null;
        var df2_eff_slot: drafter_dflash2.DFlash2SlotState = undefined;
        var df2_q_pos_opt: ?qs.Tensor = null;
        var df2_attn_meta_opt: ?qs.Tensor = null;
        var df2_attn_plan: drafter_dflash2.DraftAttnPlan = undefined;
        var draft_ids_gpu: qs.Tensor = undefined;
        var nonfinite_flag: qs.Tensor = undefined;
        var part_val: qs.Tensor = undefined;
        var part_idx: qs.Tensor = undefined;

        switch (drafter_kind) {
            .mtp => {
                const dh = try drafter_mtp.stageMtpDraftChainHost(
                    &self.scratch_arena,
                    self.cfg,
                    &sl.mtp.?,
                    root_token,
                    cap,
                    m_verify,
                );
                mtp_host_opt = dh;
                draft_ids_gpu = dh.draft_ids_gpu;
                nonfinite_flag = dh.nonfinite_flag;
                part_val = dh.part_val;
                part_idx = dh.part_idx;
            },
            .dflash2 => {
                const dw = &self.dflash2.?;
                const ds = &self.dflash2_slots[slot];
                df2_pending_opt = try self.preparePendingDFlash2Append(slot);
                df2_eff_slot = if (df2_pending_opt) |pp| pp.ds_after else ds.*;

                draft_ids_gpu = try self.scratch_arena.allocTensor(&.{@intCast(m_verify)}, .int32);
                const dids_init = draft_ids_gpu.hostSlice(i32).?;
                dids_init[0] = @intCast(root_token);
                for (1..m_verify) |di| dids_init[di] = @intCast(dw.config.mask_token_id);

                const q_pos = try self.scratch_arena.allocTensor(&.{1}, .int32);
                q_pos.hostSlice(i32).?[0] = @intCast(sl.kv_pos);
                df2_q_pos_opt = q_pos;

                df2_attn_plan = try drafter_dflash2.planDraftAttn(&df2_eff_slot, sl.kv_pos, m_verify, dw.config.sliding_window);
                const meta_t = try self.scratch_arena.allocTensor(&.{5}, .int32);
                const ms = meta_t.hostSlice(i32).?;
                for (0..5) |mi| ms[mi] = df2_attn_plan.meta[mi];
                df2_attn_meta_opt = meta_t;

                nonfinite_flag = try self.scratch_arena.allocTensor(&.{1}, .uint32);
                nonfinite_flag.hostSlice(u32).?[0] = 0;
                part_val = try self.scratch_arena.allocTensor(&.{ @intCast(m_verify), 64 }, .float32);
                part_idx = try self.scratch_arena.allocTensor(&.{ @intCast(m_verify), 64 }, .int32);
            },
            else => return error.InvalidDraftDepth,
        }

        const verify_argmax_gpu = try self.scratch_arena.allocTensor(&.{@intCast(m_verify)}, .int32);
        var ple_prev_hist_opt: ?qs.Tensor = null;
        if (self.cfg.has_ple and self.weights.ple_table != null) {
            if (ple_ngram) |nh| {
                if (nh.n_heads > 0 and nh.ngram_size >= 2 and nh.ngram_size <= ple_hash.MAX_NGRAM_SIZE) {
                    const ctx_len: usize = @intCast(nh.ngram_size - 1);
                    const ph = try self.scratch_arena.allocTensor(&.{ 1, @intCast(ctx_len) }, .uint32);
                    const ph_s = ph.hostSlice(u32).?;
                    if (sl.ple_prev_valid) {
                        for (0..ctx_len) |k| ph_s[k] = sl.ple_prev_toks[k];
                    } else {
                        @memset(ph_s, nh.eos);
                    }
                    ple_prev_hist_opt = ph;
                }
            }
        }

        // Enable read-only target-layer DFlash2 tap capture into `vc.dflash2_taps` during verify.
        if (drafter_kind == .dflash2) {
            const dw = &self.dflash2.?;
            const vc_ptr = &sl.verify_capture.?;
            sl.dflash2_tap = dw.config.toTapSpec(
                self.dflash2_tap_mode,
                self.dflash2_layer_shift,
                spec_decode.MAX_VERIFY_TOKENS,
                vc_ptr.dflash2_taps[0..dw.config.num_target_layers],
            );
            sl.dflash2_tap_captured_rows = 0;
        }
        defer if (drafter_kind == .dflash2) {
            sl.dflash2_tap = null;
        };

        // 2. Prepare verify `StepScratchPlan` at `post_stage_off` (all verify `PHASE_PERSISTENT`
        //    buffers allocated & host-staged BEFORE `beginCommandBuffer` -> 0 `Error.Busy`, 0 CPU races!).
        const use_q2_verify = self.weights.lm_head == .hint8 and
            self.weights.lm_head_q2 != null and
            m_verify >= 1 and m_verify <= 16;
        const dev_in: forward_dataflow.DeviceVerifyInput = .{
            .ids_i32 = draft_ids_gpu, // exact [1 + cap] i32
            .ple_prev_hist = ple_prev_hist_opt,
            .q2_greedy_ids_out = if (use_q2_verify) verify_argmax_gpu else null,
            .q2_nonfinite_flag = if (use_q2_verify) nonfinite_flag else null,
        };
        const prep = try forward_dataflow.prepareForwardStep(
            self.ctx.dev,
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            .tree_verify,
            null,
            dev_in,
            sl,
            true,
            null,
            ple_ngram,
        );

        // 3. Encode ENTIRE draft -> verify -> GPU argmax+finite chain into ONE CommandBuffer!
        var step = try gpu_step.StepScope.begin(&self.ctx, &self.scratch_arena);
        errdefer step.abort();
        const enc = &step.enc;
        const vocab: i32 = @intCast(self.cfg.vocab_size);

        var logits_row0 = try qs.Tensor.initContiguous(
            sl.logits_f32.mtlBuf(),
            sl.logits_f32.byteOffset(),
            sl.logits_f32.hostPtr(),
            &.{ 1, vocab },
            .float32,
        );
        logits_row0.owner = sl.logits_f32.owner;

        // 3a. Active drafter chain (`draft_ids_gpu[1..1+cap]`) in transient `[prep.sc.persistent_end ..)`
        switch (drafter_kind) {
            .mtp => {
                var draft_sc = drafter_mtp.ScratchCursor.fromArenaAt(&self.scratch_arena, prep.sc.persistent_end);
                try drafter_mtp.encodeMtpDraftChain(
                    self.ctx.dev,
                    &self.ctx.pipelines,
                    enc,
                    &draft_sc,
                    mtp_host_opt.?,
                    &self.weights,
                    &self.weights.mtp.?,
                    self.cfg,
                    self.active_route,
                    &sl.mtp.?,
                    logits_row0,
                    cap,
                );
                if (draft_sc.high_water > self.scratch_arena.offset) {
                    self.scratch_arena.offset = draft_sc.high_water;
                    if (self.scratch_arena.offset > self.scratch_arena.high_water) {
                        self.scratch_arena.high_water = self.scratch_arena.offset;
                    }
                }
            },
            .dflash2 => {
                var draft_sc = drafter_dflash2.ScratchCursor.fromArenaAt(&self.scratch_arena, prep.sc.persistent_end);
                if (df2_pending_opt) |pp| {
                    _ = try drafter_dflash2.encodeAppendContext(
                        self.ctx.dev,
                        &self.ctx.pipelines,
                        enc,
                        &draft_sc,
                        pp.pos_arr,
                        &self.dflash2.?,
                        &pp.ds_before,
                        self.dflash2_slots[slot].prefill_taps,
                        pp.n_rows,
                    );
                    enc.memoryBarrierBuffers();
                }
                try drafter_dflash2.encodeDraftBlock(
                    self.ctx.dev,
                    &self.ctx.pipelines,
                    enc,
                    &draft_sc,
                    df2_q_pos_opt.?,
                    df2_attn_meta_opt.?,
                    df2_attn_plan,
                    &self.weights,
                    &self.dflash2.?,
                    self.cfg,
                    &df2_eff_slot,
                    draft_ids_gpu,
                    m_verify,
                    nonfinite_flag,
                );
                if (draft_sc.high_water > self.scratch_arena.offset) {
                    self.scratch_arena.offset = draft_sc.high_water;
                    if (self.scratch_arena.offset > self.scratch_arena.high_water) {
                        self.scratch_arena.high_water = self.scratch_arena.offset;
                    }
                }
            },
            else => return error.InvalidDraftDepth,
        }
        enc.memoryBarrierBuffers();

        // 3b. Read-only target verify (`[1 + cap]` rows) directly consuming `draft_ids_gpu` on GPU!
        // Passes `&self.ctx, &step` (with `prof_lm_split = false`) so `shouldFlushLayerAsync`
        // kicks the GPU asynchronously after L0 and every 3 layers instead of stalling behind
        // 40-layer CPU command encoding (0 drains, 0-ULP bit-exact).
        const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
            self.ctx.dev,
            &self.ctx.pipelines,
            enc,
            &self.ctx,
            &step,
            false,
            &self.scratch_arena,
            &prep,
            &self.weights,
            self.cfg,
            self.active_route,
            .tree_verify,
            null,
            sl,
            true,
            telemetry,
        );
        // 3c. GPU Argmax + NaN/Inf check across all `1 + cap` verify logit rows
        //     (skipped when V1 Q2-G64 + Top-32 HINT8 rerank already wrote `verify_argmax_gpu`
        //      and checked `nonfinite_flag` inside `encodeForwardStepIntoEncoder`!)
        if (!meta.used_q2_greedy_lm_head) {
            enc.memoryBarrierBuffers();
            var logits_m = try qs.Tensor.initContiguous(
                sl.logits_f32.mtlBuf(),
                sl.logits_f32.byteOffset(),
                sl.logits_f32.hostPtr(),
                &.{ @intCast(m_verify), vocab },
                .float32,
            );
            logits_m.owner = sl.logits_f32.owner;
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(self.ctx.dev, &self.ctx.pipelines, enc, .{
                .logits = logits_m,
                .part_val = part_val,
                .part_idx = part_idx,
                .out_ids = verify_argmax_gpu,
                .nonfinite_flag = nonfinite_flag,
                .dst_offset = 0,
                .suppress_mask = self.weights.suppressMaskGpuOpt(),
            });
        }

        // 4. ONE `commitAndWait()` for the entire draft + verify + argmax chain!
        const t_before_commit_ns = gpu_step.monotonicNowNs();
        const tm = try step.commitAndWait();
        const t_after_commit_ns = gpu_step.monotonicNowNs();

        // 5. GPU finite check (zero 248K-float CPU scans!)
        if (nonfinite_flag.hostSlice(u32).?[0] != 0) return error.NonFiniteLogits;

        if (df2_pending_opt) |pp| {
            const ds = &self.dflash2_slots[slot];
            ds.* = pp.ds_after;
            ds.pending_append_rows = 0;
            ds.pending_append_first_pos = 0;
        }

        // 6. Read ONLY tiny token ID arrays (`cap` draft tokens + `1 + cap` verify argmaxes)
        const dids_s = draft_ids_gpu.hostSlice(i32) orelse return error.InvalidShape;
        for (0..cap) |di| out_draft_tokens[di] = @intCast(dids_s[1 + di]);
        const vam_s = verify_argmax_gpu.hostSlice(i32) orelse return error.InvalidShape;
        for (0..m_verify) |vi| out_verify_argmax[vi] = @intCast(vam_s[vi]);

        if (drafter_kind == .mtp) {
            const ms = &sl.mtp.?;
            const pos_base: u32 = if (ms.head_pos_base >= 0) @intCast(ms.head_pos_base) else 1;
            ms.draft_pos0 = pos_base + ms.head_seq_offset;
            ms.draft_k0_valid = true;
        }

        const vc = &sl.verify_capture.?;
        vc.active_len = m_verify;
        vc.active_kv_pos = sl.kv_pos;
        vc.active_tokens[0] = root_token;
        @memcpy(vc.active_tokens[1 .. 1 + cap], out_draft_tokens[0..cap]);
        vc.gdn_full_accept_valid = meta.vc_gdn_full_accept;
        vc.gdn_replay_valid = meta.vc_gdn_replay_valid;

        try prep.plan.expected_calls.verify(telemetry);
        const rcpt: gpu_step.StepReceipt = .{
            .active_route = self.active_route,
            .command_buffers = step.total_cbs,
            .host_sync_drains = 0,
            .gpu_elapsed_ms = tm.elapsedMs(),
            .encode_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_before_commit_ns),
            .wall_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_after_commit_ns),
            .total_kernel_calls = telemetry.total(),
        };
        self.last_receipt = rcpt;
        self.logStepTiming("spec_chain", m_verify, kv0, true, rcpt, rt0);
        return .{ .n_draft = cap, .receipt = rcpt };
    }

    /// Runs ONE standalone Metal CommandBuffer for Round-0 DFlash2 `encodeDraftSelector`
    /// (`[root_token, mask x (q_len-1)]` -> top-K candidates + pairwise selector probabilities)
    /// and expands the best-first branching `SpecTree` on CPU in unified memory.
    /// Strictly READ-ONLY on live slot state.
    pub fn draftSpeculativeTree(
        self: *MetalExecutor,
        slot: u32,
        root_token: u32,
        max_draft: u32,
        stop_tokens: []const u32,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!spec_tree.SpecTree {
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        const sl = &self.slot_states[slot];
        if (!self.usesDFlash2SelectorTree() or self.dflash2 == null or slot >= self.dflash2_slots.len) {
            return error.UnsupportedDFlash2Geometry;
        }
        const dw = &self.dflash2.?;
        const ds = &self.dflash2_slots[slot];

        const avail_draft: u32 = self.context_window -| (sl.kv_pos + 1);
        const max_draft_clamped: u32 = @min(max_draft, @min(spec_decode.MAX_DRAFT_TOKENS, avail_draft));
        const draft_cap: u32 = @min(max_draft_clamped, dw.config.draftCount());
        if (draft_cap == 0) {
            return spec_tree.SpecTree.fromLinearChain(root_token, &.{}) catch unreachable;
        }

        const q_len: u32 = draft_cap + 1;
        const k_sel: u32 = @min(@max(dw.config.selector_top_k, 1), 16);

        sl.dirty = true;
        const t_start_ns = gpu_step.monotonicNowNs();
        const kv0 = sl.kv_pos;
        const rt0 = self.last_runtime_compile_count;

        try self.scratch_arena.reset();
        const pending_opt = try self.preparePendingDFlash2Append(slot);
        const ds_eff = if (pending_opt) |pp| pp.ds_after else ds.*;
        const anchor_pos: u32 = if (ds_eff.ctx_len > 0 or ds_eff.base_pos > 0) ds_eff.absLen() else sl.kv_pos;

        const draft_ids_gpu = try self.scratch_arena.allocTensor(&.{@intCast(q_len)}, .int32);
        const dids = draft_ids_gpu.hostSlice(i32).?;
        dids[0] = @intCast(root_token);
        for (1..q_len) |di| dids[di] = @intCast(dw.config.mask_token_id);

        const q_pos = try self.scratch_arena.allocTensor(&.{1}, .int32);
        q_pos.hostSlice(i32).?[0] = @intCast(anchor_pos);

        const attn_plan = try drafter_dflash2.planDraftAttn(&ds_eff, anchor_pos, q_len, dw.config.sliding_window);
        const attn_meta = try self.scratch_arena.allocTensor(&.{5}, .int32);
        const ms = attn_meta.hostSlice(i32).?;
        for (0..5) |mi| ms[mi] = attn_plan.meta[mi];

        const out_cands_i32 = try self.scratch_arena.allocTensor(&.{@intCast((q_len - 1) * k_sel)}, .int32);
        const out_probs_f32 = try self.scratch_arena.allocTensor(&.{@intCast((q_len - 1) * k_sel * k_sel)}, .float32);
        const nonfinite_flag = try self.scratch_arena.allocTensor(&.{1}, .uint32);
        nonfinite_flag.hostSlice(u32).?[0] = 0;

        var draft_sc = drafter_dflash2.ScratchCursor.fromArena(&self.scratch_arena);

        var step = try gpu_step.StepScope.begin(&self.ctx, &self.scratch_arena);
        errdefer step.abort();

        if (pending_opt) |pp| {
            _ = try drafter_dflash2.encodeAppendContext(
                self.ctx.dev,
                &self.ctx.pipelines,
                &step.enc,
                &draft_sc,
                pp.pos_arr,
                dw,
                &pp.ds_before,
                ds.prefill_taps,
                pp.n_rows,
            );
            step.enc.memoryBarrierBuffers();
        }

        try drafter_dflash2.encodeDraftSelector(
            self.ctx.dev,
            &self.ctx.pipelines,
            &step.enc,
            &draft_sc,
            q_pos,
            attn_meta,
            attn_plan,
            &self.weights,
            dw,
            self.cfg,
            &ds_eff,
            draft_ids_gpu,
            q_len,
            out_cands_i32,
            out_probs_f32,
            nonfinite_flag,
        );
        if (draft_sc.high_water > self.scratch_arena.offset) {
            self.scratch_arena.offset = draft_sc.high_water;
            if (self.scratch_arena.offset > self.scratch_arena.high_water) {
                self.scratch_arena.high_water = self.scratch_arena.offset;
            }
        }

        const t_before_commit_ns = gpu_step.monotonicNowNs();
        const tm = try step.commitAndWait();
        const t_after_commit_ns = gpu_step.monotonicNowNs();

        if (nonfinite_flag.hostSlice(u32).?[0] != 0) return error.NonFiniteLogits;

        if (pending_opt) |pp| {
            ds.* = pp.ds_after;
            ds.pending_append_rows = 0;
            ds.pending_append_first_pos = 0;
        }

        const sel_cfg = drafter_dflash2.configuredSelector();
        var eff_budget = sel_cfg.budget;
        eff_budget.max_nodes = @min(sel_cfg.budget.max_nodes, @as(u16, @intCast(max_draft_clamped + 1)));
        eff_budget.min_nodes = @min(sel_cfg.budget.min_nodes, eff_budget.max_nodes);
        const tree = spec_tree.expandBestFirstTree(
            root_token,
            out_cands_i32.hostSlice(i32).?,
            out_probs_f32.hostSlice(f32).?,
            @intCast(q_len - 1),
            @intCast(k_sel),
            eff_budget,
            sel_cfg.calib,
            stop_tokens,
        );

        const rcpt: gpu_step.StepReceipt = .{
            .active_route = self.active_route,
            .command_buffers = step.total_cbs,
            .host_sync_drains = 0,
            .gpu_elapsed_ms = tm.elapsedMs(),
            .encode_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_before_commit_ns),
            .wall_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_after_commit_ns),
            .total_kernel_calls = telemetry.total(),
        };
        self.last_receipt = rcpt;
        self.logStepTiming("draft_sel", q_len, kv0, false, rcpt, rt0);
        return tree;
    }

    /// Strictly READ-ONLY single-CB branching-tree target verify (`2..MAX_VERIFY_TOKENS` nodes)
    /// for ANY valid `SpecTree` (linear or branching), using Q2-G64 + Top-32 HINT8 rerank greedy
    /// argmax when available (else full LM-head + GPU argmax+finite). Caller follows with
    /// `commitSpeculativeTree` or `commitAndDraftNextTree`.
    pub fn verifySpeculativeTree(
        self: *MetalExecutor,
        slot: u32,
        tree: *const spec_tree.SpecTree,
        out_verify_argmax: []u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        return self.verifySpeculativeTreeImpl(slot, tree, out_verify_argmax, null, null, ple_ngram, telemetry);
    }

    /// Strictly READ-ONLY single-CB branching-tree target verify returning full F32 target logits
    /// (`[tree.len, vocab_size]`) via `lm_direct_f32` (skipping Q2 greedy argmax) for unbiased
    /// stochastic speculative verification (`temperature > 0`, `top_k == 0` / `> 64`).
    pub fn verifySpeculativeTreeLogits(
        self: *MetalExecutor,
        slot: u32,
        tree: *const spec_tree.SpecTree,
        out_verify_logits: []?[]const f32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        return self.verifySpeculativeTreeImpl(slot, tree, null, out_verify_logits, null, ple_ngram, telemetry);
    }

    /// Strictly READ-ONLY single-CB branching-tree target verify with fused in-CB GPU Top-K
    /// (`k_req in 1..64`) + non-finite check, returning exact sorted `(out_vals, out_ids)`.
    pub fn verifySpeculativeTreeTopK(
        self: *MetalExecutor,
        slot: u32,
        tree: *const spec_tree.SpecTree,
        k_req: u32,
        out_vals: []f32,
        out_ids: []i32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        return self.verifySpeculativeTreeImpl(
            slot,
            tree,
            null,
            null,
            .{ .k_req = k_req, .out_vals = out_vals, .out_ids = out_ids },
            ple_ngram,
            telemetry,
        );
    }

    fn verifySpeculativeTreeImpl(
        self: *MetalExecutor,
        slot: u32,
        tree: *const spec_tree.SpecTree,
        out_verify_argmax: ?[]u32,
        out_verify_logits: ?[]?[]const f32,
        out_verify_topk: ?forward_dataflow.TopKOutSpec,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        if (!self.verify_ready) return error.VerifyUnsupported;
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        const sl = &self.slot_states[slot];
        const m_verify = tree.len;
        if (m_verify < 2 or m_verify > spec_decode.MAX_VERIFY_TOKENS) return error.InvalidShape;
        if (!self.oq4eCanVerifyAt(sl.kv_pos, m_verify)) return error.VerifyUnsupported;
        if (out_verify_argmax) |oa| if (oa.len < m_verify) return error.InvalidShape;
        if (out_verify_logits) |ol| if (ol.len < m_verify) return error.InvalidShape;
        if (out_verify_topk) |tk| {
            if (tk.k_req == 0 or tk.k_req > qwen4_model.dispatch.MAX_GPU_TOPK) return error.InvalidShape;
            const need = @as(usize, m_verify) * @as(usize, tk.k_req);
            if (tk.out_vals.len < need or tk.out_ids.len < need) return error.InvalidShape;
        }
        if (sl.verify_capture == null) return error.NoActiveVerifyCapture;

        sl.dirty = true;
        const t_start_ns = gpu_step.monotonicNowNs();
        const kv0 = sl.kv_pos;
        const rt0 = self.last_runtime_compile_count;
        const vocab: i32 = @intCast(self.cfg.vocab_size);

        // Enable read-only target-layer DFlash2 tap capture into `vc.dflash2_taps` during verify.
        const do_df2_tap = self.dflash2 != null and slot < self.dflash2_slots.len;
        if (do_df2_tap) {
            const dw = &self.dflash2.?;
            const vc_ptr = &sl.verify_capture.?;
            sl.dflash2_tap = dw.config.toTapSpec(
                self.dflash2_tap_mode,
                self.dflash2_layer_shift,
                spec_decode.MAX_VERIFY_TOKENS,
                vc_ptr.dflash2_taps[0..dw.config.num_target_layers],
            );
            sl.dflash2_tap_captured_rows = 0;
        }
        defer if (do_df2_tap) {
            sl.dflash2_tap = null;
        };

        try self.scratch_arena.reset();
        const nonfinite_flag = try self.scratch_arena.allocTensor(&.{1}, .uint32);
        nonfinite_flag.hostSlice(u32).?[0] = 0;

        var verify_argmax_gpu: ?qs.Tensor = null;
        var part_val: ?qs.Tensor = null;
        var part_idx: ?qs.Tensor = null;
        var tk_out_val: ?qs.Tensor = null;
        var tk_out_idx: ?qs.Tensor = null;
        if (out_verify_topk) |tk| {
            const k_i: i32 = @intCast(tk.k_req);
            part_val = try self.scratch_arena.allocTensor(&.{ @intCast(m_verify), 64 * k_i }, .float32);
            part_idx = try self.scratch_arena.allocTensor(&.{ @intCast(m_verify), 64 * k_i }, .int32);
            tk_out_val = try self.scratch_arena.allocTensor(&.{ @intCast(m_verify), k_i }, .float32);
            tk_out_idx = try self.scratch_arena.allocTensor(&.{ @intCast(m_verify), k_i }, .int32);
        } else {
            verify_argmax_gpu = try self.scratch_arena.allocTensor(&.{@intCast(m_verify)}, .int32);
            part_val = try self.scratch_arena.allocTensor(&.{ @intCast(m_verify), 64 }, .float32);
            part_idx = try self.scratch_arena.allocTensor(&.{ @intCast(m_verify), 64 }, .int32);
        }

        const want_full_logits = out_verify_logits != null or out_verify_topk != null;
        const use_q2_verify = !want_full_logits and
            self.active_route == .hint8 and
            self.weights.lm_head == .hint8 and
            self.weights.lm_head_q2 != null and
            m_verify <= 16;

        const prep = try forward_dataflow.prepareForwardStepTree(
            self.ctx.dev,
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            .tree_verify,
            tree.tokens[0..m_verify],
            null,
            tree,
            if (use_q2_verify) verify_argmax_gpu else null,
            if (use_q2_verify) nonfinite_flag else null,
            sl,
            true,
            null,
            ple_ngram,
        );

        const do_verify_prof = blk_vp: {
            const raw = std.c.getenv("MLX_SERVE_QWEN4_VERIFY_PROFILE") orelse break :blk_vp false;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (s.len == 0 or std.mem.eql(u8, s, "0")) break :blk_vp false;
            const c = self.verify_profile_calls;
            self.verify_profile_calls +%= 1;
            break :blk_vp (c >= 3 and c < 13);
        };

        var step = try gpu_step.StepScope.begin(&self.ctx, &self.scratch_arena);
        errdefer step.abort();
        var enc = &step.enc;

        const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
            self.ctx.dev,
            &self.ctx.pipelines,
            enc,
            &self.ctx,
            &step,
            do_verify_prof,
            &self.scratch_arena,
            &prep,
            &self.weights,
            self.cfg,
            self.active_route,
            .tree_verify,
            tree.tokens[0..m_verify],
            sl,
            true,
            telemetry,
        );
        if (meta.prof_split_active) enc = &step.enc;

        if (!meta.used_q2_greedy_lm_head) {
            if (!meta.prof_split_active) enc.memoryBarrierBuffers();
            var logits_m = try qs.Tensor.initContiguous(
                sl.logits_f32.mtlBuf(),
                sl.logits_f32.byteOffset(),
                sl.logits_f32.hostPtr(),
                &.{ @intCast(m_verify), vocab },
                .float32,
            );
            logits_m.owner = sl.logits_f32.owner;
            if (out_verify_topk) |tk| {
                _ = try qwen4_model.dispatch.encodeTopKFiniteF32(self.ctx.dev, &self.ctx.pipelines, enc, .{
                    .logits = logits_m,
                    .part_val = part_val.?,
                    .part_idx = part_idx.?,
                    .out_val = tk_out_val.?,
                    .out_idx = tk_out_idx.?,
                    .nonfinite_flag = nonfinite_flag,
                    .k_req = tk.k_req,
                    .suppress_mask = self.weights.suppressMaskGpuOpt(),
                });
            } else {
                _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(self.ctx.dev, &self.ctx.pipelines, enc, .{
                    .logits = logits_m,
                    .part_val = part_val.?,
                    .part_idx = part_idx.?,
                    .out_ids = verify_argmax_gpu.?,
                    .nonfinite_flag = nonfinite_flag,
                    .dst_offset = 0,
                    .suppress_mask = self.weights.suppressMaskGpuOpt(),
                });
            }
        }

        const t_before_commit_ns = gpu_step.monotonicNowNs();
        const tm = try step.commitAndWait();
        const t_after_commit_ns = gpu_step.monotonicNowNs();

        if (nonfinite_flag.hostSlice(u32).?[0] != 0) return error.NonFiniteLogits;

        if (meta.prof_split_active) {
            var rb1_ms: f64 = 0.0;
            var rbm_ms: f64 = 0.0;
            if (out_verify_logits != null) {
                const v_len: usize = @intCast(self.cfg.vocab_size);
                const t_rb0 = gpu_step.monotonicNowNs();
                var acc: f32 = 0.0;
                if (sliceRowF32(sl.logits_f32, 0, v_len)) |r0| {
                    var k: usize = 0;
                    while (k < r0.len) : (k += 16) acc += r0[k];
                }
                const t_rb1 = gpu_step.monotonicNowNs();
                for (1..m_verify) |vi| {
                    if (sliceRowF32(sl.logits_f32, vi, v_len)) |ri| {
                        var k: usize = 0;
                        while (k < ri.len) : (k += 16) acc += ri[k];
                    }
                }
                const t_rbm = gpu_step.monotonicNowNs();
                std.mem.doNotOptimizeAway(acc);
                rb1_ms = gpu_step.elapsedMs(t_rb0, t_rb1);
                rbm_ms = gpu_step.elapsedMs(t_rb0, t_rbm);
            }
            const mode_lbl: []const u8 = if (out_verify_topk != null)
                "sampled_topk"
            else if (out_verify_logits != null)
                "sampled"
            else
                "greedy";
            std.debug.print(
                "qwen4[verify_split]: call={d} mode={s} m={d} trunk_gpu_ms={d:.3} lm_gpu_ms={d:.3} finite_gpu_ms={d:.3} rb_1row_ms={d:.3} rb_m_ms={d:.3} lm_direct_f32={}\n",
                .{
                    self.verify_profile_calls - 1,
                    mode_lbl,
                    m_verify,
                    meta.prof_trunk_gpu_ms,
                    meta.prof_lm_gpu_ms,
                    if (meta.used_q2_greedy_lm_head) 0.0 else tm.elapsedMs(),
                    rb1_ms,
                    rbm_ms,
                    meta.prof_lm_direct_f32,
                },
            );
        }

        if (out_verify_argmax) |oa| {
            const vam_s = verify_argmax_gpu.?.hostSlice(i32) orelse return error.InvalidShape;
            for (0..m_verify) |vi| oa[vi] = @intCast(vam_s[vi]);
        }
        if (out_verify_logits) |ol| {
            const v_len: usize = @intCast(self.cfg.vocab_size);
            for (0..m_verify) |vi| {
                ol[vi] = sliceRowF32(sl.logits_f32, vi, v_len) orelse return error.InvalidShape;
            }
        }
        if (out_verify_topk) |tk| {
            const n_out: usize = @as(usize, m_verify) * @as(usize, tk.k_req);
            const gv = tk_out_val.?.hostSlice(f32) orelse return error.InvalidShape;
            const gi = tk_out_idx.?.hostSlice(i32) orelse return error.InvalidShape;
            @memcpy(tk.out_vals[0..n_out], gv[0..n_out]);
            @memcpy(tk.out_ids[0..n_out], gi[0..n_out]);
        }

        const vc = &sl.verify_capture.?;
        vc.active_len = m_verify;
        vc.active_kv_pos = sl.kv_pos;
        @memcpy(vc.active_tokens[0..m_verify], tree.tokens[0..m_verify]);
        vc.gdn_full_accept_valid = meta.vc_gdn_full_accept;
        vc.gdn_replay_valid = meta.vc_gdn_replay_valid;

        try prep.plan.expected_calls.verify(telemetry);
        const rcpt: gpu_step.StepReceipt = .{
            .active_route = self.active_route,
            .command_buffers = step.total_cbs,
            .host_sync_drains = 0,
            .gpu_elapsed_ms = tm.elapsedMs(),
            .encode_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_before_commit_ns),
            .wall_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_after_commit_ns),
            .total_kernel_calls = telemetry.total(),
        };
        self.last_receipt = rcpt;
        self.logStepTiming(if (prep.is_branching_tree) "verify_tree" else "verify_lin", m_verify, kv0, true, rcpt, rt0);
        return rcpt;
    }

    pub const runVerifyTreeStep = verifySpeculativeTree;

    /// ONE single-owner atomic commit moving ALL 4 subsystems (GDN, Full-Attention KV/QSA,
    /// PLE, and active drafter) forward by `k_commit = accepted + 1` positions (`1..MAX_VERIFY_TOKENS`)
    /// in ONE CommandBuffer. Zero per-subsystem rollback/rewind paths; works for ANY draft depth
    /// and ANY branching tree path.
    pub fn commitSpeculativeRound(
        self: *MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        return self.commitSpeculativeRoundPath(slot, accepted, verified_tokens, null, ple_ngram, telemetry);
    }

    pub const commitSpeculativeTree = commitSpeculativeRoundPath;

    pub fn commitSpeculativeRoundPath(
        self: *MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        accepted_path_opt: ?[]const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        const sl = &self.slot_states[slot];
        const vc = if (sl.verify_capture) |*v| v else return error.NoActiveVerifyCapture;
        const k_commit: u32 = accepted + 1;
        if (vc.active_len == 0 or k_commit > vc.active_len or verified_tokens.len != k_commit) {
            return error.InvalidAcceptedCount;
        }
        if (vc.active_kv_pos != sl.kv_pos) return error.NoActiveVerifyCapture;

        var default_path: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
        for (0..k_commit) |pi| default_path[pi] = @intCast(pi);
        const path: []const u32 = if (accepted_path_opt) |ap| blk_ap: {
            if (ap.len != k_commit) return error.InvalidAcceptedCount;
            for (ap) |node| {
                if (node >= vc.active_len) return error.InvalidAcceptedCount;
            }
            break :blk_ap ap;
        } else default_path[0..k_commit];

        // Every accepted verify step runs `verify_1disp` (`gdn_replay_valid == true`);
        // token-by-token replay was deleted with the scalar verify branch (verifyReady design).
        if (!vc.gdn_replay_valid) return error.NoActiveVerifyCapture;

        _ = try self.executeCommitFastPath(slot, accepted, verified_tokens, path, null, ple_ngram, telemetry);
    }

    /// Fused 1-CommandBuffer 4-subsystem atomic commit PLUS Round `N+1` DFlash2 selector draft
    /// (`encodeDraftSelector`), eliminating the Commit->Draft CB boundary & GPU idle bubble on every
    /// continuing round (cutting 3 CBs/round -> 2 CBs/round on the 35B selector-tree hot path).
    pub fn commitAndDraftNextTree(
        self: *MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        accepted_path_opt: ?[]const u32,
        next_root_token: u32,
        next_max_draft: u32,
        stop_tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!spec_tree.SpecTree {
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        const sl = &self.slot_states[slot];
        const vc = if (sl.verify_capture) |*v| v else return error.NoActiveVerifyCapture;
        if (!vc.gdn_replay_valid) return error.NoActiveVerifyCapture;

        if (!self.usesDFlash2SelectorTree() or slot >= self.dflash2_slots.len or vc.dflash2_num_taps == 0) {
            try self.commitSpeculativeTree(slot, accepted, verified_tokens, accepted_path_opt, ple_ngram, telemetry);
            return self.draftSpeculativeTree(slot, next_root_token, next_max_draft, stop_tokens, telemetry);
        }

        const k_commit: u32 = accepted + 1;
        if (vc.active_len == 0 or k_commit > vc.active_len or verified_tokens.len != k_commit) {
            return error.InvalidAcceptedCount;
        }
        if (vc.active_kv_pos != sl.kv_pos) return error.NoActiveVerifyCapture;

        var default_path: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
        for (0..k_commit) |pi| default_path[pi] = @intCast(pi);
        const path: []const u32 = if (accepted_path_opt) |ap| blk_ap: {
            if (ap.len != k_commit) return error.InvalidAcceptedCount;
            for (ap) |node| {
                if (node >= vc.active_len) return error.InvalidAcceptedCount;
            }
            break :blk_ap ap;
        } else default_path[0..k_commit];

        return (try self.executeCommitFastPath(
            slot,
            accepted,
            verified_tokens,
            path,
            .{
                .root_token = next_root_token,
                .max_draft = next_max_draft,
                .stop_tokens = stop_tokens,
            },
            ple_ngram,
            telemetry,
        )).?;
    }

    const FusedNextDraftRequest = struct {
        root_token: u32,
        max_draft: u32,
        stop_tokens: []const u32,
    };

    const StagedNextDraft = struct {
        q_len: u32,
        k_sel: u32,
        max_draft_clamped: u32,
        ds_next: drafter_dflash2.DFlash2SlotState,
        attn_plan: drafter_dflash2.DraftAttnPlan,
        draft_ids_gpu: qs.Tensor,
        q_pos: qs.Tensor,
        attn_meta: qs.Tensor,
        out_cands_i32: qs.Tensor,
        out_probs_f32: qs.Tensor,
        nonfinite_flag: qs.Tensor,
    };

    const CommitProfileMode = enum { off, summary, phases };

    fn commitProfileMode() CommitProfileMode {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_COMMIT_PROFILE") orelse return .off;
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (val.len == 0 or std.mem.eql(u8, val, "0")) return .off;
        if (std.mem.eql(u8, val, "summary")) return .summary;
        return .phases;
    }

    const PhaseSplitTiming = struct {
        gpu_ms: f64 = 0.0,
        enc_ms: f64 = 0.0,
        wall_ms: f64 = 0.0,
    };

    fn finishProfilePhase(
        step: *gpu_step.StepScope,
        ctx: *qs.Context,
        t_phase0_ns: *u64,
        out: *PhaseSplitTiming,
        reopen: bool,
    ) qs.Error!void {
        const t_sub_ns = gpu_step.monotonicNowNs();
        const tm = try step.commitAndWait();
        const t_done_ns = gpu_step.monotonicNowNs();
        out.gpu_ms = tm.elapsedMs();
        out.enc_ms = gpu_step.elapsedMs(t_phase0_ns.*, t_sub_ns);
        out.wall_ms = gpu_step.elapsedMs(t_phase0_ns.*, t_done_ns);
        if (reopen) {
            try step.reopen(ctx);
            t_phase0_ns.* = gpu_step.monotonicNowNs();
        }
    }

    fn executeCommitFastPath(
        self: *MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        path: []const u32,
        next_draft_opt: ?FusedNextDraftRequest,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!?spec_tree.SpecTree {
        const sl = &self.slot_states[slot];
        const vc = &sl.verify_capture.?;
        const k_commit: u32 = accepted + 1;
        const base_pos: u32 = vc.active_kv_pos;
        const active_len: u32 = vc.active_len;
        const is_seq_prefix = spec_decode.isSequentialPrefix(path);

        const gdn_alt = sl.gdn_states_alt orelse return error.NoActiveVerifyCapture;
        const conv_alt = sl.gdn_conv_states_alt orelse return error.NoActiveVerifyCapture;
        const need_gdn_replay = !vc.gdn_full_accept_valid or !is_seq_prefix or k_commit < active_len;

        const dev = self.ctx.dev;
        const pcache = &self.ctx.pipelines;
        const scratch = &self.scratch_arena;
        if (self.dflash2 != null and slot < self.dflash2_slots.len and self.dflash2_slots[slot].pending_append_rows > 0) {
            try self.flushPendingDFlash2AppendSync(slot);
        }
        const prof_mode = commitProfileMode();
        const t_start_ns = gpu_step.monotonicNowNs();
        const rt0 = self.last_runtime_compile_count;

        try scratch.reset();

        // Pre-stage ALL host-written inputs & unified-memory outputs monotonically at offset 0 of
        // `scratch` BEFORE opening the Metal CommandBuffer so NO transient GPU allocation in `sc_cur`
        // can ever alias or race against them.
        const need_path_gather = (!is_seq_prefix or k_commit < vc.active_len) and !(self.active_route == .oq4e and is_seq_prefix);
        const need_hint8_gdn_replay_meta = need_gdn_replay and self.active_route != .oq4e;
        var path_t_opt: ?qs.Tensor = null;
        var n_path_t_opt: ?qs.Tensor = null;
        var conv_rows_t_opt: ?qs.Tensor = null;
        if (need_hint8_gdn_replay_meta or need_path_gather) {
            const path_t = try scratch.allocTensor(&.{@intCast(k_commit)}, .int32);
            const ps = path_t.hostSlice(i32).?;
            for (0..k_commit) |pi| ps[pi] = @intCast(path[pi]);
            path_t_opt = path_t;
        }
        if (need_hint8_gdn_replay_meta) {
            const n_path_t = try scratch.allocTensor(&.{1}, .int32);
            n_path_t.hostSlice(i32).?[0] = @intCast(k_commit);
            const conv_rows_t = try scratch.allocTensor(&.{3}, .int32);
            const crs = conv_rows_t.hostSlice(i32).?;
            for (0..3) |ci| {
                const idx = k_commit + @as(u32, @intCast(ci));
                crs[ci] = if (idx < 3) @intCast(idx) else @intCast(3 + path[idx - 3]);
            }
            n_path_t_opt = n_path_t;
            conv_rows_t_opt = conv_rows_t;
        }
        var ple_rows_t_opt: ?qs.Tensor = null;
        if (!is_seq_prefix) {
            if (sl.ple_conv_state) |pcs| {
                if (vc.ple_conv_cat != null) {
                    const state_len: usize = @intCast(pcs.shape[1]);
                    const ple_rows_t = try scratch.allocTensor(&.{@intCast(state_len)}, .int32);
                    const prs = ple_rows_t.hostSlice(i32).?;
                    const kc_u: usize = @intCast(k_commit);
                    if (kc_u < state_len) {
                        const keep_old: usize = state_len - kc_u;
                        for (0..keep_old) |dr| prs[dr] = @intCast(kc_u + dr);
                        for (path, 0..) |node, pi| prs[keep_old + pi] = @intCast(state_len + @as(usize, node));
                    } else {
                        for (0..state_len) |dr| {
                            const node = path[kc_u - state_len + dr];
                            prs[dr] = @intCast(state_len + @as(usize, node));
                        }
                    }
                    ple_rows_t_opt = ple_rows_t;
                }
            }
        }

        const mtp_host: ?drafter_mtp.MtpHostScratch = if (sl.mtp != null and self.weights.mtp != null) blk_mh: {
            const lr: i32 = @intCast(@max(self.cfg.hc_lowrank, 1));
            const ratio: u32 = @max(self.cfg.qsa.compress_ratio, 1);
            const max_offs: i32 = @intCast(@max((k_commit + ratio) / ratio + 1, 2));
            break :blk_mh .{
                .tok_ids = try scratch.allocTensor(&.{@intCast(k_commit)}, .int32),
                .qsa_offs = try scratch.allocTensor(&.{max_offs}, .int32),
                .ones_lr = try scratch.allocTensor(&.{ @intCast(k_commit), lr }, .bfloat16),
                .two_s = try scratch.allocTensor(&.{1}, .bfloat16),
            };
        } else null;

        var expected_df2_plan_opt: ?drafter_dflash2.DFlash2SlotState.RingWritePlan = null;
        const df2_ctx_pos_opt: ?qs.Tensor = if (self.dflash2 != null and slot < self.dflash2_slots.len and vc.dflash2_num_taps > 0) blk_dfp: {
            const ds = &self.dflash2_slots[slot];
            const plan = try ds.planAppend(k_commit);
            expected_df2_plan_opt = plan;
            const keep_in: u32 = plan.first_len + plan.wrap_len;
            const drop_in: u32 = k_commit - keep_in;
            const p = try scratch.allocTensor(&.{2}, .int32);
            const ps = p.hostSlice(i32).?;
            ps[0] = @intCast(base_pos + drop_in);
            ps[1] = @intCast(keep_in);
            break :blk_dfp p;
        } else null;

        var staged_next_opt: ?StagedNextDraft = null;
        if (next_draft_opt) |nd| {
            const dw = &self.dflash2.?;
            const ds = &self.dflash2_slots[slot];
            const next_kv_pos: u32 = base_pos + k_commit;
            const avail_next_draft: u32 = self.context_window -| (next_kv_pos + 1);
            const max_draft_clamped: u32 = @min(nd.max_draft, @min(spec_decode.MAX_DRAFT_TOKENS, avail_next_draft));
            const draft_cap: u32 = @min(max_draft_clamped, dw.config.draftCount());
            if (draft_cap > 0) {
                const q_len: u32 = draft_cap + 1;
                const k_sel: u32 = @min(@max(dw.config.selector_top_k, 1), 16);
                var ds_next = ds.*;
                ds_next.commitAppendPlan(expected_df2_plan_opt.?);
                const next_anchor_pos: u32 = ds_next.absLen();
                const attn_plan = try drafter_dflash2.planDraftAttn(&ds_next, next_anchor_pos, q_len, dw.config.sliding_window);

                const draft_ids_gpu = try scratch.allocTensor(&.{@intCast(q_len)}, .int32);
                const dids = draft_ids_gpu.hostSlice(i32).?;
                dids[0] = @intCast(nd.root_token);
                for (1..q_len) |di| dids[di] = @intCast(dw.config.mask_token_id);

                const q_pos = try scratch.allocTensor(&.{1}, .int32);
                q_pos.hostSlice(i32).?[0] = @intCast(next_anchor_pos);

                const attn_meta = try scratch.allocTensor(&.{5}, .int32);
                const ms = attn_meta.hostSlice(i32).?;
                for (0..5) |mi| ms[mi] = attn_plan.meta[mi];

                const out_cands_i32 = try scratch.allocTensor(&.{@intCast((q_len - 1) * k_sel)}, .int32);
                const out_probs_f32 = try scratch.allocTensor(&.{@intCast((q_len - 1) * k_sel * k_sel)}, .float32);
                const nonfinite_flag = try scratch.allocTensor(&.{1}, .uint32);
                nonfinite_flag.hostSlice(u32).?[0] = 0;

                staged_next_opt = .{
                    .q_len = q_len,
                    .k_sel = k_sel,
                    .max_draft_clamped = max_draft_clamped,
                    .ds_next = ds_next,
                    .attn_plan = attn_plan,
                    .draft_ids_gpu = draft_ids_gpu,
                    .q_pos = q_pos,
                    .attn_meta = attn_meta,
                    .out_cands_i32 = out_cands_i32,
                    .out_probs_f32 = out_probs_f32,
                    .nonfinite_flag = nonfinite_flag,
                };
            }
        }

        // All transient GPU allocations begin strictly AFTER all host-staged inputs & outputs.
        const t_stage_end_ns = gpu_step.monotonicNowNs();
        const cpu_stage_ms = gpu_step.elapsedMs(t_start_ns, t_stage_end_ns);
        var sc_cur = drafter_mtp.ScratchCursor.fromArena(scratch);
        const post_stage_off = sc_cur.offset;

        var step = try gpu_step.StepScope.begin(&self.ctx, scratch);
        errdefer step.abort();
        var enc = &step.enc;

        var pt_gdn: PhaseSplitTiming = .{};
        var pt_kv_ple: PhaseSplitTiming = .{};
        var pt_qsa: PhaseSplitTiming = .{};
        var pt_df2_app: PhaseSplitTiming = .{};
        var pt_df2_5l: PhaseSplitTiming = .{};
        var pt_df2_sel: PhaseSplitTiming = .{};
        var t_phase0_ns = gpu_step.monotonicNowNs();

        // ── Wave 1 (ALL INDEPENDENT — ONE SINGLE CONCURRENT WAVE, ZERO INTERMEDIATE BARRIERS) ──
        // Runs concurrently:
        //   1) 30 GDN `encodeDecodeReplay` dispatches (writes only `gdn_states_alt`/`gdn_conv_states_alt`)
        //   2) 10 Full-Attn `encodeKvPathGatherAppend` (writes K+V directly into `kv_caches` at
        //      `base_pos+pi` AND gathers contiguous `kraw_dst` in 1 dispatch/layer; or direct
        //      `kvAppendPairBf16` when `is_seq_prefix and k_commit == active_len`)
        //   3) 1 PLE rolling conv state `encodeRowGatherBf16` (or contiguous `copyStrided`)
        //   4) 1 `verify_h_stream` / 5 DFlash2 tap `encodeRowGatherBf16` dispatches (when `!is_seq_prefix`)
        if (need_gdn_replay) {
            if (self.active_route == .oq4e) {
                if (!is_seq_prefix) return error.VerifyUnsupported;
                const kc_i32: i32 = @intCast(k_commit);
                var gi: usize = 0;
                for (self.weights.layers) |lw| {
                    if (lw.attn != .linear) continue;
                    const g = lw.attn.linear;
                    const st_in = if (sl.gdn_buf_idx == 1) gdn_alt[gi].raw else sl.gdn_states[gi].raw;
                    const st_out = if (sl.gdn_buf_idx == 0) gdn_alt[gi].raw else sl.gdn_states[gi].raw;
                    const ci_raw = if (sl.gdn_buf_idx == 1) conv_alt[gi] else sl.gdn_conv_states[gi];
                    const co_raw = if (sl.gdn_buf_idx == 0) conv_alt[gi] else sl.gdn_conv_states[gi];
                    var qkv_k = try qs.Tensor.initContiguous(vc.oq4e_gdn_qkv[gi].mtlBuf(), vc.oq4e_gdn_qkv[gi].byteOffset(), vc.oq4e_gdn_qkv[gi].hostPtr(), &.{ kc_i32, 8192 }, .bfloat16);
                    qkv_k.owner = vc.oq4e_gdn_qkv[gi].owner;
                    var z_k = try qs.Tensor.initContiguous(vc.oq4e_gdn_z[gi].mtlBuf(), vc.oq4e_gdn_z[gi].byteOffset(), vc.oq4e_gdn_z[gi].hostPtr(), &.{ kc_i32, 4096 }, .bfloat16);
                    z_k.owner = vc.oq4e_gdn_z[gi].owner;
                    var b_k = try qs.Tensor.initContiguous(vc.oq4e_gdn_b[gi].mtlBuf(), vc.oq4e_gdn_b[gi].byteOffset(), vc.oq4e_gdn_b[gi].hostPtr(), &.{ kc_i32, 32 }, .bfloat16);
                    b_k.owner = vc.oq4e_gdn_b[gi].owner;
                    var a_k = try qs.Tensor.initContiguous(vc.oq4e_gdn_a[gi].mtlBuf(), vc.oq4e_gdn_a[gi].byteOffset(), vc.oq4e_gdn_a[gi].hostPtr(), &.{ kc_i32, 32 }, .bfloat16);
                    a_k.owner = vc.oq4e_gdn_a[gi].owner;
                    var co_v = try qs.Tensor.initContiguous(co_raw.mtlBuf(), co_raw.byteOffset(), co_raw.hostPtr(), &.{ 1, 3, 8192 }, .bfloat16);
                    co_v.owner = co_raw.owner;
                    // Disjoint per-layer throwaway output so all 30 GDN layers run concurrently in Wave 1.
                    const dummy_out = try sc_cur.allocTensor(&.{ kc_i32, 4096 }, .bfloat16);
                    _ = try turbonax_gdn.encodeOq4eDecodeStep(dev, pcache, enc, .{
                        .qkv = qkv_k,
                        .z_in = z_k,
                        .b_in = b_k,
                        .a_in = a_k,
                        .conv_state = ci_raw,
                        .conv_w = g.conv1d_w,
                        .a_log = g.a_log_bf16.?,
                        .dt_bias = g.dt_bias,
                        .state_in = st_in,
                        .norm_w = g.norm_w,
                        .conv_out = co_v,
                        .state_out = st_out,
                        .out = dummy_out,
                        .eps = self.cfg.rms_norm_eps,
                    });
                    gi += 1;
                }
            } else {
                const path_t = path_t_opt.?;
                const n_path_t = n_path_t_opt.?;
                const conv_rows_t = conv_rows_t_opt.?;
                const t_i32: i32 = @intCast(active_len);
                for (0..sl.gdn_states.len) |gi| {
                    const st_in = if (sl.gdn_buf_idx == 1) gdn_alt[gi].raw else sl.gdn_states[gi].raw;
                    const st_out = if (sl.gdn_buf_idx == 0) gdn_alt[gi].raw else sl.gdn_states[gi].raw;
                    const co_raw = if (sl.gdn_buf_idx == 0) conv_alt[gi] else sl.gdn_conv_states[gi];
                    var pk_v = try qs.Tensor.initContiguous(vc.gdn_pk[gi].mtlBuf(), vc.gdn_pk[gi].byteOffset(), vc.gdn_pk[gi].hostPtr(), &.{ t_i32, 16, 128 }, .float32);
                    pk_v.owner = vc.gdn_pk[gi].owner;
                    var pv_v = try qs.Tensor.initContiguous(vc.gdn_pv[gi].mtlBuf(), vc.gdn_pv[gi].byteOffset(), vc.gdn_pv[gi].hostPtr(), &.{ t_i32, 32, 128 }, .float32);
                    pv_v.owner = vc.gdn_pv[gi].owner;
                    var pg_v = try qs.Tensor.initContiguous(vc.gdn_pg[gi].mtlBuf(), vc.gdn_pg[gi].byteOffset(), vc.gdn_pg[gi].hostPtr(), &.{ t_i32, 32, 2 }, .float32);
                    pg_v.owner = vc.gdn_pg[gi].owner;
                    var ci_v = try qs.Tensor.initContiguous(vc.gdn_conv_in[gi].mtlBuf(), vc.gdn_conv_in[gi].byteOffset(), vc.gdn_conv_in[gi].hostPtr(), &.{ 1, t_i32 + 3, 8192 }, .bfloat16);
                    ci_v.owner = vc.gdn_conv_in[gi].owner;
                    var co_v = try qs.Tensor.initContiguous(co_raw.mtlBuf(), co_raw.byteOffset(), co_raw.hostPtr(), &.{ 1, 3, 8192 }, .bfloat16);
                    co_v.owner = co_raw.owner;

                    _ = try turbonax_gdn.encodeDecodeReplay(dev, pcache, enc, .{
                        .state_in = st_in,
                        .pk = pk_v,
                        .pv = pv_v,
                        .pg = pg_v,
                        .path = path_t,
                        .n_path = n_path_t,
                        .conv_in = ci_v,
                        .conv_rows = conv_rows_t,
                        .state_out = st_out,
                        .conv_out = co_v,
                    });
                }
            }
        }
        if (prof_mode == .phases) {
            try finishProfilePhase(&step, &self.ctx, &t_phase0_ns, &pt_gdn, true);
            enc = &step.enc;
        }

        // 2. Full-Attention KV + kraw gather (10 layers, 1 dispatch/layer in Wave 1):
        var pending_nb: [128]u32 = @splat(0);
        var pending_tl: [128]u32 = @splat(0);
        var full_layers: [128]*const model_weights.FullAttnTensorBlock = undefined;
        var kraw_list: [128]qs.Tensor = undefined;
        var qsa_cat_list: [128]qs.Tensor = undefined;
        var qsa_nnew_list: [128]u32 = @splat(0);
        var qsa_rem_list: [128]u32 = @splat(0);
        var qsa_tlen_list: [128]u32 = @splat(0);
        const hkv: i32 = @intCast(self.cfg.num_key_value_heads);
        const hd: i32 = @intCast(self.cfg.head_dim);
        const active_i: i32 = @intCast(vc.active_len);
        const k_i: i32 = @intCast(k_commit);
        const ratio: u32 = @max(self.cfg.qsa.compress_ratio, 1);
        const qsa_hd: u32 = @max(self.cfg.qsa.head_dim, 128);
        const qsa_rope_dim: u32 = @min(self.cfg.rotaryDims(), qsa_hd);
        var fi: usize = 0;
        var wave1_wrote_kraw = false;
        var any_qsa_concat = false;
        var any_qsa_new = false;
        var any_qsa_rem = false;
        for (self.weights.layers) |*lw| {
            if (lw.attn != .full) continue;
            full_layers[fi] = &lw.attn.full;
            var ck = try qs.Tensor.initContiguous(vc.attn_cand_k[fi].mtlBuf(), vc.attn_cand_k[fi].byteOffset(), vc.attn_cand_k[fi].hostPtr(), &.{ 1, hkv, active_i, hd }, .bfloat16);
            ck.owner = vc.attn_cand_k[fi].owner;
            var cv = try qs.Tensor.initContiguous(vc.attn_cand_v[fi].mtlBuf(), vc.attn_cand_v[fi].byteOffset(), vc.attn_cand_v[fi].hostPtr(), &.{ 1, hkv, active_i, hd }, .bfloat16);
            cv.owner = vc.attn_cand_v[fi].owner;

            if (self.active_route == .oq4e and is_seq_prefix) {
                // On oQ4e linear verify, `encodeOq4ePrepQk` already wrote candidate KV directly into
                // `sl.kv_{k,v}_caches[fi]` at `base_pos..base_pos+active_len-1`; advancing `kv_pos`
                // commits `[0..k_commit)` in O(1) zero-copy, and only `cand_kraw[0..k_commit)` needs QSA commit.
                var kraw_v = try qs.Tensor.initContiguous(vc.attn_cand_kraw[fi].mtlBuf(), vc.attn_cand_kraw[fi].byteOffset(), vc.attn_cand_kraw[fi].hostPtr(), &.{ k_i, @intCast(qsa_hd) }, .bfloat16);
                kraw_v.owner = vc.attn_cand_kraw[fi].owner;
                kraw_list[fi] = kraw_v;
            } else if (need_path_gather) {
                var kraw_all = try qs.Tensor.initContiguous(vc.attn_cand_kraw[fi].mtlBuf(), vc.attn_cand_kraw[fi].byteOffset(), vc.attn_cand_kraw[fi].hostPtr(), &.{ active_i, @intCast(qsa_hd) }, .bfloat16);
                kraw_all.owner = vc.attn_cand_kraw[fi].owner;
                const kraw_contig = try sc_cur.allocTensor(&.{ k_i, @intCast(qsa_hd) }, .bfloat16);
                _ = try qwen4_model.dispatch.encodeKvPathGatherAppend(dev, pcache, enc, .{
                    .cand_k = ck,
                    .cand_v = cv,
                    .cand_kraw = kraw_all,
                    .path = path_t_opt.?,
                    .kv_k_dst = sl.kv_k_caches[fi],
                    .kv_v_dst = sl.kv_v_caches[fi],
                    .kraw_dst = kraw_contig,
                    .k_commit = k_commit,
                    .hkv = @intCast(hkv),
                    .hd = @intCast(hd),
                    .qsa_hd = qsa_hd,
                    .active_len = vc.active_len,
                    .ctx_win = @intCast(sl.kv_k_caches[fi].shape[2]),
                    .base_pos = base_pos,
                });
                kraw_list[fi] = kraw_contig;
                wave1_wrote_kraw = true;
            } else {
                try qs.ops.kvAppendPairBf16(dev, pcache, enc, ck, cv, sl.kv_k_caches[fi], sl.kv_v_caches[fi], base_pos);
                var kraw_v = try qs.Tensor.initContiguous(vc.attn_cand_kraw[fi].mtlBuf(), vc.attn_cand_kraw[fi].byteOffset(), vc.attn_cand_kraw[fi].hostPtr(), &.{ k_i, @intCast(qsa_hd) }, .bfloat16);
                kraw_v.owner = vc.attn_cand_kraw[fi].owner;
                kraw_list[fi] = kraw_v;
            }

            const t_len = sl.qsa_k_tail_lens[fi];
            const cat_len = t_len + k_commit;
            const n_new = cat_len / ratio;
            const rem = cat_len % ratio;
            const pool_cap: u32 = @intCast(sl.qsa_k_pools[fi].shape[0]);
            const n_new_clamped: u32 = if (sl.qsa_nb_cached[fi] < pool_cap) @min(n_new, pool_cap - sl.qsa_nb_cached[fi]) else 0;
            qsa_tlen_list[fi] = t_len;
            qsa_nnew_list[fi] = n_new_clamped;
            qsa_rem_list[fi] = rem;
            pending_nb[fi] = sl.qsa_nb_cached[fi] + n_new_clamped;
            pending_tl[fi] = rem;
            if (t_len > 0) any_qsa_concat = true;
            if (n_new_clamped > 0) any_qsa_new = true;
            if (rem > 0) any_qsa_rem = true;
            fi += 1;
        }
        const n_full: usize = fi;

        // 3. PLE rolling conv state (Layer 1) concurrently in Wave 1 (1 dispatch for both linear & branching!).
        var ple_conv_committed = false;
        if (sl.ple_conv_state) |pcs| {
            if (vc.ple_conv_cat) |pcat| {
                const state_len: usize = @intCast(pcs.shape[1]);
                const c_tot: usize = @intCast(pcs.shape[2]);
                if (is_seq_prefix) {
                    const row_b: usize = c_tot * 2;
                    const src_off_b: usize = @as(usize, k_commit) * row_b;
                    var src_sl = try qs.Tensor.initContiguous(pcat.mtlBuf(), pcat.byteOffset() + src_off_b, if (pcat.hostPtr()) |p| p + src_off_b else null, &.{ 1, @intCast(state_len), @intCast(c_tot) }, .bfloat16);
                    src_sl.owner = pcat.owner;
                    try qs.ops.copyStrided(dev, pcache, enc, src_sl, pcs);
                } else {
                    var pcat_2d = try qs.Tensor.initContiguous(pcat.mtlBuf(), pcat.byteOffset(), pcat.hostPtr(), &.{ @intCast(state_len + vc.active_len), @intCast(c_tot) }, .bfloat16);
                    pcat_2d.owner = pcat.owner;
                    var pcs_2d = try qs.Tensor.initContiguous(pcs.mtlBuf(), pcs.byteOffset(), pcs.hostPtr(), &.{ @intCast(state_len), @intCast(c_tot) }, .bfloat16);
                    pcs_2d.owner = pcs.owner;
                    _ = try qwen4_model.dispatch.encodeRowGatherBf16(dev, pcache, enc, .{
                        .src = pcat_2d,
                        .row_idx = ple_rows_t_opt.?,
                        .dst = pcs_2d,
                        .n_rows = @intCast(state_len),
                        .width = @intCast(c_tot),
                    });
                }
                ple_conv_committed = true;
            }
        }

        // 4. Gather non-sequential rows of `verify_h_stream` / `dflash2_taps` concurrently in Wave 1 (1 dispatch/tensor!).
        var wave1_wrote_drafter = false;
        var mtp_h_stream_use: qs.Tensor = vc.verify_h_stream;
        if (!is_seq_prefix and mtp_host != null and vc.has_verify_h_stream) {
            const kh: i32 = @intCast(@max(self.cfg.hc_count, 1) * self.cfg.hidden_size);
            const gathered_h = try sc_cur.allocTensor(&.{ k_i, kh }, .bfloat16);
            var vh_2d = try qs.Tensor.initContiguous(vc.verify_h_stream.mtlBuf(), vc.verify_h_stream.byteOffset(), vc.verify_h_stream.hostPtr(), &.{ active_i, kh }, .bfloat16);
            vh_2d.owner = vc.verify_h_stream.owner;
            _ = try qwen4_model.dispatch.encodeRowGatherBf16(dev, pcache, enc, .{
                .src = vh_2d,
                .row_idx = path_t_opt.?,
                .dst = gathered_h,
                .n_rows = k_commit,
                .width = @intCast(kh),
            });
            mtp_h_stream_use = gathered_h;
            wave1_wrote_drafter = true;
        }
        var df2_taps_gathered: [spec_decode.MAX_DFLASH2_TAPS]qs.Tensor = undefined;
        var df2_taps_use: []const qs.Tensor = vc.dflash2_taps[0..vc.dflash2_num_taps];
        if (!is_seq_prefix and df2_ctx_pos_opt != null) {
            const dw = &self.dflash2.?;
            const h_dim: i32 = @intCast(dw.config.hidden_size);
            for (0..dw.config.num_target_layers) |ti| {
                const g_tap = try sc_cur.allocTensor(&.{ k_i, h_dim }, .bfloat16);
                const src_tap = vc.dflash2_taps[ti];
                var src_2d = try qs.Tensor.initContiguous(src_tap.mtlBuf(), src_tap.byteOffset(), src_tap.hostPtr(), &.{ active_i, h_dim }, .bfloat16);
                src_2d.owner = src_tap.owner;
                _ = try qwen4_model.dispatch.encodeRowGatherBf16(dev, pcache, enc, .{
                    .src = src_2d,
                    .row_idx = path_t_opt.?,
                    .dst = g_tap,
                    .n_rows = k_commit,
                    .width = @intCast(h_dim),
                });
                df2_taps_gathered[ti] = g_tap;
            }
            df2_taps_use = df2_taps_gathered[0..dw.config.num_target_layers];
            wave1_wrote_drafter = true;
        }

        // Single barrier after Wave 1 whenever Wave 2 reads `kraw_contig` or gathered drafter inputs.
        if (prof_mode == .phases) {
            try finishProfilePhase(&step, &self.ctx, &t_phase0_ns, &pt_kv_ple, true);
            enc = &step.enc;
        } else if ((wave1_wrote_kraw and (any_qsa_concat or any_qsa_new or any_qsa_rem)) or wave1_wrote_drafter) {
            enc.memoryBarrierBuffers();
        }

        // Wave 2a (concurrent): QSA tail concat (only when `t_len > 0`).
        for (0..n_full) |idx_f| {
            const t_len = qsa_tlen_list[idx_f];
            const k_raw_v = kraw_list[idx_f];
            if (t_len > 0) {
                const cat_len = t_len + k_commit;
                var tail_src = try qs.Tensor.initContiguous(sl.qsa_k_raw_tails[idx_f].mtlBuf(), sl.qsa_k_raw_tails[idx_f].byteOffset(), sl.qsa_k_raw_tails[idx_f].hostPtr(), &.{ @intCast(t_len), @intCast(qsa_hd) }, .bfloat16);
                tail_src.owner = sl.qsa_k_raw_tails[idx_f].owner;
                const cat_buf = try sc_cur.allocTensor(&.{ @intCast(cat_len), @intCast(qsa_hd) }, .bfloat16);
                try qs.ops.concatAxis2(dev, pcache, enc, tail_src, k_raw_v, cat_buf, 1, t_len, k_commit, qsa_hd);
                qsa_cat_list[idx_f] = cat_buf;
            } else {
                qsa_cat_list[idx_f] = k_raw_v;
            }
        }
        if (any_qsa_concat) enc.memoryBarrierBuffers();

        // Wave C (horizontal concurrent across all Full-Attn layers): fused 1-dispatch KGDAG
        // QSA block compression + RMSNorm + RoPE + pool write (60 dispatches/5 barriers -> 10 concurrent!).
        if (any_qsa_new) {
            if (qsa_hd == 128 and (qsa_rope_dim == 0 or qsa_rope_dim == 64 or qsa_rope_dim == 128)) {
                for (0..n_full) |idx_f| {
                    const nn_u = qsa_nnew_list[idx_f];
                    if (nn_u == 0) continue;
                    _ = try qwen4_model.dispatch.encodeQsaPoolKPrep(dev, pcache, enc, .{
                        .k_cat = qsa_cat_list[idx_f],
                        .norm_w = full_layers[idx_f].idx_k_norm,
                        .k_pool = sl.qsa_k_pools[idx_f],
                        .n_blocks = nn_u,
                        .ratio = ratio,
                        .nb_cached = sl.qsa_nb_cached[idx_f],
                        .rope_dims = qsa_rope_dim,
                        .pos_base = 0,
                        .eps = self.cfg.rms_norm_eps,
                        .rope_theta = self.cfg.rope_theta,
                    });
                }
            } else {
                var in_f32_list: [128]qs.Tensor = undefined;
                var mean_f32_list: [128]qs.Tensor = undefined;
                var mean_bf16_list: [128]qs.Tensor = undefined;
                var norm_bf16_list: [128]qs.Tensor = undefined;
                var rot_bf16_list: [128]qs.Tensor = undefined;

                for (0..n_full) |idx_f| {
                    const nn_u = qsa_nnew_list[idx_f];
                    if (nn_u == 0) continue;
                    const nn: i32 = @intCast(nn_u);
                    var full_k_3d = try qs.Tensor.initContiguous(qsa_cat_list[idx_f].mtlBuf(), qsa_cat_list[idx_f].byteOffset(), qsa_cat_list[idx_f].hostPtr(), &.{ nn, @intCast(ratio), @intCast(qsa_hd) }, .bfloat16);
                    full_k_3d.owner = qsa_cat_list[idx_f].owner;
                    in_f32_list[idx_f] = try sc_cur.allocTensor(&.{ nn, @intCast(ratio), @intCast(qsa_hd) }, .float32);
                    mean_f32_list[idx_f] = try sc_cur.allocTensor(&.{ nn, @intCast(qsa_hd) }, .float32);
                    mean_bf16_list[idx_f] = try sc_cur.allocTensor(&.{ nn, @intCast(qsa_hd) }, .bfloat16);
                    norm_bf16_list[idx_f] = try sc_cur.allocTensor(&.{ nn, @intCast(qsa_hd) }, .bfloat16);
                    rot_bf16_list[idx_f] = try sc_cur.allocTensor(&.{ nn, @intCast(qsa_hd) }, .bfloat16);
                    try qs.ops.cast(dev, pcache, enc, full_k_3d, in_f32_list[idx_f]);
                }
                enc.memoryBarrierBuffers();
                for (0..n_full) |idx_f| {
                    if (qsa_nnew_list[idx_f] == 0) continue;
                    try qs.ops.reduceAxis(dev, pcache, enc, in_f32_list[idx_f], mean_f32_list[idx_f], 1, .mean, .fast_lossless);
                }
                enc.memoryBarrierBuffers();
                for (0..n_full) |idx_f| {
                    if (qsa_nnew_list[idx_f] == 0) continue;
                    try qs.ops.cast(dev, pcache, enc, mean_f32_list[idx_f], mean_bf16_list[idx_f]);
                }
                enc.memoryBarrierBuffers();
                for (0..n_full) |idx_f| {
                    if (qsa_nnew_list[idx_f] == 0) continue;
                    try qs.ops.rmsNorm(dev, pcache, enc, mean_bf16_list[idx_f], full_layers[idx_f].idx_k_norm, norm_bf16_list[idx_f], self.cfg.rms_norm_eps, .fast_lossless);
                }
                enc.memoryBarrierBuffers();
                for (0..n_full) |idx_f| {
                    const nn_u = qsa_nnew_list[idx_f];
                    if (nn_u == 0) continue;
                    const nn: i32 = @intCast(nn_u);
                    var n4 = try qs.Tensor.initContiguous(norm_bf16_list[idx_f].mtlBuf(), norm_bf16_list[idx_f].byteOffset(), norm_bf16_list[idx_f].hostPtr(), &.{ 1, 1, nn, @intCast(qsa_hd) }, .bfloat16);
                    n4.owner = norm_bf16_list[idx_f].owner;
                    var r4 = try qs.Tensor.initContiguous(rot_bf16_list[idx_f].mtlBuf(), rot_bf16_list[idx_f].byteOffset(), rot_bf16_list[idx_f].hostPtr(), &.{ 1, 1, nn, @intCast(qsa_hd) }, .bfloat16);
                    r4.owner = rot_bf16_list[idx_f].owner;
                    try qs.ops.rope(dev, pcache, enc, n4, r4, qsa_rope_dim, false, self.cfg.rope_theta, @floatFromInt(ratio), @intCast(sl.qsa_nb_cached[idx_f]), .mlx);
                }
                enc.memoryBarrierBuffers();
                for (0..n_full) |idx_f| {
                    const nn_u = qsa_nnew_list[idx_f];
                    if (nn_u == 0) continue;
                    const nn: i32 = @intCast(nn_u);
                    const pool_off_b: usize = @as(usize, sl.qsa_nb_cached[idx_f]) * @as(usize, qsa_hd) * 2;
                    const dst_pool = try sl.qsa_k_pools[idx_f].advanceBytes(pool_off_b);
                    var dst_v = try qs.Tensor.initContiguous(dst_pool.mtlBuf(), dst_pool.byteOffset(), dst_pool.hostPtr(), &.{ nn, @intCast(qsa_hd) }, .bfloat16);
                    dst_v.owner = dst_pool.owner;
                    try qs.ops.copyStrided(dev, pcache, enc, rot_bf16_list[idx_f], dst_v);
                }
            }
        }
        // Wave D (concurrent with Wave C final copy): update unpooled QSA raw tails.
        if (any_qsa_rem) {
            for (0..n_full) |idx_f| {
                const rem = qsa_rem_list[idx_f];
                if (rem == 0) continue;
                const cat_len = qsa_tlen_list[idx_f] + k_commit;
                const rem_off_b: usize = @as(usize, (cat_len / ratio) * ratio) * @as(usize, qsa_hd) * 2;
                const rem_src_raw = try qsa_cat_list[idx_f].advanceBytes(rem_off_b);
                var rem_src = try qs.Tensor.initContiguous(rem_src_raw.mtlBuf(), rem_src_raw.byteOffset(), rem_src_raw.hostPtr(), &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
                rem_src.owner = rem_src_raw.owner;
                var rem_dst = try qs.Tensor.initContiguous(sl.qsa_k_raw_tails[idx_f].mtlBuf(), sl.qsa_k_raw_tails[idx_f].byteOffset(), sl.qsa_k_raw_tails[idx_f].hostPtr(), &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
                rem_dst.owner = sl.qsa_k_raw_tails[idx_f].owner;
                try qs.ops.copyStrided(dev, pcache, enc, rem_src, rem_dst);
            }
        }
        // 4. Active drafter commit (MTP head OR DFlash2 context KV ring append) in the SAME single CB.
        //    No barrier needed before DFlash2 `encodeAppendContext`: `df2_taps_use` was already synced at
        //    end of Wave 1 and has zero data dependency on QSA Wave C/D (and `sc_cur` is monotonic).
        if (prof_mode == .phases) {
            try finishProfilePhase(&step, &self.ctx, &t_phase0_ns, &pt_qsa, true);
            enc = &step.enc;
        } else if (mtp_host != null and (any_qsa_new or any_qsa_rem)) {
            enc.memoryBarrierBuffers();
        }
        if (mtp_host) |mh| {
            try drafter_mtp.encodeMtpCommit(
                dev,
                pcache,
                enc,
                &sc_cur,
                mh,
                &self.weights,
                &self.weights.mtp.?,
                self.cfg,
                &sl.mtp.?,
                accepted,
                verified_tokens,
                mtp_h_stream_use,
                base_pos,
            );
        }
        var df2_commit_plan_opt: ?drafter_dflash2.DFlash2SlotState.RingWritePlan = null;
        if (df2_ctx_pos_opt) |df2_pos| {
            const dw = &self.dflash2.?;
            const ds = &self.dflash2_slots[slot];
            df2_commit_plan_opt = try drafter_dflash2.encodeAppendContext(
                dev,
                pcache,
                enc,
                &sc_cur,
                df2_pos,
                dw,
                ds,
                df2_taps_use,
                k_commit,
            );
        }

        // 5. Fused Round `N+1` DFlash2 selector draft inside the SAME single CommandBuffer!
        //    Barrier guarantees updated `ds.k_rings`/`ds.v_rings` are visible and all Wave A..D
        //    transient scratch reads in `[post_stage_off ..)` have completed before rewinding `sc_cur`.
        if (prof_mode == .phases) {
            try finishProfilePhase(&step, &self.ctx, &t_phase0_ns, &pt_df2_app, staged_next_opt != null);
            if (staged_next_opt != null) enc = &step.enc;
        }
        if (staged_next_opt) |sn| {
            if (prof_mode != .phases) enc.memoryBarrierBuffers();
            sc_cur.rewind(post_stage_off);
            const dw = &self.dflash2.?;
            if (prof_mode == .phases) {
                const h_dim_i: i32 = @intCast(dw.config.hidden_size);
                const normed_out = try sc_cur.allocTensor(&.{ @intCast(sn.q_len), h_dim_i }, .bfloat16);
                const h_draft = try drafter_dflash2.encodeDraftHidden(
                    dev,
                    pcache,
                    enc,
                    &sc_cur,
                    sn.q_pos,
                    sn.attn_meta,
                    sn.attn_plan,
                    &self.weights,
                    dw,
                    &sn.ds_next,
                    sn.draft_ids_gpu,
                    sn.q_len,
                    normed_out,
                );
                try finishProfilePhase(&step, &self.ctx, &t_phase0_ns, &pt_df2_5l, true);
                enc = &step.enc;
                try drafter_dflash2.encodeDraftSelectorHead(
                    dev,
                    pcache,
                    enc,
                    &sc_cur,
                    &self.weights,
                    dw,
                    self.cfg,
                    sn.draft_ids_gpu,
                    h_draft,
                    sn.q_len,
                    sn.out_cands_i32,
                    sn.out_probs_f32,
                    sn.nonfinite_flag,
                );
            } else {
                try drafter_dflash2.encodeDraftSelector(
                    dev,
                    pcache,
                    enc,
                    &sc_cur,
                    sn.q_pos,
                    sn.attn_meta,
                    sn.attn_plan,
                    &self.weights,
                    dw,
                    self.cfg,
                    &sn.ds_next,
                    sn.draft_ids_gpu,
                    sn.q_len,
                    sn.out_cands_i32,
                    sn.out_probs_f32,
                    sn.nonfinite_flag,
                );
            }
        }
        if (sc_cur.high_water > scratch.offset) {
            scratch.offset = sc_cur.high_water;
            if (scratch.offset > scratch.high_water) {
                scratch.high_water = scratch.offset;
            }
        }

        const t_before_commit_ns = gpu_step.monotonicNowNs();
        var tm: qs.GpuTiming = .{ .start_s = 0.0, .end_s = 0.0 };
        if (prof_mode == .phases) {
            if (staged_next_opt != null) {
                try finishProfilePhase(&step, &self.ctx, &t_phase0_ns, &pt_df2_sel, false);
            }
        } else {
            tm = try step.commitAndWait();
        }
        const t_after_commit_ns = gpu_step.monotonicNowNs();

        // Check fused next-draft finiteness BEFORE mutating host slot cursors so `NonFiniteLogits`
        // never desyncs GPU slot state from `vtable.zig` (which skips `engine.advanceSlot` on error).
        const draft_nonfinite: bool = if (next_draft_opt != null)
            (if (staged_next_opt) |sn| sn.nonfinite_flag.hostSlice(u32).?[0] != 0 else false)
        else
            false;
        try finalizeCommitSlotCursors(
            sl,
            vc,
            if (slot < self.dflash2_slots.len) &self.dflash2_slots[slot] else null,
            df2_commit_plan_opt,
            base_pos,
            k_commit,
            n_full,
            pending_nb[0..n_full],
            pending_tl[0..n_full],
            ple_conv_committed,
            ple_ngram,
            verified_tokens,
            draft_nonfinite,
        );

        if (next_draft_opt) |nd| {
            if (staged_next_opt) |sn| {
                const sel_cfg = drafter_dflash2.configuredSelector();
                var eff_budget = sel_cfg.budget;
                eff_budget.max_nodes = @min(sel_cfg.budget.max_nodes, @as(u16, @intCast(sn.max_draft_clamped + 1)));
                eff_budget.min_nodes = @min(sel_cfg.budget.min_nodes, eff_budget.max_nodes);
                const t_tree0_ns = gpu_step.monotonicNowNs();
                const next_tree = spec_tree.expandBestFirstTree(
                    nd.root_token,
                    sn.out_cands_i32.hostSlice(i32).?,
                    sn.out_probs_f32.hostSlice(f32).?,
                    @intCast(sn.q_len - 1),
                    @intCast(sn.k_sel),
                    eff_budget,
                    sel_cfg.calib,
                    nd.stop_tokens,
                );
                const t_tree1_ns = gpu_step.monotonicNowNs();
                const cpu_tree_ms = gpu_step.elapsedMs(t_tree0_ns, t_tree1_ns);
                if (prof_mode == .summary) {
                    const enc_only_ms = gpu_step.elapsedMs(t_stage_end_ns, t_before_commit_ns);
                    const wall_cb_ms = gpu_step.elapsedMs(t_stage_end_ns, t_after_commit_ns);
                    const tot_ms = gpu_step.elapsedMs(t_start_ns, t_tree1_ns);
                    std.debug.print(
                        "qwen4[commit_prof_1cb]: kv_pos={d} k={d} seq={} qsa_new={} fused=1 cpu_stage={d:.3} encode={d:.3} gpu={d:.3} cb_wall={d:.3} cpu_tree={d:.3} total={d:.3}\n",
                        .{ base_pos, k_commit, is_seq_prefix, any_qsa_new, cpu_stage_ms, enc_only_ms, tm.elapsedMs(), wall_cb_ms, cpu_tree_ms, tot_ms },
                    );
                } else if (prof_mode == .phases) {
                    const sum_gpu = pt_gdn.gpu_ms + pt_kv_ple.gpu_ms + pt_qsa.gpu_ms + pt_df2_app.gpu_ms + pt_df2_5l.gpu_ms + pt_df2_sel.gpu_ms;
                    const sum_enc = pt_gdn.enc_ms + pt_kv_ple.enc_ms + pt_qsa.enc_ms + pt_df2_app.enc_ms + pt_df2_5l.enc_ms + pt_df2_sel.enc_ms;
                    const sum_wall = pt_gdn.wall_ms + pt_kv_ple.wall_ms + pt_qsa.wall_ms + pt_df2_app.wall_ms + pt_df2_5l.wall_ms + pt_df2_sel.wall_ms;
                    std.debug.print(
                        "qwen4[commit_prof_phases]: kv_pos={d} k={d} seq={} qsa_new={} cpu_stage={d:.3} gdn_gpu={d:.3} kv_ple_gpu={d:.3} qsa_gpu={d:.3} df2_app_gpu={d:.3} df2_5l_gpu={d:.3} df2_sel_gpu={d:.3} cpu_tree={d:.3} sum_gpu={d:.3} sum_enc={d:.3} sum_wall={d:.3}\n",
                        .{ base_pos, k_commit, is_seq_prefix, any_qsa_new, cpu_stage_ms, pt_gdn.gpu_ms, pt_kv_ple.gpu_ms, pt_qsa.gpu_ms, pt_df2_app.gpu_ms, pt_df2_5l.gpu_ms, pt_df2_sel.gpu_ms, cpu_tree_ms, sum_gpu, sum_enc, sum_wall },
                    );
                }
                const rcpt: gpu_step.StepReceipt = .{
                    .active_route = self.active_route,
                    .command_buffers = step.total_cbs,
                    .host_sync_drains = 0,
                    .gpu_elapsed_ms = tm.elapsedMs(),
                    .encode_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_before_commit_ns),
                    .wall_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_after_commit_ns),
                    .total_kernel_calls = telemetry.total(),
                };
                self.last_receipt = rcpt;
                self.logStepTiming("commit_draft", k_commit, base_pos, false, rcpt, rt0);
                return next_tree;
            }
            return spec_tree.SpecTree.fromLinearChain(nd.root_token, &.{}) catch unreachable;
        }
        if (prof_mode == .summary) {
            const enc_only_ms = gpu_step.elapsedMs(t_stage_end_ns, t_before_commit_ns);
            const wall_cb_ms = gpu_step.elapsedMs(t_stage_end_ns, t_after_commit_ns);
            std.debug.print(
                "qwen4[commit_prof_1cb]: kv_pos={d} k={d} seq={} qsa_new={} fused=0 cpu_stage={d:.3} encode={d:.3} gpu={d:.3} cb_wall={d:.3} cpu_tree=0.000 total={d:.3}\n",
                .{ base_pos, k_commit, is_seq_prefix, any_qsa_new, cpu_stage_ms, enc_only_ms, tm.elapsedMs(), wall_cb_ms, gpu_step.elapsedMs(t_start_ns, t_after_commit_ns) },
            );
        } else if (prof_mode == .phases) {
            const sum_gpu = pt_gdn.gpu_ms + pt_kv_ple.gpu_ms + pt_qsa.gpu_ms + pt_df2_app.gpu_ms;
            const sum_enc = pt_gdn.enc_ms + pt_kv_ple.enc_ms + pt_qsa.enc_ms + pt_df2_app.enc_ms;
            const sum_wall = pt_gdn.wall_ms + pt_kv_ple.wall_ms + pt_qsa.wall_ms + pt_df2_app.wall_ms;
            std.debug.print(
                "qwen4[commit_prof_phases]: kv_pos={d} k={d} seq={} qsa_new={} cpu_stage={d:.3} gdn_gpu={d:.3} kv_ple_gpu={d:.3} qsa_gpu={d:.3} df2_app_gpu={d:.3} df2_5l_gpu=0.000 df2_sel_gpu=0.000 cpu_tree=0.000 sum_gpu={d:.3} sum_enc={d:.3} sum_wall={d:.3}\n",
                .{ base_pos, k_commit, is_seq_prefix, any_qsa_new, cpu_stage_ms, pt_gdn.gpu_ms, pt_kv_ple.gpu_ms, pt_qsa.gpu_ms, pt_df2_app.gpu_ms, sum_gpu, sum_enc, sum_wall },
            );
        }
        return null;
    }

    /// Finalizes host-side slot cursors after a commit CB completes. When `draft_nonfinite` is
    /// true, fails closed with `error.NonFiniteLogits` BEFORE advancing `kv_pos`, `gdn_buf_idx`,
    /// QSA/PLE cursors, or the DFlash2 ring (marking `sl.dirty = true` so `resetSlotState` wipes
    /// GPU buffers) so GPU and host slot state never desync when `vtable.zig` skips `advanceSlot`.
    pub fn finalizeCommitSlotCursors(
        sl: *forward_dataflow.SlotDataflowState,
        vc: *spec_decode.VerifyCaptureState,
        df2_slot_opt: ?*drafter_dflash2.DFlash2SlotState,
        df2_commit_plan_opt: ?drafter_dflash2.DFlash2SlotState.RingWritePlan,
        base_pos: u32,
        k_commit: u32,
        n_full: usize,
        pending_nb: []const u32,
        pending_tl: []const u32,
        ple_conv_committed: bool,
        ple_ngram: ?*const ple_hash.NgramHash,
        verified_tokens: []const u32,
        draft_nonfinite: bool,
    ) ExecutorError!void {
        if (draft_nonfinite) {
            vc.clearActive();
            sl.dirty = true;
            return error.NonFiniteLogits;
        }
        if (df2_commit_plan_opt) |df2_plan| {
            if (df2_slot_opt) |ds| ds.commitAppendPlan(df2_plan);
        }
        sl.kv_pos = base_pos + k_commit;
        sl.gdn_buf_idx ^= 1;
        for (0..n_full) |idx_f| {
            sl.qsa_nb_cached[idx_f] = pending_nb[idx_f];
            sl.qsa_k_tail_lens[idx_f] = pending_tl[idx_f];
        }
        if (ple_conv_committed) sl.ple_conv_valid = true;
        if (ple_ngram) |nh| {
            const ctx_len: usize = @intCast(@max(nh.ngram_size -| 1, 1));
            var prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32 = @splat(nh.eos);
            if (sl.ple_prev_valid) {
                for (0..ctx_len) |k| prev_ctx[k] = sl.ple_prev_toks[k];
            }
            for (verified_tokens) |tok| {
                if (ctx_len > 1) {
                    var k: usize = 0;
                    while (k + 1 < ctx_len) : (k += 1) prev_ctx[k] = prev_ctx[k + 1];
                }
                prev_ctx[ctx_len - 1] = tok;
            }
            for (0..ctx_len) |k| sl.ple_prev_toks[k] = prev_ctx[k];
            sl.ple_prev_valid = true;
        }
        vc.clearActive();
    }
};

test "metal_executor: compiles cleanly and checks non-existent checkpoint dir fail-closed" {
    try std.testing.expect(!try ckpt.probeSafetensorsWeights(std.testing.allocator, "/nonexistent-qwen4-dir"));
}

test "metal_executor: planPrefillSplit splits final prompt token to 1-token decode matching upstream qwen4_hint8" {
    const testing = std.testing;
    // p14 single-chunk prefill (17,787 tok at chunk=18432): Phase 1A = 17,786 + Phase 1B = 1 decode token.
    const s_p14 = MetalExecutor.planPrefillSplit(.prefill, true, 17787);
    try testing.expectEqual(@as(usize, 17786), s_p14.prefix_len);
    try testing.expect(s_p14.tail_decode_one);

    // Last chunk of chunk=512 (379 tok): Phase 1A = 378 + Phase 1B = 1 decode token.
    const s_tail = MetalExecutor.planPrefillSplit(.prefill, true, 379);
    try testing.expectEqual(@as(usize, 378), s_tail.prefix_len);
    try testing.expect(s_tail.tail_decode_one);

    // Single-token prompt or prompt_len % chunk == 1: Phase 1A empty, Phase 1B = 1 decode token.
    const s_one = MetalExecutor.planPrefillSplit(.prefill, true, 1);
    try testing.expectEqual(@as(usize, 0), s_one.prefix_len);
    try testing.expect(s_one.tail_decode_one);

    // Non-final prefill chunk (emit_logits=false): never splits.
    const s_mid = MetalExecutor.planPrefillSplit(.prefill, false, 512);
    try testing.expectEqual(@as(usize, 512), s_mid.prefix_len);
    try testing.expect(!s_mid.tail_decode_one);

    // Decode & tree_verify regimes: never split.
    const s_dec = MetalExecutor.planPrefillSplit(.decode_batch, true, 4);
    try testing.expectEqual(@as(usize, 4), s_dec.prefix_len);
    try testing.expect(!s_dec.tail_decode_one);
    const s_ver = MetalExecutor.planPrefillSplit(.tree_verify, true, 8);
    try testing.expectEqual(@as(usize, 8), s_ver.prefix_len);
    try testing.expect(!s_ver.tail_decode_one);
}

test "metal_executor: scratch arena sized from (context=32768, chunk=512) holds multi-chunk prefill up to full context and refuses undersized arena at load" {
    const testing = std.testing;
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":1048576,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"ple_conv_kernel_size":6,
        \\"ngram_size":5,"heads_per_ngram":4,"num_experts":256,"num_experts_per_tok":8,
        \\"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    const cfg = try config.parseConfigJson(testing.allocator, cfg_json);
    const context_window: u32 = 32768;
    const qsa_nb: u32 = (context_window + cfg.qsa.compress_ratio - 1) / cfg.qsa.compress_ratio;
    const gdn_hv: u32 = 32;
    const gdn_hk: u32 = 16;
    const gdn_dk: u32 = 128;

    const arena_bytes = forward_dataflow.computeExecutorScratchBytes(
        cfg,
        .hint8,
        context_window,
        MAX_PREFILL_CHUNK,
        MAX_STEP_TOKENS,
        gdn_hv,
        gdn_hk,
        gdn_dk,
        cfg.shared_expert_intermediate_size,
        cfg.hidden_size,
        cfg.ple_conv_kernel,
        cfg.has_ple,
        16,
    );
    // Phase-overlaid scratch for 35B M=512 + ctx=32768 (fallback caps): strictly > 50 MiB and < 200 MiB.
    try testing.expect(arena_bytes > 50 * 1024 * 1024);
    try testing.expect(arena_bytes < 200 * 1024 * 1024);

    // Dry-run every chunk of a 17,725-token prompt AND a full 32,768-token prompt on a real arena.
    var ctx = qs.Context.init(testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();

    // 1) Undersized arena MUST fail cleanly at startup dry-run with `ArenaOutOfMemory`.
    var too_small = try ctx.createArena(@intCast(arena_bytes / 2));
    defer too_small.deinit();
    const worst_spec: forward_dataflow.StepScratchSpec = .{
        .cfg = cfg,
        .active_route = .hint8,
        .regime = .prefill,
        .tokens_in_step = MAX_PREFILL_CHUNK,
        .qsa_nb = qsa_nb,
        .gdn_hv = gdn_hv,
        .gdn_hk = gdn_hk,
        .gdn_dk = gdn_dk,
        .sh_inter = cfg.shared_expert_intermediate_size,
        .ple_emb_dim = cfg.hidden_size,
        .ple_k_size = cfg.ple_conv_kernel,
        .has_ple = cfg.has_ple,
        .ple_n_heads = 16,
        .ple_ngram_size = cfg.ple.ngram_size,
        .emit_logits = true,
    };
    try testing.expectError(error.ArenaOutOfMemory, forward_dataflow.dryRunVerifyScratch(&too_small, worst_spec));

    // 2) Properly sized arena succeeds across ALL chunks of a 17,725-token AND full 32,768-token prompt + verify.
    var ok_arena = try ctx.createArena(@intCast(arena_bytes));
    defer ok_arena.deinit();
    for ([_]u32{ 17725, context_window }) |prompt_len| {
        var pos: u32 = 0;
        var chunks: u32 = 0;
        while (pos < prompt_len) {
            const chunk_len: u32 = @min(MAX_PREFILL_CHUNK, prompt_len - pos);
            var sp = worst_spec;
            sp.tokens_in_step = chunk_len;
            sp.emit_logits = (pos + chunk_len == prompt_len);
            const used = try forward_dataflow.dryRunVerifyScratch(&ok_arena, sp);
            try testing.expect(used <= arena_bytes);
            pos += chunk_len;
            chunks += 1;
        }
        try testing.expect(chunks > 1);
    }
    var ver_spec = worst_spec;
    ver_spec.regime = .tree_verify;
    ver_spec.tokens_in_step = MAX_STEP_TOKENS;
    _ = try forward_dataflow.dryRunVerifyScratch(&ok_arena, ver_spec);

    // 3) Large recipe prefill chunks (`2048`, `4096`, `8192`, `18432`) size monotonically and
    //    `18432` dry-runs across a full 32,768-token prompt (2 chunks: 18432 + 14336).
    var prev_bytes: u64 = arena_bytes;
    for ([_]u32{ 2048, 4096, 8192, 18432 }) |chunk_sz| {
        const b = forward_dataflow.computeExecutorScratchBytes(
            cfg,
            .hint8,
            context_window,
            chunk_sz,
            MAX_STEP_TOKENS,
            gdn_hv,
            gdn_hk,
            gdn_dk,
            cfg.shared_expert_intermediate_size,
            cfg.hidden_size,
            cfg.ple_conv_kernel,
            cfg.has_ple,
            16,
        );
        try testing.expect(b > prev_bytes);
        prev_bytes = b;
    }
    const chunk_18k: u32 = 18432;
    var ok_18k = try ctx.createArena(@intCast(prev_bytes));
    defer ok_18k.deinit();
    var pos32: u32 = 0;
    var chunks32: u32 = 0;
    while (pos32 < context_window) {
        const clen: u32 = @min(chunk_18k, context_window - pos32);
        var sp = worst_spec;
        sp.tokens_in_step = clen;
        sp.emit_logits = (pos32 + clen == context_window);
        const used = try forward_dataflow.dryRunVerifyScratch(&ok_18k, sp);
        try testing.expect(used <= prev_bytes);
        pos32 += clen;
        chunks32 += 1;
    }
    try testing.expectEqual(@as(u32, 2), chunks32);

    // 4) Real served fast-weight caps at chunk=18432 + ctx=32768 MUST stay under 2.15 GiB and dry-run cleanly.
    const fast_18k_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(
        cfg,
        .hint8,
        context_window,
        chunk_18k,
        MAX_STEP_TOKENS,
        gdn_hv,
        gdn_hk,
        gdn_dk,
        cfg.shared_expert_intermediate_size,
        cfg.hidden_size,
        cfg.ple_conv_kernel,
        cfg.has_ple,
        16,
        forward_dataflow.FastWeightCaps.all_fast,
    );
    try testing.expect(fast_18k_bytes < 2200 * 1024 * 1024);
    var ok_fast_18k = try ctx.createArena(@intCast(fast_18k_bytes));
    defer ok_fast_18k.deinit();
    var fast_sp = worst_spec;
    fast_sp.tokens_in_step = chunk_18k;
    fast_sp.fast_caps = forward_dataflow.FastWeightCaps.all_fast;
    const fast_used = try forward_dataflow.dryRunVerifyScratch(&ok_fast_18k, fast_sp);
    try testing.expect(fast_used <= fast_18k_bytes);
}

test "metal_executor: real 40-layer Qwen4-35B-A3B-HINT4L arena plan (weights + state + scratch, ctx=32768 chunk=18432, zero disk weights)" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const st = @import("shared/safetensors_manifest.zig");

    const cfg: config.Config = .{
        .vocab_size = 248320,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .max_position_embeddings = 32768,
        .full_attention_interval = 4,
        .rms_norm_eps = 1e-6,
        .hc_count = 4,
        .hc_lowrank = 256,
        .has_ple = true,
        .ple_layer_idx = 1,
        .ple_conv_kernel = 6,
        .ple = .{ .ngram_size = 5, .heads_per_ngram = 4, .ngram_vocab_size_base = 1024, .divisible_by = 512, .split_parts = 1, .seed = 10007 },
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 },
        .hint8 = .{ .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
    };

    // Build an in-memory `CheckpointIndex` matching the exact 40-layer Qwen4-35B-A3B-HINT4L layout.
    var arena_names = std.heap.ArenaAllocator.init(alloc);
    defer arena_names.deinit();
    const na = arena_names.allocator();

    var idx: ckpt.CheckpointIndex = .{
        .allocator = alloc,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .ple_shard_count = 0,
        .skipped_vision_count = 0,
        .has_mtp_tensors = false,
        .has_dflash2_tensors = false,
    };
    defer idx.tensors.deinit(alloc);

    const AddHelper = struct {
        fn put(map: *std.StringHashMapUnmanaged(ckpt.IndexedTensor), a: Allocator, str_a: Allocator, name: []const u8, dtype: []const u8, dims: []const u64) !void {
            const key = try str_a.dupe(u8, name);
            var sh: [8]u64 = @splat(0);
            var elems: u64 = 1;
            for (dims, 0..) |d, i| {
                sh[i] = d;
                elems *= d;
            }
            const elem_b: u64 = if (std.mem.eql(u8, dtype, "F32") or std.mem.eql(u8, dtype, "U32") or std.mem.eql(u8, dtype, "I32"))
                4
            else if (std.mem.eql(u8, dtype, "BF16") or std.mem.eql(u8, dtype, "F16"))
                2
            else if (std.mem.eql(u8, dtype, "U64") or std.mem.eql(u8, dtype, "I64"))
                8
            else
                1;
            const entry: st.TensorEntry = .{
                .name = key,
                .dtype = dtype,
                .shape = sh,
                .ndim = @intCast(dims.len),
                .data_start = 0,
                .data_end = elems * elem_b,
            };
            try map.put(a, key, .{ .shard_index = 0, .file_offset = 0, .entry = entry });
        }
        fn putHint8(map: *std.StringHashMapUnmanaged(ckpt.IndexedTensor), a: Allocator, str_a: Allocator, base: []const u8, n: u64, k: u64) !void {
            const wn = try std.fmt.allocPrint(str_a, "{s}.weight", .{base});
            const sn = try std.fmt.allocPrint(str_a, "{s}.scales", .{base});
            try put(map, a, str_a, wn, "I8", &.{ n, k });
            if (k == 256) {
                try put(map, a, str_a, sn, "F32", &.{n});
            } else {
                try put(map, a, str_a, sn, "F32", &.{ k / 256, n });
            }
        }
        fn putHc(map: *std.StringHashMapUnmanaged(ckpt.IndexedTensor), a: Allocator, str_a: Allocator, base: []const u8, with_inj: bool) !void {
            try put(map, a, str_a, try std.fmt.allocPrint(str_a, "{s}.hc_norm.weight", .{base}), "BF16", &.{ 4, 2048 });
            try putHint8(map, a, str_a, try std.fmt.allocPrint(str_a, "{s}.input_mix_weight_down", .{base}), 256, 8192);
            try putHint8(map, a, str_a, try std.fmt.allocPrint(str_a, "{s}.input_mix_weight_up", .{base}), 8192, 256);
            if (with_inj) {
                try put(map, a, str_a, try std.fmt.allocPrint(str_a, "{s}.block_inject_weight.weight", .{base}), "BF16", &.{ 4, 8192 });
            }
        }
    };

    const pfx = "model.language_model";
    try AddHelper.put(&idx.tensors, alloc, na, pfx ++ ".embed_tokens.weight", "BF16", &.{ 248320, 2048 });
    try AddHelper.putHint8(&idx.tensors, alloc, na, "lm_head", 248320, 2048);
    try AddHelper.putHc(&idx.tensors, alloc, na, pfx ++ ".hyper_connection_mixer", false);

    for (0..cfg.num_hidden_layers) |li| {
        const base = try std.fmt.allocPrint(na, "{s}.layers.{d}", .{ pfx, li });
        try AddHelper.putHc(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.attn_hyper_connection", .{base}), true);
        try AddHelper.putHc(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp_hyper_connection", .{base}), true);
        if (cfg.isFullAttnLayer(@intCast(li))) {
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.self_attn.q_norm.weight", .{base}), "BF16", &.{256});
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.self_attn.k_norm.weight", .{base}), "BF16", &.{256});
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.self_attn.indexer.q_layernorm.weight", .{base}), "BF16", &.{128});
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.self_attn.indexer.k_layernorm.weight", .{base}), "BF16", &.{128});
            try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.self_attn.q_proj", .{base}), 8192, 2048);
            try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.self_attn.k_proj", .{base}), 512, 2048);
            try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.self_attn.v_proj", .{base}), 512, 2048);
            try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.self_attn.o_proj", .{base}), 2048, 4096);
            try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.self_attn.indexer.index_qk_proj", .{base}), 640, 2048);
        } else {
            try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.linear_attn.in_proj_qkv", .{base}), 8192, 2048);
            try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.linear_attn.in_proj_z", .{base}), 4096, 2048);
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.linear_attn.in_proj_a.weight", .{base}), "BF16", &.{ 32, 2048 });
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.linear_attn.in_proj_b.weight", .{base}), "BF16", &.{ 32, 2048 });
            try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.linear_attn.out_proj", .{base}), 2048, 4096);
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.linear_attn.conv1d.weight", .{base}), "BF16", &.{ 8192, 1, 4 });
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.linear_attn.A_log", .{base}), "F32", &.{32});
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.linear_attn.dt_bias", .{base}), "BF16", &.{32});
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.linear_attn.norm.weight", .{base}), "BF16", &.{128});
        }
        try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.gate.weight", .{base}), "BF16", &.{ 256, 2048 });
        try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.experts.gate_up_proj.weight", .{base}), "U8", &.{ 256, 1024, 1024 });
        try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.experts.gate_up_proj.mscales", .{base}), "U64", &.{ 256, 1024, 8 });
        try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.experts.gate_up_proj.scales", .{base}), "F32", &.{ 256, 1024, 8 });
        try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.experts.down_proj.weight", .{base}), "U8", &.{ 256, 2048, 256 });
        try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.experts.down_proj.mscales", .{base}), "U64", &.{ 256, 2048, 2 });
        try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.experts.down_proj.scales", .{base}), "F32", &.{ 256, 2048, 2 });
        try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.shared_expert.gate_proj", .{base}), 512, 2048);
        try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.shared_expert.up_proj", .{base}), 512, 2048);
        try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.shared_expert.down_proj", .{base}), 2048, 512);
        try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.mlp.shared_expert_gate.weight", .{base}), "BF16", &.{ 1, 2048 });
        if (li == 1) {
            try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.ple.key_proj", .{base}), 8192, 2048);
            try AddHelper.putHint8(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.ple.value_proj", .{base}), 2048, 2048);
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.ple.norm_key.weight", .{base}), "BF16", &.{ 4, 2048 });
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.ple.norm_query.weight", .{base}), "BF16", &.{ 4, 2048 });
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.ple.norm_conv.weight", .{base}), "BF16", &.{ 4, 2048 });
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.ple.conv1d.weight", .{base}), "BF16", &.{ 8192, 1, 6 });
        }
    }

    // 1. Weights arena plan: with zero-copy joined HINT8 `w_q` views (`in_proj_qkvz` -720MiB,
    //    `joined_qkvi` -192.5MiB, `shared_gate_up` -80MiB, `ple.joined_kv` -20MiB = -1,012.5MiB),
    //    derived overhead is ~740 MiB (`moe_enb 480MiB + hc_jhs 173MiB + router/scales ~88MiB`)
    //    plus ~152 MiB for load-time Q2-G64 LM-head (`lm_head_q2`) when enabled.
    const raw_bytes = idx.totalTensorBytes();
    const planned_w = try model_weights.planWeightsArenaBytes(alloc, &idx, cfg, .hint8);
    const q2_extra: u64 = if (model_weights.q2LmHeadEnabled()) 152 * 1024 * 1024 else 0;
    try testing.expect(planned_w > raw_bytes + 600 * 1024 * 1024 + q2_extra);
    try testing.expect(planned_w < raw_bytes + 850 * 1024 * 1024 + q2_extra + 16 * 1024 * 1024);

    // 2. State arena plan for real ctx=32768, chunk=18432, max_concurrent=1:
    //    verify exact byte-for-byte match against real `qs.Arena` allocation.
    const budget = kv_cache.estimateSlotBudget(cfg, 32768);
    const state_spec: SlotStateSpec = .{
        .max_concurrent = 1,
        .gdn_layers = budget.gdn_layers,
        .full_attn_layers = budget.full_attn_layers,
        .use_gdn_pingpong = true,
        .gdn_state_f32 = cfg.gdn_state_f32,
        .gdn_hv = 32,
        .gdn_dk = 128,
        .conv_hist = 3,
        .gdn_qkv_dim = 8192,
        .num_key_value_heads = cfg.num_key_value_heads,
        .kv_cap = 32768,
        .head_dim = cfg.head_dim,
        .qsa_pool_blocks = 8192,
        .qsa_hd = 128,
        .qsa_blk_sz = 4,
        .has_ple_layer = true,
        .ple_state_len = 25,
        .ple_c_tot = 8192,
        .vocab_size = cfg.vocab_size,
    };
    const planned_st = try planStateArenaBytes(alloc, state_spec);
    try testing.expect(planned_st > 700 * 1024 * 1024);

    // 3. Scratch arena plan for real ctx=32768, chunk=18432 (prefill + verify + decode):
    //    Verify Arm B transient HINT4L unpack (512 MiB gu + 256 MiB dn inside PHASE_MOE) adds 0 bytes!
    const planned_sc = forward_dataflow.computeExecutorScratchBytesWithCaps(cfg, .hint8, 32768, 18432, MAX_STEP_TOKENS, 32, 16, 128, 512, 2048, 6, true, 16, forward_dataflow.FastWeightCaps.all_fast);
    var arm_b_caps = forward_dataflow.FastWeightCaps.all_fast;
    arm_b_caps.transient_hint4l_unpack = true;
    const planned_sc_b = forward_dataflow.computeExecutorScratchBytesWithCaps(cfg, .hint8, 32768, 18432, MAX_STEP_TOKENS, 32, 16, 128, 512, 2048, 6, true, 16, arm_b_caps);
    try testing.expect(planned_sc > 0);
    try testing.expect(planned_sc < 2200 * 1024 * 1024);
    try testing.expectEqual(planned_sc, planned_sc_b);

    // Live Metal exact-byte lockstep check on `state_arena` (allocates exact `alignUp(planned_st, 4096)` with 0 slack!).
    if (qs.Context.init(alloc)) |ctx_val| {
        var ctx = ctx_val;
        defer ctx.deinit();
        var st_arena = try ctx.createArena(@intCast(alignUp(planned_st, 4096)));
        defer st_arena.deinit();
        var sink: StateArenaSink = .{ .load = &st_arena };
        const slots = try buildSlotStatesWithSink(alloc, &sink, state_spec);
        defer {
            for (slots) |sl| {
                alloc.free(sl.gdn_states);
                alloc.free(sl.gdn_conv_states);
                if (sl.gdn_states_alt) |a| alloc.free(a);
                if (sl.gdn_conv_states_alt) |a| alloc.free(a);
                alloc.free(sl.kv_k_caches);
                alloc.free(sl.kv_v_caches);
                alloc.free(sl.qsa_k_pools);
                alloc.free(sl.qsa_k_raw_tails);
                alloc.free(sl.qsa_k_tail_lens);
                alloc.free(sl.qsa_nb_cached);
            }
            alloc.free(slots);
        }
        try testing.expectEqual(planned_st, @as(u64, st_arena.offset));

        // Verify Arm B+ M<512 no-unpack gate (M=67, M=511) AND M>=512 non-aliasing HC_MLP overlap (M=512, M=18432).
        var sc_arena = try ctx.createArena(@intCast(planned_sc_b));
        defer sc_arena.deinit();
        for ([_]u32{ 67, 511, 512, 18432 }) |test_m| {
            try sc_arena.reset();
            const sp = forward_dataflow.buildScratchBufferPlan(.{
                .cfg = cfg,
                .active_route = .hint8,
                .regime = .prefill,
                .tokens_in_step = test_m,
                .qsa_nb = 8192,
                .gdn_hv = 32,
                .gdn_hk = 16,
                .gdn_dk = 128,
                .sh_inter = 512,
                .ple_emb_dim = 2048,
                .ple_k_size = 6,
                .has_ple = true,
                .ple_n_heads = 16,
                .ple_ngram_size = 6,
                .emit_logits = true,
                .fast_caps = arm_b_caps,
            });
            const sc = try sp.allocTensors(&sc_arena);
            if (test_m < forward_dataflow.HINT4L_UNPACK_MIN_M) {
                try testing.expect(sc.moe_h4l_gu_i8 == null);
                try testing.expect(sc.moe_h4l_dn_i8 == null);
                try testing.expect(sc.coop_tiles == null);
                try testing.expect(sc.moe_y1 != null);
            } else {
                try testing.expect(sc.moe_h4l_gu_i8 != null);
                try testing.expect(sc.moe_h4l_dn_i8 != null);
                try testing.expect(sc.moe_h4l_gu_i8.?.byteOffset() >= sc.hc_phase_end);
            }
        }
    } else |_| {}

    std.debug.print(
        "[qwen4 real-35B-40L arena plan ctx=32768 chunk=18432] PASS raw_w={d:.1}MiB planned_w={d:.1}MiB extra={d:.1}MiB state={d:.1}MiB scratch={d:.1}MiB\n",
        .{
            @as(f64, @floatFromInt(raw_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(planned_w)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(planned_w - raw_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(planned_st)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(planned_sc)) / (1024.0 * 1024.0),
        },
    );
}

test "metal_executor: arena residency audit proves empty pre-wire, full wire, and graceful limit refusal" {
    const testing = std.testing;
    var ctx = qs.Context.init(testing.allocator) catch return;
    defer ctx.deinit();
    if (!ctx.holdContext().hasOwnerResidency()) return;

    var a1 = try ctx.createArena(64 * 1024);
    defer a1.deinit();
    var a2 = try ctx.createArena(64 * 1024);
    defer a2.deinit();

    const arenas = [_]*const qs.Arena{ &a1, &a2 };
    const before = inspectArenaResidency(&ctx, &arenas);
    try testing.expectEqual(@as(usize, 0), before.wired_count);
    try testing.expectEqual(@as(usize, 2), before.total_count);
    try testing.expectEqual(@as(usize, 0), before.rset_slots);
    try testing.expectEqual(@as(u64, 0), before.wired_bytes);
    try testing.expectEqualStrings("unwired", before.statusTag());

    try testing.expect(a1.buf.wire());
    const partial = inspectArenaResidency(&ctx, &arenas);
    try testing.expectEqual(@as(usize, 1), partial.wired_count);
    try testing.expectEqual(@as(usize, 1), partial.rset_slots);
    try testing.expectEqual(@as(u64, a1.capacity()), partial.wired_bytes);
    try testing.expectEqualStrings("partial_limit_refused", partial.statusTag());

    try testing.expect(a2.buf.wire());
    const after = inspectArenaResidency(&ctx, &arenas);
    try testing.expectEqual(@as(usize, 2), after.wired_count);
    try testing.expectEqual(@as(usize, 2), after.rset_slots);
    try testing.expectEqual(@as(u64, a1.capacity() + a2.capacity()), after.wired_bytes);
    try testing.expectEqualStrings("all_wired", after.statusTag());
}

test "metal_executor: rewindSlotState(new_len=0) performs full reset including GDN states, buf idx, and DFlash2 ring" {
    const testing = std.testing;
    var logits_storage = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var logits_t = try qs.Tensor.initContiguous(
        @ptrCast(&logits_storage),
        0,
        @ptrCast(&logits_storage),
        &.{4},
        .float32,
    );
    var gdn_rec_storage = [_]f32{ 1.25, -2.5, 3.75, -4.0 };
    var gdn_rec_raw = try qs.Tensor.initContiguous(
        @ptrCast(&gdn_rec_storage),
        0,
        @ptrCast(&gdn_rec_storage),
        &.{ 1, 1, 2, 2 },
        .float32,
    );
    var gdn_states = [_]quickweights.GdnStateDvDk{.{
        .raw = gdn_rec_raw,
    }};
    var gdn_conv_storage = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080 };
    var gdn_conv_states = [_]qs.Tensor{try qs.Tensor.initContiguous(
        @ptrCast(&gdn_conv_storage),
        0,
        @ptrCast(&gdn_conv_storage),
        &.{ 1, 2, 2 },
        .bfloat16,
    )};
    var qsa_nb = [_]u32{512};
    var qsa_tl = [_]u32{3};
    var slots = [_]forward_dataflow.SlotDataflowState{.{
        .gdn_states = &gdn_states,
        .gdn_conv_states = &gdn_conv_states,
        .gdn_buf_idx = 1,
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .qsa_k_raw_tails = &.{},
        .qsa_k_tail_lens = &qsa_tl,
        .qsa_nb_cached = &qsa_nb,
        .ple_conv_state = null,
        .ple_conv_valid = true,
        .ple_prev_toks = .{ 11, 22, 33, 44, 0, 0, 0, 0 },
        .ple_prev_valid = true,
        .kv_pos = 2051,
        .dirty = true,
        .logits_f32 = logits_t,
    }};
    var df2_slots = [_]drafter_dflash2.DFlash2SlotState{.{
        .ring_cap = 2048,
        .sliding_window = 2048,
        .head = 7,
        .ctx_len = 512,
        .base_pos = 1539,
        .pending_append_rows = 12,
        .pending_append_first_pos = 2051,
    }};
    var exec: MetalExecutor = undefined;
    exec.cfg = std.mem.zeroes(config.Config);
    exec.cfg.qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 };
    exec.slot_states = &slots;
    exec.dflash2_slots = &df2_slots;

    exec.rewindSlotState(0, 0);

    try testing.expectEqual(@as(u32, 0), slots[0].kv_pos);
    try testing.expect(!slots[0].dirty);
    try testing.expectEqual(@as(u1, 0), slots[0].gdn_buf_idx);
    for (gdn_rec_storage) |v| try testing.expectEqual(@as(f32, 0.0), v);
    for (gdn_conv_storage) |v| try testing.expectEqual(@as(u16, 0), v);
    try testing.expectEqual(@as(u32, 0), qsa_nb[0]);
    try testing.expectEqual(@as(u32, 0), qsa_tl[0]);
    try testing.expect(!slots[0].ple_conv_valid);
    try testing.expect(!slots[0].ple_prev_valid);
    try testing.expectEqual(@as(f32, 0.0), logits_storage[0]);
    try testing.expectEqual(@as(u32, 0), df2_slots[0].head);
    try testing.expectEqual(@as(u32, 0), df2_slots[0].ctx_len);
    try testing.expectEqual(@as(u32, 0), df2_slots[0].base_pos);
    try testing.expectEqual(@as(u32, 0), df2_slots[0].pending_append_rows);
    _ = &logits_t;
    _ = &gdn_rec_raw;
}

test "metal_executor: errdefer enc.end() closes encoder before cb.release() on encode error (#68 item 2)" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const Trace = struct {
        var dev_tok: u8 = 1;
        var stream_tok: u8 = 2;
        var cmd_tok: u8 = 3;
        var enc_tok: u8 = 4;
        var events: [8]u8 = @splat(0);
        var event_len: usize = 0;

        fn push(ev: u8) void {
            if (event_len < events.len) {
                events[event_len] = ev;
                event_len += 1;
            }
        }
        fn deviceInitDefault(_: qs.backend.BackendConfig, out_info: *qs.DeviceInfo) qs.Error!*anyopaque {
            out_info.* = .{};
            return @ptrCast(&dev_tok);
        }
        fn noop1(_: *anyopaque) void {}
        fn noop2(_: *anyopaque, _: *anyopaque) void {}
        fn archName(_: *anyopaque, _: []u8) []const u8 {
            return "mock";
        }
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&stream_tok);
        }
        fn bufferAlloc(_: *anyopaque, _: usize, _: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            return qs.Error.BufferAllocFailed;
        }
        fn bufferWrapHostNoCopy(_: *anyopaque, ptr: *anyopaque, _: usize) qs.Error!*anyopaque {
            return ptr;
        }
        fn bufferRetain(buf: *anyopaque) ?*anyopaque {
            return buf;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kernelCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn kernelCompileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, _: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn eventCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&dev_tok);
        }
        fn eventValue(_: *anyopaque) u64 {
            return 0;
        }
        fn eventSignalCpu(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            push('B');
            return @ptrCast(&cmd_tok);
        }
        fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            push('E');
            return @ptrCast(&enc_tok);
        }
        fn encEnd(_: *anyopaque) void {
            push('e');
        }
        fn cmdRelease(_: *anyopaque) void {
            push('R');
        }
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBuffers(_: *anyopaque, _: [*]const *anyopaque, _: [*]const usize, _: u32, _: u32) qs.Error!void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
        fn encLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn cmdAddCompletedHandler(_: *anyopaque, fn_ptr: qs.backend.CmdCompletedFn, ctx_ptr: ?*anyopaque) qs.Error!void {
            fn_ptr(ctx_ptr, 0);
        }
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {}
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            return qs.Error.CommandBufferCommitFailed;
        }
        fn lastError() []const u8 {
            return "trace mock";
        }
    };

    var vt: qs.backend.VTable = undefined;
    vt.kind = .metal;
    vt.deviceInitDefault = Trace.deviceInitDefault;
    vt.deviceRelease = Trace.noop1;
    vt.deviceArchName = Trace.archName;
    vt.streamCreate = Trace.streamCreate;
    vt.streamRelease = Trace.noop1;
    vt.residencyAdd = null;
    vt.residencyRemove = null;
    vt.residencyCommit = null;
    vt.bufferAlloc = Trace.bufferAlloc;
    vt.bufferWrapHostNoCopy = Trace.bufferWrapHostNoCopy;
    vt.bufferRetain = Trace.bufferRetain;
    vt.bufferRelease = Trace.noop1;
    vt.copyH2D = Trace.copyH2D;
    vt.copyD2H = Trace.copyD2H;
    vt.kernelCompile = Trace.kernelCompile;
    vt.kernelCompileFc = Trace.kernelCompileFc;
    if (@hasField(qs.backend.VTable, "kernelRegisterPrecompiled")) vt.kernelRegisterPrecompiled = null;
    if (@hasField(qs.backend.VTable, "kernelRuntimeCompileEntry")) vt.kernelRuntimeCompileEntry = null;
    vt.kernelRelease = Trace.noop1;
    vt.eventCreate = Trace.eventCreate;
    vt.eventRelease = Trace.noop1;
    vt.eventValue = Trace.eventValue;
    vt.eventSignalCpu = Trace.eventSignalCpu;
    vt.cmdBegin = Trace.cmdBegin;
    vt.cmdWaitEvent = Trace.cmdEv;
    vt.cmdSignalEvent = Trace.cmdEv;
    vt.cmdBeginCompute = Trace.cmdBeginCompute;
    vt.cmdBeginComputeConcurrent = Trace.cmdBeginCompute;
    vt.encSetKernel = Trace.noop2;
    vt.encSetBuffer = Trace.encSetBuffer;
    vt.encSetBuffers = Trace.encSetBuffers;
    vt.encReplayBatch = null;
    vt.encSetBytes = Trace.encSetBytes;
    vt.encSetSharedMem = Trace.encSetSharedMem;
    vt.encBarrier = Trace.noop1;
    vt.encLaunchBlocks = Trace.encLaunch;
    vt.encLaunchThreads = Trace.encLaunch;
    vt.encEnd = Trace.encEnd;
    vt.cmdAddCompletedHandler = Trace.cmdAddCompletedHandler;
    vt.cmdCommitAsync = Trace.cmdCommitAsync;
    vt.cmdWait = Trace.cmdWait;
    vt.cmdCommitAndWait = Trace.cmdWait;
    vt.cmdRelease = Trace.cmdRelease;
    vt.lastError = Trace.lastError;

    var info: qs.DeviceInfo = .{};
    const dev_raw = try vt.deviceInitDefault(.{}, &info);
    var facts: qs.DeviceFacts = .{
        .join_key_buf = @splat(0),
        .join_key_len = 0,
        .profile = .{},
        .ledger = qs.MemoryLedger.init(64 * 1024 * 1024),
        .is_test = true,
    };
    defer facts.ledger.deinit();
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = dev_raw,
        .info = info,
        .env = try qs.config.snapshot(),
        .facts = &facts,
    };
    const stream = try dev.createStream();
    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, stream);
    defer ctx.deinit();

    const runFailingEncode = struct {
        fn f(c: *qs.Context, fail_during_encode: bool) qs.Error!void {
            var cb = try c.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            errdefer enc.end();
            if (fail_during_encode) return qs.Error.InvalidShape;
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.f;

    // Failure while encoder is open -> encEnd ('e') must run BEFORE cmdRelease ('R').
    Trace.event_len = 0;
    try testing.expectError(qs.Error.InvalidShape, runFailingEncode(&ctx, true));
    try testing.expectEqualStrings("BEeR", Trace.events[0..Trace.event_len]);

    // Failure at commitAndWait AFTER enc.end() -> encEnd ('e') runs exactly once (idempotent).
    Trace.event_len = 0;
    try testing.expectError(qs.Error.CommandBufferCommitFailed, runFailingEncode(&ctx, false));
    try testing.expectEqualStrings("BEe", Trace.events[0..Trace.event_len]);
}

test "metal_executor: finalizeCommitSlotCursors keeps GPU slot state unchanged on NonFiniteLogits (#68 item 4)" {
    const testing = std.testing;
    var logits_storage: [4]f32 = @splat(0.0);
    const logits_t = try qs.Tensor.initContiguous(null, 0, @ptrCast(&logits_storage), &.{ 1, 4 }, .float32);
    var qsa_nb = [_]u32{10};
    var qsa_tl = [_]u32{2};
    var vc: spec_decode.VerifyCaptureState = .{
        .active_kv_pos = 42,
        .active_len = 4,
    };
    var sl: forward_dataflow.SlotDataflowState = .{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .gdn_buf_idx = 0,
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .qsa_k_raw_tails = &.{},
        .qsa_k_tail_lens = &qsa_tl,
        .qsa_nb_cached = &qsa_nb,
        .ple_conv_state = null,
        .ple_conv_valid = false,
        .ple_prev_toks = @splat(0),
        .ple_prev_valid = false,
        .kv_pos = 42,
        .dirty = false,
        .logits_f32 = logits_t,
    };
    var df2_slot: drafter_dflash2.DFlash2SlotState = .{
        .ring_cap = 16,
        .sliding_window = 16,
        .head = 0,
        .ctx_len = 4,
        .base_pos = 38,
    };
    const df2_plan = try df2_slot.planAppend(3);
    const pending_nb = [_]u32{11};
    const pending_tl = [_]u32{1};

    // Non-finite draft: must fail closed BEFORE advancing any cursor, clear vc.active_len, and set sl.dirty.
    try testing.expectError(
        error.NonFiniteLogits,
        MetalExecutor.finalizeCommitSlotCursors(&sl, &vc, &df2_slot, df2_plan, 42, 3, 1, &pending_nb, &pending_tl, true, null, &.{ 1, 2, 3 }, true),
    );
    try testing.expectEqual(@as(u32, 42), sl.kv_pos);
    try testing.expectEqual(@as(u1, 0), sl.gdn_buf_idx);
    try testing.expectEqual(@as(u32, 10), qsa_nb[0]);
    try testing.expectEqual(@as(u32, 2), qsa_tl[0]);
    try testing.expect(!sl.ple_conv_valid);
    try testing.expectEqual(@as(u32, 4), df2_slot.ctx_len);
    try testing.expectEqual(@as(u32, 0), vc.active_len);
    try testing.expect(sl.dirty);

    // Finite draft: advances all cursors atomically.
    vc.active_len = 4;
    try MetalExecutor.finalizeCommitSlotCursors(&sl, &vc, &df2_slot, df2_plan, 42, 3, 1, &pending_nb, &pending_tl, true, null, &.{ 1, 2, 3 }, false);
    try testing.expectEqual(@as(u32, 45), sl.kv_pos);
    try testing.expectEqual(@as(u1, 1), sl.gdn_buf_idx);
    try testing.expectEqual(@as(u32, 11), qsa_nb[0]);
    try testing.expectEqual(@as(u32, 1), qsa_tl[0]);
    try testing.expect(sl.ple_conv_valid);
    try testing.expectEqual(@as(u32, 7), df2_slot.ctx_len);
    try testing.expectEqual(@as(u32, 0), vc.active_len);
}

test "metal_executor: resetSlotState restores dflash2_tap_enabled even when clean at kv_pos=0 (#68 item 7b)" {
    const testing = std.testing;
    var logits_storage: [4]f32 = @splat(0.0);
    const logits_t = try qs.Tensor.initContiguous(null, 0, @ptrCast(&logits_storage), &.{ 1, 4 }, .float32);
    var slots = [_]forward_dataflow.SlotDataflowState{.{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .gdn_buf_idx = 0,
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .qsa_k_raw_tails = &.{},
        .qsa_k_tail_lens = &.{},
        .qsa_nb_cached = &.{},
        .ple_conv_state = null,
        .ple_conv_valid = false,
        .ple_prev_toks = @splat(0),
        .ple_prev_valid = false,
        .dflash2_tap_enabled = false,
        .kv_pos = 0,
        .dirty = false,
        .logits_f32 = logits_t,
    }};
    var exec: MetalExecutor = undefined;
    exec.slot_states = &slots;
    exec.dflash2_slots = &.{};

    exec.resetSlotState(0);
    try testing.expect(slots[0].dflash2_tap_enabled);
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
    const linear_dispatch = @import("shared/linear_dispatch.zig");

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

        // QsaDecodeParts (ratio=4, kb=512)
        const qsa_plan = try turbonax_qsa.QsaDecodeSplitPlan.init(512, 512, 4);
        const qsa_q = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const qsa_k = try arena.allocTensor(&.{ 1, 2, 512, 256 }, .bfloat16);
        const qsa_v = try arena.allocTensor(&.{ 1, 2, 512, 256 }, .bfloat16);
        const qsa_bl = try arena.allocTensor(&.{ 1, 2, 1 }, .int32);
        const qsa_pa_rt = try arena.allocTensor(&.{ 16, @intCast(qsa_plan.n_splits), 256 }, .float32);
        const qsa_ml_rt = try arena.allocTensor(&.{ 16, @intCast(qsa_plan.n_splits), 2 }, .float32);
        const qsa_pa_fc = try arena.allocTensor(&.{ 16, @intCast(qsa_plan.n_splits), 256 }, .float32);
        const qsa_ml_fc = try arena.allocTensor(&.{ 16, @intCast(qsa_plan.n_splits), 2 }, .float32);
        fill.bfSlice(&seed, qsa_q);
        fill.bfSlice(&seed, qsa_k);
        fill.bfSlice(&seed, qsa_v);
        @memset(qsa_bl.hostSlice(i32).?, 0);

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
