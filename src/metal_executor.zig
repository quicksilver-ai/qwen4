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
const qs_ops = @import("quickgroup_ops_host");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_hc = @import("turbonax_hc");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_dflash2 = @import("turbonax_dflash2");
const turbonax_quant = @import("turbonax_quant");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const qwen4_model = @import("qwen4_model");

const config = @import("config.zig");
const route = @import("route.zig");
const kv_cache = @import("kv_cache.zig");
const memory_plan = @import("memory_plan.zig");
const ckpt = @import("shared/checkpoint_loader.zig");
const pack_fs = @import("shared/pack_fs.zig");
const gpu_device = @import("shared/gpu_device.zig");
const mw = @import("shared/metal_weights.zig");
const model_weights = @import("shared/model_weights.zig");
const served_model = @import("shared/served_model.zig");
const forward_plan = @import("routes/forward_plan.zig");
const forward_dataflow = @import("routes/forward_dataflow.zig");
const gpu_step = @import("routes/gpu_step.zig");
const telemetry_mod = @import("shared/call_telemetry.zig");
const ple_hash = @import("shared/ple_hash.zig");
const ple_storage = @import("shared/ple_storage.zig");
const load_policy = @import("shared/load_policy.zig");
const quickweights = @import("shared/quickweights.zig");
const spec_tree = @import("shared/spec_tree.zig");
const spec_decode = @import("shared/spec_decode.zig");
const group_drafts = @import("shared/group_drafts.zig");
const step_kernels = @import("shared/step_kernels.zig");
const draft_options = @import("shared/draft_options.zig");
const step_forms = @import("shared/step_forms.zig");
const step_lists = @import("shared/step_lists.zig");
const round_costs = @import("shared/round_costs.zig");
const drafter_mtp = @import("shared/drafter_mtp.zig");
const linear_dispatch = @import("shared/linear_dispatch.zig");
const drafter_dflash2 = @import("shared/drafter_dflash2.zig");
const fc_dispatch = @import("shared/fc_dispatch.zig");
const gpu_token_ids = @import("shared/gpu_token_ids.zig");
const served_capture = @import("shared/served_capture.zig");
const turn_state = @import("turn_state.zig");
const TurnState = turn_state.TurnState;
const pool_blocks = @import("pool_blocks.zig");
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
/// GDN norm-gate rot/bf16, HC L2 u2v, and QSA decode parts), deduplicating dynamically by unique
/// weight shapes so served steps hit prewarmed PSOs with `late_fc_specializations == 0` and
/// `rt_jit == 0`.
pub fn warmModelFixedFcPipelines(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    cfg: config.Config,
    weights: *const model_weights.LoadedQwen4Weights,
    dflash2_opt: ?*const drafter_dflash2.DFlash2Weights,
) ExecutorError!usize {
    const max_group_rows = step_kernels.BatchGroupPolicy.configuredGroupRowsChecked(.hint8) catch
        step_kernels.BatchGroupPolicy.defaultGroupRows(.hint8);
    return warmModelFixedFcPipelinesForGroupRows(
        dev,
        pcache,
        cfg,
        weights,
        dflash2_opt,
        false,
        false,
        max_group_rows,
        step_kernels.MoeServingPolicy.HINT8_UNIFIED_MAX_M,
    );
}

fn warmModelFixedFcPipelinesForGroupRows(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    cfg: config.Config,
    weights: *const model_weights.LoadedQwen4Weights,
    dflash2_opt: ?*const drafter_dflash2.DFlash2Weights,
    warm_group_q2_bf16: bool,
    warm_group_gdn_quant: bool,
    max_group_rows: u32,
    hint8_unified_max_m: u32,
) ExecutorError!usize {
    if (dev.vt.kind != .metal) return 0;
    const before = pcache.count();

    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const alloc = arena_state.allocator();

    const ShapeNk = struct { n: u32, k: u32 };
    const Group4Key = struct { k: u32, n0: u32, n1: u32, n2: u32, n3: u32 };
    const Hint8MoeKey = struct { e: u32, n: u32, k: u32, h: u32, i: u32, topk: u32 };
    const Q4MoeKey = struct { e: u32, h: u32, i: u32, topk: u32 };
    const UnifiedMoeKey = struct { pack: turbonax_nax_int8.MoeUnifiedPack, spec: turbonax_nax_int8.MoeUnifiedPrewarmSpec };
    const GdnBf16Key = struct { hv: u32, dk: u32 };
    const HintV2ShapeKey = struct { fmt: turbonax_nax_int8.HintPromptFormat, n: u32, k: u32 };

    const ScanState = struct {
        alloc: Allocator,
        hint8_unified_max_m: u32 = step_kernels.MoeServingPolicy.HINT8_UNIFIED_MAX_M,
        h8_shapes: std.ArrayListUnmanaged(ShapeNk) = .empty,
        hv2_shapes: std.ArrayListUnmanaged(HintV2ShapeKey) = .empty,
        q8_shapes: std.ArrayListUnmanaged(ShapeNk) = .empty,
        q8_m1_shapes: std.ArrayListUnmanaged(ShapeNk) = .empty,
        g4_shapes: std.ArrayListUnmanaged(Group4Key) = .empty,
        q4_shapes: std.ArrayListUnmanaged(ShapeNk) = .empty,
        h8_rot_ks: std.ArrayListUnmanaged(u32) = .empty,
        quant_b256_ks: std.ArrayListUnmanaged(u32) = .empty,
        hint8_moe_shapes: std.ArrayListUnmanaged(Hint8MoeKey) = .empty,
        q4_moe_shapes: std.ArrayListUnmanaged(Q4MoeKey) = .empty,
        unified_moe_shapes: std.ArrayListUnmanaged(UnifiedMoeKey) = .empty,
        gdn_bf16_shapes: std.ArrayListUnmanaged(GdnBf16Key) = .empty,
        has_any_hint8: bool = false,
        hint_prompt_seen: std.EnumArray(turbonax_nax_int8.HintPromptFormat, bool) = .initFill(false),
        hint_trunk_unpack_seen: std.EnumArray(turbonax_nax_int8.HintPromptFormat, bool) = .initFill(false),
        hc_hintv2_seen: std.EnumArray(turbonax_hc.HcQuant, bool) = .initFill(false),
        has_gdn_d1d_joined: bool = false,
        has_gdn_in_inline_rot: bool = false,
        gdn_in_rot_first_seen: std.EnumArray(turbonax_nax_int8.HintPromptFormat, bool) = .initFill(false),
        has_gdn_norm_gate_rot: bool = false,
        has_hc_l2_u2v: bool = false,
        has_hc_hint8: bool = false,
        has_hc_unified_q8g64: bool = false,
        has_full_attn: bool = false,
        has_full_attn_oq4e: bool = false,
        has_full_attn_hint_joined: bool = false,
        has_full_attn_hint_standalone: bool = false,

        fn addU32(self: *@This(), list: *std.ArrayListUnmanaged(u32), v: u32) ExecutorError!void {
            if (v < 256 or (v % 256) != 0) return;
            for (list.items) |x| if (x == v) return;
            list.append(self.alloc, v) catch return error.OutOfMemory;
        }

        fn addH8(self: *@This(), lin: model_weights.LinearTensor) ExecutorError!void {
            if (lin != .hint8) return;
            self.has_any_hint8 = true;
            const n_i = lin.hint8.w_q.shape[0];
            const k_i = lin.hint8.w_q.shape[1];
            if (n_i <= 0 or k_i <= 0) return;
            const n: u32 = @intCast(n_i);
            const k: u32 = @intCast(k_i);
            if (!turbonax_quant.hint8_rot.Domain.acceptsK(k)) {
                try self.addU32(&self.h8_rot_ks, k);
            }
            try self.addU32(&self.quant_b256_ks, k);
            if (n > turbonax_nax_int8.dispatch.MAX_SERVED_NSG4_N or
                k > turbonax_nax_int8.dispatch.MAX_GEMV_K or
                (k % turbonax_nax_int8.dispatch.ALIGN_GEMV_K) != 0) return;
            for (self.h8_shapes.items) |s| if (s.n == n and s.k == k) return;
            self.h8_shapes.append(self.alloc, .{ .n = n, .k = k }) catch return error.OutOfMemory;
        }

        fn addHintV2(self: *@This(), lin: model_weights.LinearTensor) ExecutorError!void {
            if (lin != .hint_v2) return;
            const hv2 = lin.hint_v2;
            const pfmt = linear_dispatch.hintTrunkFormat(hv2.format) orelse return;
            self.has_any_hint8 = true;
            self.hint_trunk_unpack_seen.set(pfmt, true);
            const n_i = hv2.w_q.shape[0];
            const k_i = hv2.w_s.shape[0] * 256;
            if (n_i <= 0 or k_i <= 0) return;
            const n: u32 = @intCast(n_i);
            const k: u32 = @intCast(k_i);
            if (!turbonax_quant.hint8_rot.Domain.acceptsK(k)) {
                try self.addU32(&self.h8_rot_ks, k);
            }
            try self.addU32(&self.quant_b256_ks, k);
            if (n > turbonax_nax_int8.dispatch.MAX_SERVED_NSG4_N or
                k > turbonax_nax_int8.dispatch.MAX_GEMV_K or
                (k % turbonax_nax_int8.dispatch.ALIGN_GEMV_K) != 0) return;
            for (self.hv2_shapes.items) |s| if (s.fmt == pfmt and s.n == n and s.k == k) return;
            self.hv2_shapes.append(self.alloc, .{ .fmt = pfmt, .n = n, .k = k }) catch return error.OutOfMemory;
        }

        fn addQ4(self: *@This(), lin: model_weights.LinearTensor) ExecutorError!void {
            if (lin != .q4_g64) return;
            const q4 = lin.q4_g64;
            const n_i = q4.w_q.shape[0];
            const k_pack = q4.w_q.shape[1];
            if (n_i <= 0 or k_pack <= 0) return;
            const n: u32 = @intCast(n_i);
            const k: u32 = @intCast(@as(u64, @intCast(k_pack)) * 8);
            if (k < 64 or (k % 64) != 0) return;
            for (self.q4_shapes.items) |s| if (s.n == n and s.k == k) return;
            self.q4_shapes.append(self.alloc, .{ .n = n, .k = k }) catch return error.OutOfMemory;
        }

        fn addLinear(self: *@This(), lin: model_weights.LinearTensor) ExecutorError!void {
            try self.addH8(lin);
            try self.addHintV2(lin);
            try self.addQ4(lin);
        }

        fn addQ8(self: *@This(), lin: model_weights.LinearTensor) ExecutorError!void {
            if (lin != .affine) return;
            const af = lin.affine;
            if (af.bits != 8 or af.group_size != 64) return;
            const n_i = af.w_q.shape[0];
            const k_pack = af.w_q.shape[1];
            if (n_i <= 0 or k_pack <= 0) return;
            const n: u32 = @intCast(n_i);
            const k: u32 = @intCast(@as(u64, @intCast(k_pack)) * 4);
            if ((k % 256) != 0) return;
            for (self.q8_shapes.items) |s| if (s.n == n and s.k == k) return;
            self.q8_shapes.append(self.alloc, .{ .n = n, .k = k }) catch return error.OutOfMemory;
        }

        fn addQ8M1(self: *@This(), lin: model_weights.LinearTensor) ExecutorError!void {
            if (lin != .affine) return;
            const af = lin.affine;
            if (af.bits != 8 or af.group_size != 64) return;
            const n_i = af.w_q.shape[0];
            const k_pack = af.w_q.shape[1];
            if (n_i <= 0 or k_pack <= 0) return;
            const n: u32 = @intCast(n_i);
            const k: u32 = @intCast(@as(u64, @intCast(k_pack)) * 4);
            if ((k % 256) != 0) return;
            for (self.q8_m1_shapes.items) |s| if (s.n == n and s.k == k) return;
            self.q8_m1_shapes.append(self.alloc, .{ .n = n, .k = k }) catch return error.OutOfMemory;
        }

        fn addG4(
            self: *@This(),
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
            for (self.g4_shapes.items) |g| {
                if (g.k == key.k and g.n0 == key.n0 and g.n1 == key.n1 and g.n2 == key.n2 and g.n3 == key.n3) return;
            }
            self.g4_shapes.append(self.alloc, key) catch return error.OutOfMemory;
        }

        fn addMoe(self: *@This(), moe: *const model_weights.MoeTensorBlock, model_cfg: config.Config) ExecutorError!void {
            const topk = model_cfg.num_experts_per_tok;
            if (topk == 0) return;
            const sh_inter: i32 = switch (moe.shared_gate) {
                .bf16 => |w| w.shape[0],
                inline .hint8, .hint_v2 => |h| h.w_q.shape[0],
                .q4_g64 => |q4| q4.w_q.shape[0],
                .affine => |af| af.w_q.shape[0],
            };
            if (forward_dataflow.moeUnifiedPack(moe, model_cfg, 1, sh_inter, self.hint8_unified_max_m)) |u_pack| {
                const sh_fmt: ?turbonax_nax_int8.HintPromptFormat = if (moe.shared_down == .hint_v2)
                    linear_dispatch.hintTrunkFormat(moe.shared_down.hint_v2.format)
                else
                    null;
                const u_key: UnifiedMoeKey = .{
                    .pack = u_pack,
                    .spec = .{
                        .k_dim = model_cfg.hidden_size,
                        .h_dim = model_cfg.hidden_size,
                        .inter = model_cfg.moe_intermediate_size,
                        .ns = @intCast(sh_inter),
                        .e_dim = model_cfg.num_experts,
                        .max_m = forward_dataflow.MoeServingPolicy.maxUnifiedM(u_pack, self.hint8_unified_max_m),
                        .shared_format = sh_fmt,
                    },
                };
                var u_dup = false;
                for (self.unified_moe_shapes.items) |x| {
                    if (x.pack == u_key.pack and
                        x.spec.shared_format == u_key.spec.shared_format and
                        x.spec.k_dim == u_key.spec.k_dim and
                        x.spec.h_dim == u_key.spec.h_dim and
                        x.spec.inter == u_key.spec.inter and
                        x.spec.ns == u_key.spec.ns and
                        x.spec.e_dim == u_key.spec.e_dim)
                    {
                        u_dup = true;
                        break;
                    }
                }
                if (!u_dup) {
                    self.unified_moe_shapes.append(self.alloc, u_key) catch return error.OutOfMemory;
                }
            }
            switch (moe.experts) {
                .hint8 => |e8| {
                    self.has_any_hint8 = true;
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
                        for (self.hint8_moe_shapes.items) |x| {
                            if (x.e == k_val.e and x.n == k_val.n and x.k == k_val.k and x.h == k_val.h and x.i == k_val.i and x.topk == k_val.topk) return;
                        }
                        self.hint8_moe_shapes.append(self.alloc, k_val) catch return error.OutOfMemory;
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
                            for (self.q4_moe_shapes.items) |x| {
                                if (x.e == k_val.e and x.h == k_val.h and x.i == k_val.i and x.topk == k_val.topk) return;
                            }
                            self.q4_moe_shapes.append(self.alloc, k_val) catch return error.OutOfMemory;
                        }
                    }
                },
                .hint4l => {
                    self.has_any_hint8 = true;
                    self.hint_prompt_seen.set(.hint4l, true);
                },
                .hint_v2 => |e| {
                    self.has_any_hint8 = true;
                    if (forward_dataflow.hintPromptFormatFor(e.format)) |pf| {
                        self.hint_prompt_seen.set(pf, true);
                    }
                },
                .bf16 => {},
            }
        }

        fn scanHcBlock(self: *@This(), hc: model_weights.HcTensorBlock) ExecutorError!void {
            if (hc.down == .hint8 and hc.up == .hint8) {
                self.has_hc_hint8 = true;
                if (hc.up_jhs_q != null and hc.up_jhs_s != null) {
                    self.has_hc_l2_u2v = true;
                }
            } else if (hc.down == .hint_v2 and hc.up == .hint_v2 and hc.down.hint_v2.format == hc.up.hint_v2.format) {
                self.has_hc_hint8 = true;
                if (forward_dataflow.hcQuantForHintLinear(hc.down)) |hq| {
                    self.hc_hintv2_seen.set(hq, true);
                }
            }
            if (forward_dataflow.isAffineQ8HcBlock(hc, false)) {
                self.has_hc_unified_q8g64 = true;
            }
            try self.addLinear(hc.down);
            try self.addLinear(hc.up);
        }

        fn scanFullAttn(self: *@This(), f: model_weights.FullAttnTensorBlock) ExecutorError!void {
            self.has_full_attn = true;
            const o_is_hint = f.o_proj == .hint8 or f.o_proj == .hint_v2;
            if (f.joined_qkvi) |qkvi| {
                try self.addLinear(qkvi);
                if (o_is_hint) self.has_full_attn_hint_joined = true;
            } else if (o_is_hint) {
                self.has_full_attn_hint_standalone = true;
            }
            if (model_weights.isAffineQ8G64(f.q_proj) and model_weights.isAffineQ8G64(f.o_proj)) {
                self.has_full_attn_oq4e = true;
            }
            try self.addLinear(f.q_proj);
            try self.addLinear(f.k_proj);
            try self.addLinear(f.v_proj);
            try self.addLinear(f.idx_qk);
            try self.addLinear(f.o_proj);
            try self.addQ8(f.o_proj);
        if (forward_dataflow.Oq4eJoinedM1Policy.supportsAttn(f)) {
                try self.addQ8M1(f.joined_qkvi_q8.?);
            }
            try self.addG4(f.q_proj, f.k_proj, f.v_proj, f.idx_qk);
        }
    };

    var st: ScanState = .{ .alloc = alloc, .hint8_unified_max_m = hint8_unified_max_m };
    try st.scanHcBlock(weights.final_mixer);

    for (weights.layers) |lw| {
        try st.scanHcBlock(lw.hc_attn);
        try st.scanHcBlock(lw.hc_mlp);
        switch (lw.attn) {
            .linear => |g| {
                // Always scan BOTH joined `in_proj_qkvz` AND constituent `qkv`/`z`/`a`/`b` so
                // non-verify small-M GDN fallback (`m in 2..7, 9..12`) never hits a late miss.
                if (g.in_proj_qkvz) |qkvz| {
                    try st.addLinear(qkvz);
                    if (g.a_log_bf16) |alb| {
                        const qkvz_n: i32 = switch (qkvz) {
                            inline .hint8, .hint_v2 => |h| h.w_q.shape[0],
                            else => 0,
                        };
                        if (g.in_proj_ab_t != null and
                            qkvz_n == @as(i32, @intCast(turbonax_gdn.gdn_unified.SUPPORTED_QKV_STRIDE)) and
                            alb.shape[0] == @as(i32, @intCast(turbonax_gdn.gdn_unified.SUPPORTED_HV)) and
                            g.conv1d_w.shape[0] == @as(i32, @intCast(turbonax_gdn.gdn_unified.SUPPORTED_CONV_DIM)) and
                            g.norm_w.shape[0] == @as(i32, @intCast(turbonax_gdn.gdn_unified.SUPPORTED_DV)))
                        {
                            st.has_gdn_d1d_joined = true;
                            switch (try forward_dataflow.gdnInRoute(&g, 1)) {
                                .inline_rot_m1 => st.has_gdn_in_inline_rot = true,
                                .rot_first_m1 => if (forward_dataflow.hintPromptFormatFor(qkvz.hint_v2.format)) |fmt| st.gdn_in_rot_first_seen.set(fmt, true),
                                .rot_and_ab_gemv => {},
                            }
                        }
                    }
                }
                try st.addLinear(g.in_proj_qkv);
                try st.addLinear(g.in_proj_z);
                try st.addLinear(g.in_proj_a);
                try st.addLinear(g.in_proj_b);
                try st.addLinear(g.out_proj);
                try st.addQ8(g.out_proj);
                if (forward_dataflow.Oq4eJoinedM1Policy.supportsGdn(g)) {
                    try st.addQ8M1(g.in_proj_qkvab.?);
                }
                try st.addG4(g.in_proj_qkv, g.in_proj_z, g.in_proj_b, g.in_proj_a);

                const gdn_hv: u32 = if (g.a_log.shape[0] > 0) @intCast(g.a_log.shape[0]) else 0;
                const gdn_dk: u32 = if (g.norm_w.shape[0] > 0) @intCast(g.norm_w.shape[0]) else 0;
                if (g.out_proj == .hint8 or g.out_proj == .hint_v2) {
                    if (gdn_hv == turbonax_gdn.gdn_unified.SUPPORTED_HV and gdn_dk == turbonax_gdn.gdn_unified.SUPPORTED_DV) {
                        st.has_gdn_norm_gate_rot = true;
                    }
                }
                if (gdn_hv > 0 and gdn_dk > 0) {
                    var dup = false;
                    for (st.gdn_bf16_shapes.items) |x| {
                        if (x.hv == gdn_hv and x.dk == gdn_dk) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        st.gdn_bf16_shapes.append(alloc, .{ .hv = gdn_hv, .dk = gdn_dk }) catch return error.OutOfMemory;
                    }
                }
            },
            .full => |f| {
                try st.scanFullAttn(f);
            },
        }
        if (lw.ple) |ple| {
            if (ple.joined_kv) |jkv| try st.addLinear(jkv);
            try st.addLinear(ple.key_proj);
            try st.addLinear(ple.value_proj);
            try st.addQ8(ple.key_proj);
            try st.addQ8(ple.value_proj);
        }
        if (lw.moe.shared_gate_up) |sgu| try st.addLinear(sgu);
        try st.addLinear(lw.moe.shared_gate);
        try st.addLinear(lw.moe.shared_up);
        try st.addLinear(lw.moe.shared_down);
        try st.addMoe(&lw.moe, cfg);
    }

    if (weights.mtp) |mtp| {
        try st.scanHcBlock(mtp.hc_attn);
        try st.scanHcBlock(mtp.hc_mlp);
        try st.scanHcBlock(mtp.mixer);
        try st.addLinear(mtp.fc_emb);
        try st.addLinear(mtp.fc_hid);
        try st.addQ8(mtp.fc_emb);
        try st.addQ8(mtp.fc_hid);
        // Always scan BOTH `joined_qkvi` AND separate `q_proj`/`k_proj`/`v_proj`/`idx_qk`
        // (plus `idx_k`, Q8 row-exact observe projections, and Group4) so MTP observe never misses.
        try st.scanFullAttn(mtp.self_attn);
        try st.addQ8(mtp.self_attn.k_proj);
        try st.addQ8(mtp.self_attn.v_proj);
        try st.addQ8(mtp.self_attn.idx_qk);
        if (mtp.idx_k) |ik| {
            try st.addLinear(ik);
            try st.addQ8(ik);
        }
        if (mtp.moe.shared_gate_up) |sgu| try st.addLinear(sgu);
        try st.addLinear(mtp.moe.shared_gate);
        try st.addLinear(mtp.moe.shared_up);
        try st.addLinear(mtp.moe.shared_down);
        try st.addMoe(&mtp.moe, cfg);
    }

    if (dflash2_opt) |dw| {
        try st.addLinear(dw.fc);
        for (dw.layers) |dlw| {
            try st.addLinear(dlw.qkv_proj);
            try st.addLinear(dlw.kv_proj);
            try st.addLinear(dlw.o_proj);
            try st.addLinear(dlw.gate_up_proj);
            try st.addLinear(dlw.mlp_down);
            if (dlw.attention_conv) |ac| try st.addLinear(ac.kernel_projection);
            if (dlw.mlp_conv) |mc| try st.addLinear(mc.kernel_projection);
        }
        if (dw.selector) |sel| try st.addLinear(sel.hidden_projection);
    }

    if (weights.lm_head == .q4_g64) {
        try st.addQ4(weights.lm_head);
    } else if (weights.lm_head == .hint8) {
        // Also records `(n, k)` in `h8_shapes` when `n <= MAX_SERVED_NSG4_N` (small-vocab models);
        // full-vocab served LM heads (`n = 248320 > MAX_SERVED_NSG4_N`) are warmed below via `isServedLmHeadPair`.
        try st.addH8(weights.lm_head);
    } else if (weights.lm_head == .hint_v2) {
        try st.addHintV2(weights.lm_head);
    }
    if (st.has_any_hint8) {
        if (!turbonax_quant.hint8_rot.Domain.acceptsK(cfg.moe_intermediate_size)) {
            try st.addU32(&st.h8_rot_ks, cfg.moe_intermediate_size);
        }
        try st.addU32(&st.quant_b256_ks, cfg.moe_intermediate_size);
        try st.addU32(&st.quant_b256_ks, cfg.hidden_size);
    }

    const FcTask = union(enum) {
        gemv: struct { bm: u32, n: u32, k: u32, y_dtype: qs.op_contract.DType },
        hint_gemv: struct { fmt: turbonax_nax_int8.HintPromptFormat, bm: u32, n: u32, k: u32, y_dtype: qs.op_contract.DType },
        hint_trunk_unpack: turbonax_nax_int8.HintPromptFormat,
        hint8_moe_s1: struct { e: u32, n: u32, k: u32, topk: u32 },
        hint8_moe_s2: struct { e: u32, h: u32, i: u32, topk: u32 },
        q4_moe_s1: Q4MoeKey,
        q4_moe_s2: Q4MoeKey,
        q8_single: struct { m_rep: u32, n: u32, k: u32 },
        q8_group4_m1: Group4Key,
        q4_row_inv: ShapeNk,
        q2_rerank_lse: struct { x_dtype: qs.DType, key: turbonax_nax_int8.q2_lm_head.Q2RerankBlkFcKey },
        q2_rerank_hintv2_lse: struct { fmt: turbonax_nax_int8.HintPromptFormat, x_dtype: qs.DType, key: turbonax_nax_int8.q2_lm_head.Q2RerankBlkFcKey },
        dflash2_sampled_select: turbonax_dflash2.SampledSelectSpec,
        q2_wide_pass1: struct { is_hint_lm: bool, max_group_rows: u32 },
        hint8_rot_generic: struct { k: u32, out_dtype: qs.op_contract.DType },
        quant_b256_generic: u32,
        hc_silu_quant_rf_part: struct { with_inj: bool, sk_cnt: u32 },
        qsa_decode_parts: turbonax_qsa.DecodePartsFcKey,
        qsa_prefill_nax_i8_paired: turbonax_qsa.PrefillNaxI8PairedFcKey,
        qsa_prep_idx_q: struct { rope_dims: u32, use_offset: bool, qk_s1: u32, qk_s2: u32, pos_s0: u32 },
        qsa_select_packed: struct { policy: turbonax_qsa.SelectPackedPolicy, ratio: u32 },
        // Epic #208 Unified KGDAG Prewarm Tasks (MoE, GDN, QSA, HC)
        moe_unified_pack: UnifiedMoeKey,
        hint4_prompt_pack: turbonax_nax_int8.HintPromptFormat,
        gdn_norm_gate_u_bf16: turbonax_gdn.NormGateUnifiedBf16FcKey,
        gdn_norm_gate_u_rot: turbonax_gdn.NormGateUnifiedRotFcKey,
        gdn_norm_gate_u_quant: turbonax_gdn.NormGateUnifiedQuantFcKey,
        gdn_in_inline_rot: void,
        gdn_in_rot_first: turbonax_nax_int8.HintPromptFormat,
        gdn_decode_1disp: turbonax_gdn.Decode1DispTl1FcKey,
        gdn_decode_1disp_pool_rot: turbonax_gdn.pool_dispatch.Decode1DispPoolRotFcKey,
        gdn_decode_1disp_pool_quant: turbonax_gdn.pool_dispatch.Decode1DispPoolQuantFcKey,
        gdn_step_split4_dec: turbonax_gdn.StepSplit4DecFcKey,
        gdn_step_split4_ver_lin: u32,
        gdn_step_split4_ver_tree: u32,
        gdn_lazy_verify_pool: turbonax_gdn.LazyVerifyPoolRotFcKey,
        gdn_lazy_verify_pool_quant: turbonax_gdn.LazyVerifyPoolQuantFcKey,
        gdn_decode_replay_pool: void,
        qsa_decode_merge_gate: struct { epi: turbonax_qsa.OutEpilogueKind, q_stride: u32, gate_mode: turbonax_qsa.GateMode, ns: u32 },
        qsa_attn_gate_epi: struct { epi: turbonax_qsa.OutEpilogueKind, q_stride: u32, gate_mode: turbonax_qsa.GateMode, rpt: u32 },
        qsa_dense_sdpa_chains: struct { plan: turbonax_qsa.DenseSdpaUnifiedPlan, has_tree: bool, has_sep: bool },
        qsa_dense_sdpa_combine: struct { plan: turbonax_qsa.DenseSdpaUnifiedPlan, epi: turbonax_qsa.OutEpilogueKind, q_stride: u32, gate_mode: turbonax_qsa.GateMode },
        qsa_pool_k_with_tail: struct { ratio: u32, rope_dims: u32 },
        qsa_pool_k_with_tail_dyn: struct { ratio: u32, rope_dims: u32 },
        qsa_prep_direct_kv: void,
        qsa_commit_requests: void,
        qsa_score_select_requests: void,
        qsa_attention_requests: void,
        hc_l1_unified: struct { quant: turbonax_hc.HcQuant, with_write: bool, with_inj: bool, m: u32 },
        hc_l2_unified: struct { quant: turbonax_hc.HcQuant, with_inj: bool, m: u32 },
    };

    var tasks: std.ArrayListUnmanaged(FcTask) = .empty;
    const pushTask = struct {
        fn add(a: Allocator, list: *std.ArrayListUnmanaged(FcTask), t: FcTask) ExecutorError!void {
            list.append(a, t) catch return error.OutOfMemory;
        }
    }.add;

    // Tier-1 Rank 1: NaxInt8GemvCore for every row count that one dense launch takes, and the served HINT8 LM head.
    for (st.h8_shapes.items) |s| {
        var bm: u32 = 1;
        while (bm <= step_kernels.DENSE_GEMV_MAX_ROWS) : (bm += 1) {
            try pushTask(alloc, &tasks, .{ .gemv = .{ .bm = bm, .n = s.n, .k = s.k, .y_dtype = .bfloat16 } });
        }
    }
    for (st.hv2_shapes.items) |s| {
        var bm: u32 = 1;
        while (bm <= step_kernels.DENSE_GEMV_MAX_ROWS) : (bm += 1) {
            try pushTask(alloc, &tasks, .{ .hint_gemv = .{ .fmt = s.fmt, .bm = bm, .n = s.n, .k = s.k, .y_dtype = .bfloat16 } });
        }
    }
    for (std.enums.values(turbonax_nax_int8.HintPromptFormat)) |pfmt| {
        if (st.hint_trunk_unpack_seen.get(pfmt)) {
            try pushTask(alloc, &tasks, .{ .hint_trunk_unpack = pfmt });
        }
    }
    if (weights.lm_head == .hint8) {
        const n_lm: u32 = @intCast(weights.lm_head.hint8.w_q.shape[0]);
        const k_lm: u32 = @intCast(weights.lm_head.hint8.w_q.shape[1]);
        // Single-owner `isServedLmHeadPair` drives both `.bfloat16` and `.float32` LM-head prewarm.
        // It serves no FP32 head above 8 rows; `linear_dispatch` cuts such a head into launches.
        var bm: u32 = 1;
        while (bm <= turbonax_nax_int8.dispatch.MAX_COMPILED_BM) : (bm += 1) {
            if (turbonax_nax_int8.dispatch.isServedLmHeadPair(bm, n_lm, k_lm, .bfloat16)) {
                try pushTask(alloc, &tasks, .{ .gemv = .{ .bm = bm, .n = n_lm, .k = k_lm, .y_dtype = .bfloat16 } });
            }
            if (turbonax_nax_int8.dispatch.isServedLmHeadPair(bm, n_lm, k_lm, .float32)) {
                try pushTask(alloc, &tasks, .{ .gemv = .{ .bm = bm, .n = n_lm, .k = k_lm, .y_dtype = .float32 } });
            }
        }
    } else if (weights.lm_head == .hint_v2) {
        if (linear_dispatch.hintTrunkFormat(weights.lm_head.hint_v2.format)) |pfmt| {
            const n_lm: u32 = @intCast(weights.lm_head.hint_v2.w_q.shape[0]);
            const k_lm: u32 = @intCast(weights.lm_head.hint_v2.w_s.shape[0] * 256);
            var bm: u32 = 1;
            while (bm <= turbonax_nax_int8.dispatch.MAX_COMPILED_BM) : (bm += 1) {
                if (turbonax_nax_int8.dispatch.isServedLmHeadPair(bm, n_lm, k_lm, .bfloat16)) {
                    try pushTask(alloc, &tasks, .{ .hint_gemv = .{ .fmt = pfmt, .bm = bm, .n = n_lm, .k = k_lm, .y_dtype = .bfloat16 } });
                }
                if (turbonax_nax_int8.dispatch.isServedLmHeadPair(bm, n_lm, k_lm, .float32)) {
                    try pushTask(alloc, &tasks, .{ .hint_gemv = .{ .fmt = pfmt, .bm = bm, .n = n_lm, .k = k_lm, .y_dtype = .float32 } });
                }
            }
        }
    }

    // Tier-1 Rank 2: Hint8MoeDecode S1 & S2 (2 pipelines per unique shape, covering all M=1..16).
    for (st.hint8_moe_shapes.items) |m| {
        try pushTask(alloc, &tasks, .{ .hint8_moe_s1 = .{ .e = m.e, .n = m.n, .k = m.k, .topk = m.topk } });
        try pushTask(alloc, &tasks, .{ .hint8_moe_s2 = .{ .e = m.e, .h = m.h, .i = m.i, .topk = m.topk } });
    }

    // Tier-2 Rank 5: Q4G64MoeDecode S1 & S2 (2 pipelines per unique shape).
    for (st.q4_moe_shapes.items) |m| {
        try pushTask(alloc, &tasks, .{ .q4_moe_s1 = m });
        try pushTask(alloc, &tasks, .{ .q4_moe_s2 = m });
    }

    // Tier-1 Rank 3a: RowExactAffineQmvCore single Q8-G64 (single-owner `Q8G64_KERNEL_ROWS`).
    for (st.q8_shapes.items) |s| {
        for (turbonax_nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS) |m_rep| {
            try pushTask(alloc, &tasks, .{ .q8_single = .{ .m_rep = m_rep, .n = s.n, .k = s.k } });
        }
    }
    // M=1-only joined single Q8-G64 inputs (`in_proj_qkvab` 12352x2048, `joined_qkvi_q8` 9856x2048 -> `r1_rps4`).
    for (st.q8_m1_shapes.items) |s| {
        try pushTask(alloc, &tasks, .{ .q8_single = .{ .m_rep = 1, .n = s.n, .k = s.k } });
    }
    // Tier-1 Rank 3b: RowExactAffineQmvCore Group4 Q8-G64 M=1 pipeline ONLY (r2/r4 stay runtime).
    for (st.g4_shapes.items) |g| {
        try pushTask(alloc, &tasks, .{ .q8_group4_m1 = g });
    }

    // Tier-2: Q4G64RowInvariantGemvCore (shared expert / MTP / DFlash2 Q4 projections).
    for (st.q4_shapes.items) |s| {
        try pushTask(alloc, &tasks, .{ .q4_row_inv = s });
    }

    // Tier-2: Q2Top32RerankBlkCore LSE + wide-M Pass-1 bundles (GEMV, SmallM, WideNax num_tgs).
    if (weights.lm_head_q2) |q2| {
        const is_oq4e_q6_lm = model_weights.isAffineQ6G64(weights.lm_head);
        try pushTask(alloc, &tasks, .{ .q2_wide_pass1 = .{ .is_hint_lm = !is_oq4e_q6_lm, .max_group_rows = max_group_rows } });
        if (!is_oq4e_q6_lm) {
            const nt_gemv = turbonax_nax_int8.q2_lm_head.numTgsForPass1Kernel(.gemv_bm1, q2.vocab);
            const nt_nax = turbonax_nax_int8.q2_lm_head.numTgsForPass1Kernel(.nax_smallm, q2.vocab);
            const nt_wide = turbonax_nax_int8.q2_lm_head.numTgsForPass1Kernel(.wide_nax, q2.vocab);
            const q2_hv2_fmt: ?turbonax_nax_int8.HintPromptFormat = if (weights.lm_head == .hint_v2)
                linear_dispatch.hintTrunkFormat(weights.lm_head.hint_v2.format)
            else
                null;
            const pushQ2Rerank = struct {
                fn add(
                    a: Allocator,
                    list: *std.ArrayListUnmanaged(FcTask),
                    hv2_fmt: ?turbonax_nax_int8.HintPromptFormat,
                    x_dtype: qs.DType,
                    key: turbonax_nax_int8.q2_lm_head.Q2RerankBlkFcKey,
                ) ExecutorError!void {
                    if (hv2_fmt) |pfmt| {
                        try pushTask(a, list, .{ .q2_rerank_hintv2_lse = .{ .fmt = pfmt, .x_dtype = x_dtype, .key = key } });
                    } else {
                        try pushTask(a, list, .{ .q2_rerank_lse = .{ .x_dtype = x_dtype, .key = key } });
                    }
                }
            }.add;
            if (forward_dataflow.q2RerankK32Enabled()) {
                for ([_]qs.DType{ .float16, .bfloat16 }) |rerank_dt| {
                    if (rerank_dt == .bfloat16 and !warm_group_q2_bf16) continue;
                    try pushQ2Rerank(alloc, &tasks, q2_hv2_fmt, rerank_dt, .{ .vocab = q2.vocab, .num_tgs = nt_gemv, .n_tot = q2.vocab, .k_dim = q2.k_dim, .topk = 1 });
                    if (nt_nax != nt_gemv) {
                        try pushQ2Rerank(alloc, &tasks, q2_hv2_fmt, rerank_dt, .{ .vocab = q2.vocab, .num_tgs = nt_nax, .n_tot = q2.vocab, .k_dim = q2.k_dim, .topk = 1 });
                    }
                    if (nt_wide != nt_gemv and nt_wide != nt_nax) {
                        try pushQ2Rerank(alloc, &tasks, q2_hv2_fmt, rerank_dt, .{ .vocab = q2.vocab, .num_tgs = nt_wide, .n_tot = q2.vocab, .k_dim = q2.k_dim, .topk = 1 });
                    }
                }
            }
            if (dflash2_opt) |dw| {
                if (drafter_dflash2.supportsSampledDrafts(weights, dw)) {
                    // The numbers of requests and drafts are not part of the pipeline.
                    try pushTask(alloc, &tasks, .{ .dflash2_sampled_select = drafter_dflash2.sampledSelectSpec(&dw.config, 1, 1) });
                }
                if (dw.selector != null) {
                    const k_sel: u32 = @min(@max(dw.config.selector_top_k, 1), 16);
                    if (k_sel != 1 or !forward_dataflow.q2RerankK32Enabled()) {
                        try pushQ2Rerank(alloc, &tasks, q2_hv2_fmt, .float16, .{ .vocab = q2.vocab, .num_tgs = nt_gemv, .n_tot = q2.vocab, .k_dim = q2.k_dim, .topk = k_sel });
                        if (nt_nax != nt_gemv) {
                            try pushQ2Rerank(alloc, &tasks, q2_hv2_fmt, .float16, .{ .vocab = q2.vocab, .num_tgs = nt_nax, .n_tot = q2.vocab, .k_dim = q2.k_dim, .topk = k_sel });
                        }
                        if (nt_wide != nt_gemv and nt_wide != nt_nax) {
                            try pushQ2Rerank(alloc, &tasks, q2_hv2_fmt, .float16, .{ .vocab = q2.vocab, .num_tgs = nt_wide, .n_tot = q2.vocab, .k_dim = q2.k_dim, .topk = k_sel });
                        }
                    }
                }
            }
        }
        if (!turbonax_quant.hint8_rot.Domain.acceptsK(q2.k_dim)) {
            try pushTask(alloc, &tasks, .{ .hint8_rot_generic = .{ .k = q2.k_dim, .out_dtype = .float16 } });
            if (warm_group_q2_bf16) {
                try pushTask(alloc, &tasks, .{ .hint8_rot_generic = .{ .k = q2.k_dim, .out_dtype = .bfloat16 } });
            }
        }
    }

    // Tier-2: Hint8RotGenericCore (non-2048/1024 K) & QuantB256GenericCore.
    for (st.h8_rot_ks.items) |k| {
        try pushTask(alloc, &tasks, .{ .hint8_rot_generic = .{ .k = k, .out_dtype = .bfloat16 } });
    }
    for (st.quant_b256_ks.items) |k| {
        try pushTask(alloc, &tasks, .{ .quant_b256_generic = k });
    }

    // Rank 21 (prefill): HcSiluQuantRfPartCore (`with_inj={false, true}`, `sk_cnt=4`).
    if (st.has_hc_hint8) {
        try pushTask(alloc, &tasks, .{ .hc_silu_quant_rf_part = .{ .with_inj = false, .sk_cnt = turbonax_hc.graphs.SUPPORTED_PREFILL_SPLIT_K } });
        try pushTask(alloc, &tasks, .{ .hc_silu_quant_rf_part = .{ .with_inj = true, .sk_cnt = turbonax_hc.graphs.SUPPORTED_PREFILL_SPLIT_K } });
    }

    // Tier-2: QsaDecodePartsCore (ratio=4, kb=512 matching `forward_dataflow.zig`, contiguous strides).
    if (st.has_full_attn) {
        try pushTask(alloc, &tasks, .{ .qsa_decode_parts = .{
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

    // Rank 11 (prefill): QsaPrefillNaxI8PairedCore (`kb=512`, contiguous `blocks` & `vm`).
    if (st.has_full_attn and dev.info.supportsNax()) {
        try pushTask(alloc, &tasks, .{ .qsa_prefill_nax_i8_paired = .{} });
    }

    // Rank 26b: QsaPrepIdxQCore (`rope_dims=64`, `use_offset=true`, `qk_s1=(idx_heads+1)*idx_dim=640`).
    if (st.has_full_attn) {
        try pushTask(alloc, &tasks, .{ .qsa_prep_idx_q = .{
            .rope_dims = 64,
            .use_offset = true,
            .qk_s1 = (cfg.qsa.n_heads + 1) * cfg.qsa.head_dim,
            .qk_s2 = 1,
            .pos_s0 = 1,
        } });
    }

    // Rank 26a: QsaSelectPackedCore (all 4 served policies, `ratio=4`).
    if (st.has_full_attn or weights.mtp != null) {
        for ([_]turbonax_qsa.SelectPackedPolicy{
            .f16_t512_k512_d8,
            .f32_t512_k512_d11,
            .f16_t128_k512_d8,
            .f16_t512_k512_d11,
        }) |policy| {
            try pushTask(alloc, &tasks, .{ .qsa_select_packed = .{
                .policy = policy,
                .ratio = turbonax_qsa.graphs.RATIO_SERVED,
            } });
        }
    }

    // Epic #208 Unified MoE (`prewarmMoeUnifiedPack` derives `max_m` directly from `MoeServingPolicy`:
    // HINT8 M=1..4, HINT4L/HINT4v2 M=1..16, oQ4e Form 1 M=1 unified + M=2..16 verbatim nax_bf16.moe_decode).
    for (st.unified_moe_shapes.items) |um| {
        try pushTask(alloc, &tasks, .{ .moe_unified_pack = um });
    }
    for (std.enums.values(turbonax_nax_int8.HintPromptFormat)) |fmt| {
        if (st.hint_prompt_seen.get(fmt)) {
            try pushTask(alloc, &tasks, .{ .hint4_prompt_pack = fmt });
        }
    }

    // Epic #208 Unified GDN (`GdnNormGateUnifiedCore` + `GdnStepSplit4Core` BF16).
    const eps_bits: u32 = @bitCast(cfg.rms_norm_eps);
    const floor_s_bits: u32 = @bitCast(@as(f32, 1e-20));
    for (st.gdn_bf16_shapes.items) |g| {
        try pushTask(alloc, &tasks, .{ .gdn_norm_gate_u_bf16 = .{
            .hv = g.hv,
            .head_dim = g.dk,
            .z_off = 0,
            .z_stride = g.hv * g.dk,
            .eps_bits = eps_bits,
        } });
        if (g.hv == turbonax_gdn.gdn_unified.SUPPORTED_HV and g.dk == turbonax_gdn.gdn_unified.SUPPORTED_DK) {
            try pushTask(alloc, &tasks, .{ .gdn_norm_gate_u_bf16 = .{
                .hv = g.hv,
                .head_dim = g.dk,
                .z_off = turbonax_gdn.gdn_unified.SUPPORTED_Z_OFF,
                .z_stride = turbonax_gdn.gdn_unified.SUPPORTED_Z_STRIDE,
                .eps_bits = eps_bits,
            } });
        }
    }
    if (st.has_gdn_norm_gate_rot or st.has_gdn_d1d_joined) {
        try pushTask(alloc, &tasks, .{ .gdn_norm_gate_u_rot = .{
            .hv = turbonax_gdn.gdn_unified.SUPPORTED_HV,
            .z_off = 0,
            .z_stride = turbonax_gdn.gdn_unified.SUPPORTED_ROW_DIM,
            .eps_bits = eps_bits,
        } });
        try pushTask(alloc, &tasks, .{ .gdn_norm_gate_u_rot = .{
            .hv = turbonax_gdn.gdn_unified.SUPPORTED_HV,
            .z_off = turbonax_gdn.gdn_unified.SUPPORTED_Z_OFF,
            .z_stride = turbonax_gdn.gdn_unified.SUPPORTED_Z_STRIDE,
            .eps_bits = eps_bits,
        } });
        for ([_]u32{ 1, 4 }) |rps| {
            try pushTask(alloc, &tasks, .{ .gdn_norm_gate_u_quant = .{
                .hv = turbonax_gdn.gdn_unified.SUPPORTED_HV,
                .z_off = turbonax_gdn.gdn_unified.SUPPORTED_Z_OFF,
                .z_stride = turbonax_gdn.gdn_unified.SUPPORTED_Z_STRIDE,
                .eps_bits = eps_bits,
                .floor_s_bits = floor_s_bits,
                .rows_per_sg = rps,
            } });
        }
    }
    if (st.has_gdn_d1d_joined and !cfg.gdn_state_f32) {
        if (st.has_gdn_in_inline_rot) try pushTask(alloc, &tasks, .{ .gdn_in_inline_rot = {} });
        for (std.enums.values(turbonax_nax_int8.HintPromptFormat)) |fmt| {
            if (st.gdn_in_rot_first_seen.get(fmt)) try pushTask(alloc, &tasks, .{ .gdn_in_rot_first = fmt });
        }
        for (turbonax_gdn.gdn_unified.DEC_BF16_TLS) |tl| {
            switch ((try turbonax_gdn.selectDecodeRoute(tl, .fwht256_rot)).route) {
                .decode_1disp_tl1_fwht256_rot => {
                    const d1d_key: turbonax_gdn.Decode1DispTl1FcKey = .{
                        .qs_stride = turbonax_gdn.gdn_unified.SUPPORTED_QKV_STRIDE,
                        .ab_stride = turbonax_gdn.gdn_unified.SUPPORTED_HV,
                        .a_off = 0,
                        .b_off = 0,
                        .z_off = turbonax_gdn.gdn_unified.SUPPORTED_Z_OFF,
                        .z_stride = turbonax_gdn.gdn_unified.SUPPORTED_Z_STRIDE,
                        .eps_bits = eps_bits,
                    };
                    try pushTask(alloc, &tasks, .{ .gdn_decode_1disp = d1d_key });
                    try pushTask(alloc, &tasks, .{ .gdn_decode_1disp_pool_rot = d1d_key });
                    if (warm_group_gdn_quant) {
                        try pushTask(alloc, &tasks, .{ .gdn_decode_1disp_pool_quant = .{
                            .qs_stride = d1d_key.qs_stride,
                            .ab_stride = d1d_key.ab_stride,
                            .a_off = d1d_key.a_off,
                            .b_off = d1d_key.b_off,
                            .z_off = d1d_key.z_off,
                            .z_stride = d1d_key.z_stride,
                            .eps_bits = d1d_key.eps_bits,
                            .floor_s_bits = @bitCast(turbonax_gdn.pool_dispatch.DEFAULT_QUANT_SCALE_FLOOR),
                        } });
                    }
                },
                .step_split4_2disp => try pushTask(alloc, &tasks, .{ .gdn_step_split4_dec = .{
                    .state_dtype = .bfloat16,
                    .tl = tl,
                    .qs_stride = turbonax_gdn.gdn_unified.SUPPORTED_QKV_STRIDE,
                    .ab_stride = turbonax_gdn.gdn_unified.SUPPORTED_HV,
                    .a_off = 0,
                    .b_off = 0,
                } }),
            }
        }
        for (turbonax_gdn.gdn_unified.VER_LIN_BF16_TLS) |tl| {
            try pushTask(alloc, &tasks, .{ .gdn_step_split4_ver_lin = tl });
        }
        for (turbonax_gdn.gdn_unified.VER_TREE_BF16_TLS) |tl| {
            try pushTask(alloc, &tasks, .{ .gdn_step_split4_ver_tree = tl });
        }
        try pushTask(alloc, &tasks, .{ .gdn_lazy_verify_pool = fc_dispatch.gdnLazyVerifyKey(cfg.rms_norm_eps) });
        if (warm_group_gdn_quant) {
            try pushTask(alloc, &tasks, .{ .gdn_lazy_verify_pool_quant = fc_dispatch.gdnLazyVerifyQuantKey(cfg.rms_norm_eps) });
        }
        try pushTask(alloc, &tasks, .{ .gdn_decode_replay_pool = {} });
    }

    // Epic #208 Unified QSA (`DecodeMergeGate`, `AttnGateEpilogue`, `DenseSdpaUnified`, `PoolKPrepWithTail`, `AttnPrepJoinedDirectKv`).
    if (st.has_full_attn) {
        const qsa_ratio = cfg.qsa.compress_ratio;
        const qsa_rope_dim: u32 = @min(cfg.qsa.head_dim, cfg.rotaryDims());
        try pushTask(alloc, &tasks, .{ .qsa_pool_k_with_tail = .{ .ratio = qsa_ratio, .rope_dims = qsa_rope_dim } });
        try pushTask(alloc, &tasks, .{ .qsa_pool_k_with_tail_dyn = .{ .ratio = qsa_ratio, .rope_dims = qsa_rope_dim } });
        if (forward_dataflow.canUseManyRequestsQsa(qsa_ratio, qsa_rope_dim)) {
            try pushTask(alloc, &tasks, .{ .qsa_commit_requests = {} });
            try pushTask(alloc, &tasks, .{ .qsa_score_select_requests = {} });
            try pushTask(alloc, &tasks, .{ .qsa_attention_requests = {} });
        }
        if (st.has_full_attn_oq4e) {
            for ([_]u32{ turbonax_qsa.graphs.DECODE_NS_64, turbonax_qsa.graphs.DECODE_NS_65 }) |ns| {
                try pushTask(alloc, &tasks, .{ .qsa_decode_merge_gate = .{
                    .epi = .bf16,
                    .q_stride = turbonax_qsa.qsa_unified.OUT_DIM,
                    .gate_mode = .pre_sigmoid_bf16,
                    .ns = ns,
                } });
            }
            for (forward_dataflow.QsaServingPolicy.gateEpiloguePrewarmSpecs(false)) |ge| {
                try pushTask(alloc, &tasks, .{ .qsa_attn_gate_epi = .{
                    .epi = ge.epi,
                    .q_stride = turbonax_qsa.qsa_unified.OUT_DIM,
                    .gate_mode = ge.gate_mode,
                    .rpt = ge.rpt,
                } });
            }
            try pushTask(alloc, &tasks, .{ .qsa_dense_sdpa_chains = .{ .plan = .plan1, .has_tree = false, .has_sep = false } });
            try pushTask(alloc, &tasks, .{ .qsa_dense_sdpa_chains = .{ .plan = .plan2, .has_tree = false, .has_sep = false } });
            try pushTask(alloc, &tasks, .{ .qsa_dense_sdpa_combine = .{
                .plan = .plan1,
                .epi = .bf16,
                .q_stride = turbonax_qsa.qsa_unified.OUT_DIM,
                .gate_mode = .pre_sigmoid_bf16,
            } });
            try pushTask(alloc, &tasks, .{ .qsa_dense_sdpa_combine = .{
                .plan = .plan2,
                .epi = .bf16,
                .q_stride = turbonax_qsa.qsa_unified.OUT_DIM,
                .gate_mode = .pre_sigmoid_bf16,
            } });
        }
        if (st.has_full_attn_hint_joined or st.has_full_attn_hint_standalone) {
            if (st.has_full_attn_hint_joined) {
                try pushTask(alloc, &tasks, .{ .qsa_prep_direct_kv = {} });
            }
            const q_strides = [_]struct { active: bool, stride: u32 }{
                .{ .active = st.has_full_attn_hint_joined, .stride = turbonax_qsa.qsa_unified.JOINED_Q_STRIDE },
                .{ .active = st.has_full_attn_hint_standalone, .stride = turbonax_qsa.qsa_unified.STANDALONE_Q_STRIDE },
            };
            for (q_strides) |qs_e| {
                if (!qs_e.active) continue;
                for ([_]u32{ turbonax_qsa.graphs.DECODE_NS_64, turbonax_qsa.graphs.DECODE_NS_65 }) |ns| {
                    try pushTask(alloc, &tasks, .{ .qsa_decode_merge_gate = .{
                        .epi = .fwht256_rot,
                        .q_stride = qs_e.stride,
                        .gate_mode = .raw_exact_exp,
                        .ns = ns,
                    } });
                }
                for (forward_dataflow.QsaServingPolicy.gateEpiloguePrewarmSpecs(true)) |ge| {
                    try pushTask(alloc, &tasks, .{ .qsa_attn_gate_epi = .{
                        .epi = ge.epi,
                        .q_stride = qs_e.stride,
                        .gate_mode = ge.gate_mode,
                        .rpt = ge.rpt,
                    } });
                }
                try pushTask(alloc, &tasks, .{ .qsa_dense_sdpa_combine = .{
                    .plan = .plan1,
                    .epi = .fwht256_rot,
                    .q_stride = qs_e.stride,
                    .gate_mode = .raw_exact_exp,
                } });
            }
            try pushTask(alloc, &tasks, .{ .qsa_dense_sdpa_chains = .{ .plan = .plan1, .has_tree = false, .has_sep = false } });
            try pushTask(alloc, &tasks, .{ .qsa_dense_sdpa_chains = .{ .plan = .plan1, .has_tree = false, .has_sep = true } });
            try pushTask(alloc, &tasks, .{ .qsa_dense_sdpa_chains = .{ .plan = .plan1, .has_tree = true, .has_sep = true } });
        }
    }

    // Epic #208 / turbonax#384 Unified HC (`HcL1UnifiedCore` M=1..8; `HcL2UnifiedCore` M=1..8 +
    // `HcL2Unified16Core` M=9..16 for HINT formats via single-owner `l2MaxKernelRows`).
    if (st.has_hc_l2_u2v) {
        var m_hc: u32 = 1;
        while (m_hc <= turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) : (m_hc += 1) {
            for ([_]bool{ false, true }) |with_inj| {
                for ([_]bool{ false, true }) |with_write| {
                    try pushTask(alloc, &tasks, .{ .hc_l1_unified = .{ .quant = .hint8, .with_write = with_write, .with_inj = with_inj, .m = m_hc } });
                }
            }
        }
        var m_l2: u32 = 1;
        while (m_l2 <= turbonax_hc.hc_unified.l2MaxKernelRows(.hint8)) : (m_l2 += 1) {
            for ([_]bool{ false, true }) |with_inj| {
                try pushTask(alloc, &tasks, .{ .hc_l2_unified = .{ .quant = .hint8, .with_inj = with_inj, .m = m_l2 } });
            }
        }
    }
    for ([_]turbonax_hc.HcQuant{ .hint4v2, .hint5v2, .hint6v2 }) |hq| {
        if (!st.hc_hintv2_seen.get(hq)) continue;
        var m_hc: u32 = 1;
        while (m_hc <= turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) : (m_hc += 1) {
            for ([_]bool{ false, true }) |with_inj| {
                for ([_]bool{ false, true }) |with_write| {
                    try pushTask(alloc, &tasks, .{ .hc_l1_unified = .{ .quant = hq, .with_write = with_write, .with_inj = with_inj, .m = m_hc } });
                }
            }
        }
        var m_l2: u32 = 1;
        while (m_l2 <= turbonax_hc.hc_unified.l2MaxKernelRows(hq)) : (m_l2 += 1) {
            for ([_]bool{ false, true }) |with_inj| {
                try pushTask(alloc, &tasks, .{ .hc_l2_unified = .{ .quant = hq, .with_inj = with_inj, .m = m_l2 } });
            }
        }
    }
    if (st.has_hc_unified_q8g64) {
        var m_hc: u32 = 1;
        while (m_hc <= turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) : (m_hc += 1) {
            for ([_]bool{ false, true }) |with_inj| {
                for ([_]bool{ false, true }) |with_write| {
                    try pushTask(alloc, &tasks, .{ .hc_l1_unified = .{ .quant = .q8g64, .with_write = with_write, .with_inj = with_inj, .m = m_hc } });
                }
            }
        }
        var m_l2: u32 = 1;
        while (m_l2 <= turbonax_hc.hc_unified.l2MaxKernelRows(.q8g64)) : (m_l2 += 1) {
            for ([_]bool{ false, true }) |with_inj| {
                try pushTask(alloc, &tasks, .{ .hc_l2_unified = .{ .quant = .q8g64, .with_inj = with_inj, .m = m_l2 } });
            }
        }
    }

    const runTask = struct {
        fn exec(d: qs.Device, pc: *qs.PipelineCache, t: FcTask) ExecutorError!void {
            switch (t) {
                .gemv => |g| _ = try turbonax_nax_int8.prewarmGemvFc(d, pc, g.bm, g.n, g.k, g.y_dtype),
                .hint_gemv => |g| _ = try turbonax_nax_int8.prewarmHintGemvFc(d, pc, g.fmt, g.bm, g.n, g.k, g.y_dtype),
                .hint_trunk_unpack => |fmt| try turbonax_nax_int8.prewarmHintTrunkUnpack(d, pc, fmt),
                .hint8_moe_s1 => |s1| _ = try qwen4_model.dispatch.prewarmHint8MoeDecodeS1Fc(d, pc, s1.e, s1.n, s1.k, s1.topk),
                .hint8_moe_s2 => |s2| _ = try qwen4_model.dispatch.prewarmHint8MoeDecodeS2Fc(d, pc, s2.e, s2.h, s2.i, s2.topk),
                .q4_moe_s1 => |m| _ = try qwen4_model.dispatch.prewarmQ4G64MoeDecodeS1Fc(d, pc, m.e, m.i, m.h, m.topk),
                .q4_moe_s2 => |m| _ = try qwen4_model.dispatch.prewarmQ4G64MoeDecodeS2Fc(d, pc, m.e, m.h, m.i, m.topk),
                .q8_single => |q| _ = try turbonax_nax_bf16.prewarmQ8G64Fc(d, pc, q.m_rep, q.n, q.k),
                .q8_group4_m1 => |g4| _ = try turbonax_nax_bf16.prewarmGroup4Q8G64M1Fc(d, pc, g4.k, g4.n0, g4.n1, g4.n2, g4.n3),
                .q4_row_inv => |q4| _ = try turbonax_nax_bf16.q4_row_inv.prewarmQ4RowInvFc(d, pc, .bf16, q4.n, q4.k),
                .q2_rerank_lse => |rk| _ = try turbonax_nax_int8.q2_lm_head.prewarmQ2RerankBlkLseFc(d, pc, rk.x_dtype, rk.key),
                .q2_rerank_hintv2_lse => |rk| _ = try turbonax_nax_int8.q2_lm_head.prewarmQ2RerankBlkHintV2LseFc(d, pc, rk.fmt, rk.x_dtype, rk.key),
                .dflash2_sampled_select => |spec| _ = try turbonax_dflash2.compileSampledSelectPipeline(d, pc, spec),
                .q2_wide_pass1 => |q2p| {
                    const bundles = step_kernels.Q2LmHeadPolicy.servedWidePass1BundlesForRows(q2p.max_group_rows);
                    if (q2p.is_hint_lm) {
                        for (bundles) |b| _ = try pc.getOrCompileBundle(d, b);
                    } else {
                        _ = try pc.getOrCompileBundle(d, bundles[0]);
                    }
                },
                .hint8_rot_generic => |hr| _ = try turbonax_quant.prewarmHint8RotGenericFc(d, pc, hr.k, hr.out_dtype),
                .quant_b256_generic => |k| _ = try turbonax_quant.prewarmQuantB256GenericFc(d, pc, k),
                .hc_silu_quant_rf_part => |hs| _ = try turbonax_hc.prewarmHcSiluQuantRfPartFc(d, pc, hs.with_inj, hs.sk_cnt),
                .qsa_decode_parts => |qp| _ = try turbonax_qsa.prewarmDecodePartsFc(d, pc, qp),
                .qsa_prefill_nax_i8_paired => |kp| _ = try turbonax_qsa.prewarmPrefillNaxI8PairedFc(d, pc, kp),
                .qsa_prep_idx_q => |pi| _ = try turbonax_qsa.prewarmPrepIdxQFc(d, pc, pi.rope_dims, pi.use_offset, pi.qk_s1, pi.qk_s2, pi.pos_s0),
                .qsa_select_packed => |sp| _ = try turbonax_qsa.prewarmSelectPackedFc(d, pc, sp.policy, sp.ratio),
                .moe_unified_pack => |um| _ = try turbonax_nax_int8.prewarmMoeUnifiedPack(d, pc, um.pack, um.spec),
                .hint4_prompt_pack => |fmt| if (fmt.facts().served_expert_prompt) try turbonax_nax_int8.prewarmHintPrompt(d, pc, fmt),
                .gdn_norm_gate_u_bf16 => |gk| _ = try turbonax_gdn.prewarmNormGateUnifiedBf16Fc(d, pc, gk),
                .gdn_norm_gate_u_rot => |gk| _ = try turbonax_gdn.prewarmNormGateUnifiedRotFc(d, pc, gk),
                .gdn_norm_gate_u_quant => |gk| _ = try turbonax_gdn.prewarmNormGateUnifiedQuantFc(d, pc, gk),
                .gdn_in_inline_rot => try turbonax_gdn.prewarmGdnInInlineRotM1Fc(d, pc, turbonax_gdn.gdn_unified.SUPPORTED_QKV_STRIDE, turbonax_gdn.graphs.SUPPORTED_ROT_K),
                .gdn_in_rot_first => |fmt| try turbonax_gdn.prewarmGdnInRotFirstM1Fc(d, pc, fmt, turbonax_gdn.gdn_unified.SUPPORTED_QKV_STRIDE, turbonax_gdn.graphs.SUPPORTED_ROT_K),
                .gdn_decode_1disp => |dk| _ = try turbonax_gdn.prewarmDecode1DispTl1Fc(d, pc, dk),
                .gdn_decode_1disp_pool_rot => |dk| _ = try turbonax_gdn.pool_dispatch.prewarmDecode1DispPoolRotFc(d, pc, dk),
                .gdn_decode_1disp_pool_quant => |dk| _ = try turbonax_gdn.pool_dispatch.prewarmDecode1DispPoolQuantFc(d, pc, dk),
                .gdn_step_split4_dec => |dk| _ = try turbonax_gdn.prewarmStepSplit4DecFc(d, pc, dk),
                .gdn_step_split4_ver_lin => |tl| _ = try pc.getOrCompileBundle(d, try turbonax_gdn.gdn_unified.stepVerLinBundle(tl)),
                .gdn_step_split4_ver_tree => |tl| _ = try pc.getOrCompileBundle(d, try turbonax_gdn.gdn_unified.stepVerTreeBundle(tl)),
                .gdn_lazy_verify_pool => |key| _ = try turbonax_gdn.prewarmLazyVerifyPoolRotFc(d, pc, key),
                .gdn_lazy_verify_pool_quant => |key| _ = try turbonax_gdn.prewarmLazyVerifyPoolQuantFc(d, pc, key),
                .gdn_decode_replay_pool => _ = try pc.getOrCompileBundle(d, turbonax_gdn.pool_dispatch.decodeReplayPoolBf16Bundle()),
                .qsa_decode_merge_gate => |mg| _ = try turbonax_qsa.prewarmDecodeMergeGate(d, pc, mg.epi, mg.q_stride, mg.gate_mode, mg.ns),
                .qsa_attn_gate_epi => |ge| _ = try turbonax_qsa.prewarmAttnGateEpilogue(d, pc, ge.epi, ge.q_stride, ge.gate_mode, ge.rpt),
                .qsa_dense_sdpa_chains => |dc| _ = try turbonax_qsa.prewarmDenseSdpaUnifiedChains(d, pc, dc.plan, dc.has_tree, dc.has_sep),
                .qsa_dense_sdpa_combine => |dm| _ = try turbonax_qsa.prewarmDenseSdpaUnifiedCombine(d, pc, dm.plan, dm.epi, dm.q_stride, dm.gate_mode),
                .qsa_pool_k_with_tail => |pk| _ = try turbonax_qsa.prewarmPoolKPrepWithTail(d, pc, pk.ratio, pk.rope_dims),
                .qsa_pool_k_with_tail_dyn => |pk| _ = try turbonax_qsa.prewarmPoolKPrepWithTailDyn(d, pc, pk.ratio, pk.rope_dims),
                .qsa_prep_direct_kv => _ = try pc.getOrCompileBundle(d, turbonax_qsa.qsa_unified.PREP_DIRECT_KV_KRAW_IDXQ_BUNDLE),
                .qsa_commit_requests => _ = try turbonax_qsa.many_requests.prewarmCommitRequests(d, pc),
                .qsa_score_select_requests => _ = try turbonax_qsa.many_requests.prewarmScoreSelectRequests(d, pc),
                .qsa_attention_requests => _ = try turbonax_qsa.many_requests.prewarmAttentionRequests(d, pc),
                .hc_l1_unified => |h1| _ = try turbonax_hc.prewarmHcL1UnifiedFc(d, pc, h1.quant, h1.with_write, h1.with_inj, h1.m),
                .hc_l2_unified => |h2| _ = try turbonax_hc.prewarmHcL2UnifiedFc(d, pc, h2.quant, h2.with_inj, h2.m),
            }
        }
    }.exec;

    const work_slice = tasks.items;
    const n_workers: usize = @min(work_slice.len, 8);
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

/// Registers every manifest entry compatible with `api_ver` (`entry.lang_ver <= api_ver`)
/// relabelled to `api_ver` so lookups match `quicksilver`'s `precompiled_catalog` single
/// owner (`qs.backend.effectiveMetalLangVer(dev.info.api_version)`). Entries whose minimum
/// required language version exceeds `api_ver` (e.g. Metal 4.0 NAX units on a Metal 3.2
/// device) are skipped.
pub fn registerArchiveForApiVersion(
    dev: qs.Device,
    metallib: []const u8,
    manifest: []const qs.PrecompiledEntry,
    api_ver: u32,
) qs.Error!void {
    if (api_ver == 0 or metallib.len == 0 or manifest.len == 0) return;
    var batch: [256]qs.PrecompiledEntry = undefined;
    var n: usize = 0;
    for (manifest) |entry| {
        if (entry.lang_ver > api_ver) continue;
        batch[n] = .{
            .source_sha256 = entry.source_sha256,
            .lang_ver = api_ver,
            .math_mode = entry.math_mode,
        };
        n += 1;
        if (n == batch.len) {
            try dev.registerPrecompiledLibrary(metallib, batch[0..n]);
            n = 0;
        }
    }
    if (n > 0) {
        try dev.registerPrecompiledLibrary(metallib, batch[0..n]);
    }
}

/// Registers the build-time AOT `.metallib` archive(s) (`qwen4_served.metallib`) and manifests
/// on `dev` under the device's single-owner effective Metal language version
/// (`qs.backend.effectiveMetalLangVer(dev.info.api_version)`), matching `quicksilver`'s
/// `precompiled_catalog.ensureRegistered`.
pub fn registerServedMetallib(dev: qs.Device) qs.Error!void {
    if (!served_aot.enabled) return;
    if (dev.vt.kind != .metal) return;
    if (@hasDecl(qs, "PrecompiledEntry") and @hasDecl(qs.Device, "registerPrecompiledLibrary")) {
        const api_ver = qs.backend.effectiveMetalLangVer(dev.info.api_version);
        if (api_ver == 0) return;
        for (served_aot.archives) |arch| {
            if (arch.metallib.len == 0 or arch.manifest.len == 0) continue;
            const entries: []const qs.PrecompiledEntry = @ptrCast(arch.manifest);
            try registerArchiveForApiVersion(dev, arch.metallib, entries, api_ver);
        }
    }
}

pub const SlotGpuState = forward_dataflow.SlotDataflowState;

pub const ExecutorError = qs.Error || ckpt.LoadIndexError || model_weights.LoadModelError || forward_dataflow.DataflowError || drafter_mtp.MtpError || drafter_dflash2.DFlash2Error || ple_storage.PleDiskOpenError || ple_storage.ResolveModeError || memory_plan.Error || step_kernels.GroupOptionError || draft_options.DraftOptionError || step_forms.FormTableError || error{
    /// The arenas do not have the planned size. The refusal names the part.
    MemoryPlanMismatch,
    MetalNaxUnavailable,
    UnsupportedMacos,
    HostTestWithoutGpu,
    InvalidSlot,
    InvalidDrafterWindowValue,
    InvalidTokenSpan,
    InvalidTokenCount,
    BatchTooLarge,
    MemoryBudgetExceeded,
    NoActiveVerifyCapture,
    /// A request has drafts from the last group step that it has neither committed nor given up.
    GroupStepNotCommitted,
    /// A step for several requests still runs. Nothing else runs before its `finish...`.
    GroupStepRunning,
    TokenOutOfRange,
    InvalidAcceptedCount,
    UnsupportedPartialRewind,
    InvalidRewindLength,
    TooManyGdnLayers,
    /// Slot had a speculative plain-greedy `t+1` step discarded; must reset via `free_slot` or `rewind_slot(0)`.
    SlotDiscardedPlainPipe,
    /// Caller attempted a conflicting operation while a plain-greedy pipelined step is still in flight.
    PlainPipeInFlight,
    /// GPU lazy MTP verdict disagreed with the host speculative verdict on a kept pre-draft round.
    LazyVerdictMismatch,
    /// The PLE table folder is configured and present, but cannot be read.
    PleTableUnreadable,
    /// `ple_ngram_table.sha256` is set, and `ple_ngram_table.json` is missing or its SHA-256 disagrees.
    PleTableDigestMismatch,
    OutOfMemory,
};

pub const MAX_STEP_TOKENS: u32 = 64;

/// Rows of `prefill_taps` after the DFlash2 window, for the prompt tokens after the copy of the turn (#80):
/// fewer than 192 that `turn_state.copyPoint` leaves, and the few that open the answer.
pub const TURN_TAP_ROWS: u32 = 256;
pub const MAX_PREFILL_CHUNK: u32 = route.DEFAULT_PREFILL_CHUNK;
const MIN_QSA_POOL_BLOCKS: u32 = 16;

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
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
    /// Rows of `prefill_taps` after the window: the prompt tokens after the copy of the turn (#80).
    df2_tail_rows: u32 = 0,
    df2_num_taps: u32 = 0,
    /// Requests that may draft while they decode together. 0: groups do not draft.
    draft_requests: u32 = 0,
    /// The most rows of a plain step WITHOUT drafts, fixed when the model opens (`MetalExecutor.groupRows`).
    group_rows: u32 = step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS,
    /// The most rows of a drafting/check step WITH drafts, fixed when the model opens (`MetalExecutor.draftGroupRows`).
    draft_group_rows: u32 = step_kernels.BatchGroupPolicy.DRAFT_GROUP_MAX_ROWS,
    /// Opt-in `MLX_SERVE_QWEN4_GROUP_DENSE`: fixed once when the model opens (`MetalExecutor.groupDense`).
    group_dense: step_kernels.GroupDense = .pieces,
    /// `MLX_SERVE_QWEN4_GROUP_GDN_QUANT`: fixed once when the model opens (`MetalExecutor.groupGdnQuant`).
    group_gdn_quant: bool = false,
    /// Opt-in `MLX_SERVE_QWEN4_GROUP_EXPERTS=1`: fixed once when the model opens (`MetalExecutor.groupExpertsRegdirect`).
    group_experts_regdirect: bool = false,
    /// Opt-in `MLX_SERVE_QWEN4_GROUP_Q2_HEAD=1`: fixed once when the model opens (`MetalExecutor.groupQ2Head`).
    group_q2_head: bool = false,
    /// Audited Metal `hint8` speed-border overrides resolved once at model open (`quicksilver#2455`).
    speed_borders: step_kernels.SpeedBorders = .{},
    hc_count: u32 = 4,
    hc_lowrank: u32 = 256,
    num_experts_per_tok: u32 = 8,
    hidden_size: u32 = 2048,
    /// When true (all served opens), `verify_capture`, `mtp`, `mtp_lazy`, and `dflash2_slots`
    /// are allocated ONCE process-wide (on slot 0) rather than `max_concurrent` times.
    shared_drafter_once: bool = true,

    pub fn toPoolPlaceSpec(self: SlotStateSpec) pool_blocks.PoolPlaceSpec {
        return .{
            .gdn_layers = self.gdn_layers,
            .full_attn_layers = self.full_attn_layers,
            .use_gdn_pingpong = self.use_gdn_pingpong,
            .gdn_state_f32 = self.gdn_state_f32,
            .gdn_hv = self.gdn_hv,
            .gdn_dk = self.gdn_dk,
            .conv_hist = self.conv_hist,
            .gdn_qkv_dim = self.gdn_qkv_dim,
            .num_key_value_heads = self.num_key_value_heads,
            .kv_cap = self.kv_cap,
            .head_dim = self.head_dim,
            .qsa_pool_blocks = self.qsa_pool_blocks,
            .qsa_hd = self.qsa_hd,
            .qsa_blk_sz = self.qsa_blk_sz,
            .has_ple_layer = self.has_ple_layer,
            .ple_state_len = self.ple_state_len,
            .ple_c_tot = self.ple_c_tot,
            .vocab_size = self.vocab_size,
            .has_dflash2 = self.has_dflash2,
            .df2_layers = self.df2_layers,
            .df2_hkv = self.df2_hkv,
            .df2_head_dim = self.df2_head_dim,
            .df2_ring_cap = self.df2_ring_cap,
            .df2_sliding_window = self.df2_sliding_window,
            .hc_lowrank = self.hc_lowrank,
            .num_experts_per_tok = self.num_experts_per_tok,
        };
    }

    /// Requests that draft together share their GDN checks.
    fn hasGdnRounds(self: SlotStateSpec) bool {
        return self.draft_requests > 0 and self.use_gdn_pingpong and !self.gdn_state_f32;
    }
};

pub const StateArenaSink = union(enum) {
    load: *qs.Arena,
    plan: u64,

    fn isPlan(self: *const StateArenaSink) bool {
        return self.* == .plan;
    }

    pub fn allocTensor(self: *StateArenaSink, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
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

pub fn freeSlotStateSlices(allocator: Allocator, sl: *SlotGpuState) void {
    allocator.free(sl.gdn_states);
    allocator.free(sl.gdn_conv_states);
    if (sl.gdn_states_alt) |a| allocator.free(a);
    if (sl.gdn_conv_states_alt) |a| allocator.free(a);
    allocator.free(sl.kv_k_caches);
    allocator.free(sl.kv_v_caches);
    allocator.free(sl.qsa_k_pools);
    allocator.free(sl.qsa_k_pool_q);
    allocator.free(sl.qsa_k_pool_s);
    allocator.free(sl.qsa_k_pool_q_len);
    allocator.free(sl.qsa_k_raw_tails);
    allocator.free(sl.qsa_k_tail_lens);
    allocator.free(sl.qsa_nb_cached);
    if (sl.verify_capture) |*vc| vc.deinitSlices(allocator);
}

/// Single-owner per-slot state sizing rule shared across `planStateArenaLayout`,
/// `initWithDrafterWindow`, and `buildSlotStatesWithSink`.
pub const PerSlotStateParams = struct {
    include_shared_drafter: bool,
    logits_rows: u32,
};

pub fn perSlotStateParams(spec: SlotStateSpec, slot_idx: usize) PerSlotStateParams {
    // The logits of place 0 take the rows of a step for several requests. As if all could draft: the plan can drop
    // `draft_requests` after this layout is made (`OpenPlan.dropGroupDrafts`).
    const step_rows = step_kernels.BatchGroupPolicy.stepRows(spec.group_rows, spec.draft_group_rows, spec.max_concurrent, spec.max_concurrent);
    return .{
        .include_shared_drafter = !spec.shared_drafter_once or (slot_idx == 0),
        .logits_rows = if (slot_idx == 0) @max(MAX_STEP_TOKENS, step_rows) else spec_decode.MAX_VERIFY_TOKENS,
    };
}

/// The buffers that a check step of one request writes and its commit reads. Place 0 has its own; the requests in the
/// other places borrow one of `GroupCaptures`.
pub fn buildVerifyCaptureWithSink(allocator: Allocator, sink: *StateArenaSink, spec: SlotStateSpec) ExecutorError!spec_decode.VerifyCaptureState {
    const vmax: i32 = @intCast(spec_decode.MAX_VERIFY_TOKENS);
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
    return vc_val;
}

/// The verify captures for the requests outside place 0. A request borrows one from its check step to its commit.
/// They belong to the engine and not to a pool block, so `trimEmptyExtraBlocks` cannot free them.
pub const GroupCaptures = struct {
    arena: qs.Arena,
    /// One for each request that may draft in a group (`count`).
    captures: []spec_decode.VerifyCaptureState,
    lent_to: []?u32,
    /// The target layers of all rows of the last step for several requests, for the drafter.
    taps: Taps,
    /// The new keys and values of all rows of the last check step, if `sharesQsaRows` held for it.
    qsa_rows: forward_dataflow.GroupQsaRows,
    /// Shared GDN round arena (`count(spec)` places total, not one per pool place). Pooled slots
    /// in the same `PoolBlock` whose `place_idx < count(spec)` borrow `prefixView` and share one
    /// GDN launch per layer; Block 0 and overflow slots borrow a disjoint `singleView(idx)`.
    gdn_rounds: ?forward_dataflow.GdnRounds = null,
    gdn_lent_to: []?u32 = &.{},
    gdn_lent_shared: []bool = &.{},
    gdn_shared_block: ?usize = null,
    gdn_shared_count: usize = 0,

    const Taps = [spec_decode.MAX_DFLASH2_TAPS]qs.Tensor;

    fn buildQsaRows(sink: *StateArenaSink, spec: SlotStateSpec) ExecutorError!forward_dataflow.GroupQsaRows {
        const layers: i32 = @intCast(@max(spec.full_attn_layers, 1));
        const rows: i32 = @intCast(spec.draft_group_rows);
        return .{
            .k_new = try sink.allocTensor(&.{ layers, 2 * rows * 256 }, .bfloat16),
            .v_new = try sink.allocTensor(&.{ layers, 2 * rows * 256 }, .bfloat16),
            .k_raw = try sink.allocTensor(&.{ layers, rows * 128 }, .bfloat16),
            .max_rows = rows,
        };
    }

    fn buildTaps(sink: *StateArenaSink, spec: SlotStateSpec) ExecutorError!Taps {
        var taps: Taps = undefined;
        for (taps[0..@min(@as(usize, spec.df2_num_taps), taps.len)]) |*t| {
            t.* = try sink.allocTensor(&.{ @intCast(spec.group_rows), @intCast(spec.hidden_size) }, .bfloat16);
        }
        return taps;
    }

    /// A request with a draft has at least 2 rows, bounded by `draft_group_rows`.
    pub fn count(spec: SlotStateSpec) usize {
        return @min(spec.draft_requests, spec.draft_group_rows / 2);
    }

    fn build(allocator: Allocator, sink: *StateArenaSink, spec: SlotStateSpec) ExecutorError![]spec_decode.VerifyCaptureState {
        const captures = try allocator.alloc(spec_decode.VerifyCaptureState, count(spec));
        errdefer allocator.free(captures);
        var built: usize = 0;
        errdefer for (captures[0..built]) |*vc| vc.deinitSlices(allocator);
        for (captures) |*vc| {
            vc.* = try buildVerifyCaptureWithSink(allocator, sink, spec);
            built += 1;
        }
        return captures;
    }

    fn freeCaptures(allocator: Allocator, captures: []spec_decode.VerifyCaptureState) void {
        for (captures) |*vc| vc.deinitSlices(allocator);
        allocator.free(captures);
    }

    /// The size of the arena before the rounding to pages.
    pub fn planBytes(allocator: Allocator, spec: SlotStateSpec) ExecutorError!u64 {
        var sink: StateArenaSink = .{ .plan = 0 };
        freeCaptures(allocator, try build(allocator, &sink, spec));
        _ = try buildTaps(&sink, spec);
        _ = try buildQsaRows(&sink, spec);
        const n_gdn: u32 = if (spec.hasGdnRounds()) @intCast(count(spec)) else 0;
        if (n_gdn > 0) {
            _ = try forward_dataflow.GdnRounds.init(&sink, spec.gdn_layers, n_gdn);
        }
        return sink.plan;
    }

    fn init(allocator: Allocator, ctx: *qs.Context, spec: SlotStateSpec) ExecutorError!GroupCaptures {
        var arena = try memory_plan.createArena(ctx, .slot_state, try planBytes(allocator, spec), null);
        errdefer arena.deinit();
        var sink: StateArenaSink = .{ .load = &arena };
        const captures = try build(allocator, &sink, spec);
        errdefer freeCaptures(allocator, captures);
        const lent_to = try allocator.alloc(?u32, captures.len);
        errdefer allocator.free(lent_to);
        @memset(lent_to, null);
        const taps = try buildTaps(&sink, spec);
        const qsa_rows = try buildQsaRows(&sink, spec);
        const n_gdn: usize = if (spec.hasGdnRounds()) count(spec) else 0;
        const gdn_rounds: ?forward_dataflow.GdnRounds = if (n_gdn > 0)
            try forward_dataflow.GdnRounds.init(&sink, spec.gdn_layers, @intCast(n_gdn))
        else
            null;
        const gdn_lent_to = try allocator.alloc(?u32, n_gdn);
        errdefer allocator.free(gdn_lent_to);
        @memset(gdn_lent_to, null);
        const gdn_lent_shared = try allocator.alloc(bool, n_gdn);
        errdefer allocator.free(gdn_lent_shared);
        @memset(gdn_lent_shared, false);
        _ = arena.buf.wire();
        return .{
            .arena = arena,
            .captures = captures,
            .lent_to = lent_to,
            .taps = taps,
            .qsa_rows = qsa_rows,
            .gdn_rounds = gdn_rounds,
            .gdn_lent_to = gdn_lent_to,
            .gdn_lent_shared = gdn_lent_shared,
        };
    }

    fn deinit(self: *GroupCaptures, allocator: Allocator) void {
        freeCaptures(allocator, self.captures);
        allocator.free(self.lent_to);
        allocator.free(self.gdn_lent_to);
        allocator.free(self.gdn_lent_shared);
        self.arena.deinit();
    }
};

comptime {
    std.debug.assert(step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS == drafter_dflash2.MAX_BATCH_REQUESTS);
}

/// The host memory of the steps for several requests. One such step runs at a time.
pub const GroupStepMemory = struct {
    /// The lists that only one call needs, with the sizes of its step. `startWork` frees them for the next call.
    work: std.heap.ArenaAllocator,
    kept: std.heap.ArenaAllocator,
    requests: Requests,
    rows: Rows,

    /// One entry for each request of the largest step.
    const Requests = struct {
        // Of the step that runs, until its `finish...`.
        slots: []u32,
        first: []u32,
        rows: []u32,
        ring_plans: []?drafter_dflash2.DFlash2SlotState.RingWritePlan,
        gone: []bool,
        batched_meta: []forward_dataflow.BatchedRequestMeta,
        fused_commits: []MetalExecutor.FusedGroupCommitRecord,
        // Of the last outcome, until the next `finish...`.
        row_finite: []bool,
        out_gone: []bool,
        /// The `rows` of a step in which every request has one.
        ones: []u32,
    };

    /// One entry for each row of the largest step.
    const Rows = struct {
        // Of the step that runs.
        tokens: []u32,
        // Of the last outcome.
        out_tokens: []u32,
        draft_tokens: []u32,
    };

    fn create(allocator: Allocator, group_rows: u32) error{OutOfMemory}!*GroupStepMemory {
        const self = try allocator.create(GroupStepMemory);
        errdefer allocator.destroy(self);
        var kept: std.heap.ArenaAllocator = .init(allocator);
        errdefer kept.deinit();
        const requests = try step_lists.alloc(Requests, kept.allocator(), step_kernels.BatchGroupPolicy.maxGroupRows(group_rows, step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS));
        const rows = try step_lists.alloc(Rows, kept.allocator(), group_rows);
        @memset(requests.ones, 1);
        self.* = .{ .work = .init(allocator), .kept = kept, .requests = requests, .rows = rows };
        return self;
    }

    fn destroy(self: *GroupStepMemory, allocator: Allocator) void {
        self.work.deinit();
        self.kept.deinit();
        allocator.destroy(self);
    }

    /// Frees the lists of the last call. A step that runs holds none of them.
    fn startWork(self: *GroupStepMemory) Allocator {
        _ = self.work.reset(.retain_capacity);
        return self.work.allocator();
    }

    /// Takes the requests of a new step. Only when no step runs.
    fn takeRequests(self: *GroupStepMemory, slots: []const u32, rows: []const u32) error{InvalidShape}!forward_dataflow.GroupRows {
        const n = slots.len;
        if (rows.len != n or n > self.requests.slots.len) return error.InvalidShape;
        @memcpy(self.requests.slots[0..n], slots);
        @memcpy(self.requests.rows[0..n], rows);
        @memset(self.requests.ring_plans[0..n], null);
        @memset(self.requests.gone[0..n], false);
        return .init(self.requests.first, self.requests.rows[0..n], @intCast(self.rows.tokens.len));
    }
};

pub fn buildOneSlotStateWithSink(
    allocator: Allocator,
    sink: *StateArenaSink,
    spec: SlotStateSpec,
    slot_idx: usize,
) ExecutorError!SlotGpuState {
    if (spec.gdn_layers > forward_dataflow.SlotDataflowState.MAX_GDN_LAYERS) {
        return error.TooManyGdnLayers;
    }
    const slot_params = perSlotStateParams(spec, slot_idx);
    const include_shared_drafter = slot_params.include_shared_drafter;
    const logits_rows = slot_params.logits_rows;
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
    const qsa_pool_q_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
    errdefer allocator.free(qsa_pool_q_arr);
    const qsa_pool_s_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
    errdefer allocator.free(qsa_pool_s_arr);
    const qsa_pool_q_len = try allocator.alloc(u32, spec.full_attn_layers);
    errdefer allocator.free(qsa_pool_q_len);
    const qsa_tail_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
    errdefer allocator.free(qsa_tail_arr);
    const qsa_tail_lens = try allocator.alloc(u32, spec.full_attn_layers);
    errdefer allocator.free(qsa_tail_lens);
    const qsa_nb_arr = try allocator.alloc(u32, spec.full_attn_layers);
    errdefer allocator.free(qsa_nb_arr);
    @memset(qsa_pool_q_len, 0);
    @memset(qsa_tail_lens, 0);
    @memset(qsa_nb_arr, 0);

    const gdn_dt: qs.DType = if (spec.gdn_state_f32) .float32 else .bfloat16;
    for (gdn_arr, conv_arr, 0..) |*st, *cs, li| {
        // Match plugin `MLX_SERVE_GDN_STATE_F32=0` (BF16 SSM state by default; F32 opt-in) so
        // prefill `wy_state_out_v6_dv8_bf16` and decode `gdn_step_split4_dec_bf16_tl{1,8}`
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
    for (kvk_arr, kvv_arr, qsa_arr, qsa_pool_q_arr, qsa_pool_s_arr, qsa_tail_arr) |*kc, *vc, *kp, *kpq, *kps, *kt| {
        // KV/QSA caches are strictly indexed up to `kv_pos` / `qsa_nb_cached` / `qsa_k_tail_lens`;
        // do not zero the 640 MB tail at startup or slot reset (proven by NaN-tail parity test).
        kc.* = try sink.allocTensor(&.{ 1, @intCast(spec.num_key_value_heads), @intCast(spec.kv_cap), @intCast(spec.head_dim) }, .bfloat16);
        vc.* = try sink.allocTensor(&.{ 1, @intCast(spec.num_key_value_heads), @intCast(spec.kv_cap), @intCast(spec.head_dim) }, .bfloat16);
        kp.* = try sink.allocTensor(&.{ @intCast(spec.qsa_pool_blocks), @intCast(spec.qsa_hd) }, .bfloat16);
        kpq.* = try sink.allocTensor(&.{ @intCast(spec.qsa_pool_blocks), @intCast(spec.qsa_hd) }, .int8);
        kps.* = try sink.allocTensor(&.{@intCast(spec.qsa_pool_blocks)}, .float32);
        kt.* = try sink.allocTensor(&.{ @intCast(spec.qsa_blk_sz), @intCast(spec.qsa_hd) }, .bfloat16);
    }
    var ple_cs: ?qs.Tensor = null;
    var ple_cs_alt: ?qs.Tensor = null;
    if (spec.has_ple_layer) {
        const pcs = try sink.allocTensor(&.{ 1, @intCast(spec.ple_state_len), @intCast(spec.ple_c_tot) }, .bfloat16);
        if (!sink.isPlan()) @memset(pcs.hostSlice(u16).?, 0);
        ple_cs = pcs;
        const pcs_alt = try sink.allocTensor(&.{ 1, @intCast(spec.ple_state_len), @intCast(spec.ple_c_tot) }, .bfloat16);
        if (!sink.isPlan()) @memset(pcs_alt.hostSlice(u16).?, 0);
        ple_cs_alt = pcs_alt;
    }
    const logits_t = try sink.allocTensor(&.{ @intCast(logits_rows), @intCast(spec.vocab_size) }, .float32);
    if (!sink.isPlan()) @memset(logits_t.hostSlice(f32).?, 0.0);

    var verify_cap_opt: ?spec_decode.VerifyCaptureState = null;
    var mtp_st_opt: ?spec_decode.MtpSlotState = null;
    errdefer if (verify_cap_opt) |*vc| vc.deinitSlices(allocator);
    if (include_shared_drafter and (spec.has_mtp or spec.has_dflash2)) {
        const dmax: i32 = @intCast(spec_decode.MAX_DRAFT_TOKENS);
        const kh: i32 = @intCast(@max(spec.hc_count, 1) * spec.hidden_size);
        verify_cap_opt = try buildVerifyCaptureWithSink(allocator, sink, spec);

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

    // Double-buffered GPU scratch/control banks for sparse oQ4e lazy MTP pre-draft (~160 KiB/slot).
    var mtp_lazy_opt: ?spec_decode.MtpLazyBuffers = null;
    if (include_shared_drafter and spec.has_mtp and spec.active_route == .oq4e) {
        const hkv: i32 = @intCast(spec.num_key_value_heads);
        const hd: i32 = @intCast(spec.head_dim);
        const qhd: i32 = @intCast(spec.qsa_hd);
        const kh: i32 = @intCast(@max(spec.hc_count, 1) * spec.hidden_size);
        const nk_cap: i32 = @intCast(spec_decode.MAX_LAZY_NK_LEN);
        const max_v: i32 = @intCast(spec_decode.MAX_VERIFY_TOKENS);
        const topk_lazy: i32 = @intCast(@max(spec.num_experts_per_tok, 1));
        var banks: [2]spec_decode.MtpLazyBank = undefined;
        for (0..2) |bi| {
            banks[bi] = .{
                .nk = try sink.allocTensor(&.{ 1, hkv, nk_cap, hd }, .bfloat16),
                .nv = try sink.allocTensor(&.{ 1, hkv, nk_cap, hd }, .bfloat16),
                .kraw = try sink.allocTensor(&.{ nk_cap, qhd }, .bfloat16),
                .last_stream = try sink.allocTensor(&.{ 1, kh }, .bfloat16),
                .draft_stream = try sink.allocTensor(&.{ 1, kh }, .bfloat16),
                .draft_ids = try sink.allocTensor(&.{max_v}, .int32),
                .ctrl = try sink.allocTensor(&.{136}, .int32),
                .ancb = try sink.allocTensor(&.{max_v}, .uint32),
                .gids = try sink.allocTensor(&.{ max_v * 64 }, .int32),
                .vflags = try sink.allocTensor(&.{ max_v * 64 }, .int32),
                .draft_nonfinite = try sink.allocTensor(&.{1}, .uint32),
                .eos_ids = try sink.allocTensor(&.{@intCast(spec_decode.MAX_LAZY_EOS_IDS)}, .uint32),
                .verify_argmax = try sink.allocTensor(&.{max_v}, .int32),
                .verify_nonfinite = try sink.allocTensor(&.{1}, .uint32),
                .ple_prev_hist = try sink.allocTensor(&.{ 1, @intCast(ple_hash.MAX_NGRAM_SIZE - 1) }, .uint32),
                .part_val = try sink.allocTensor(&.{ max_v, 64 }, .float32),
                .part_idx = try sink.allocTensor(&.{ max_v, 64 }, .int32),
                .moe_id_toks = try sink.allocTensor(&.{topk_lazy}, .uint32),
            };
            if (!sink.isPlan()) {
                @memset(banks[bi].draft_ids.hostSlice(i32).?, 0);
                @memset(banks[bi].ctrl.hostSlice(i32).?, 0);
                @memset(banks[bi].ancb.hostSlice(u32).?, 1);
                @memset(banks[bi].gids.hostSlice(i32).?, 0);
                @memset(banks[bi].vflags.hostSlice(i32).?, 0);
                banks[bi].draft_nonfinite.hostSlice(u32).?[0] = 0;
                @memset(banks[bi].eos_ids.hostSlice(u32).?, 0);
                @memset(banks[bi].verify_argmax.hostSlice(i32).?, 0);
                banks[bi].verify_nonfinite.hostSlice(u32).?[0] = 0;
                @memset(banks[bi].ple_prev_hist.hostSlice(u32).?, 0);
                const mit = banks[bi].moe_id_toks.hostSlice(u32).?;
                for (0..@as(usize, @intCast(topk_lazy))) |mi| mit[mi] = @intCast(mi);
            }
        }
        mtp_lazy_opt = .{ .banks = banks };
    }

    // Tiny per-slot host-visible buffers for 1-token-ahead plain greedy decode (`qwen4#3`):
    // immutable `M = 1` constants + `[2]` ping-pong token/flag/PLE-history slots (< 2 KiB/slot).
    const lr_i: i32 = @intCast(@max(spec.hc_lowrank, 1));
    const topk_i: i32 = @intCast(@max(spec.num_experts_per_tok, 1));
    const pp_ones_lr = try sink.allocTensor(&.{ 1, lr_i }, .bfloat16);
    const pp_two_s = try sink.allocTensor(&.{1}, .bfloat16);
    const pp_qsa_pos = try sink.allocTensor(&.{1}, .int32);
    const pp_rope_probe = try sink.allocTensor(&.{ 1, 1, 1, 64 }, .float32);
    const pp_moe_ids = try sink.allocTensor(&.{topk_i}, .uint32);
    const pp_ple_params: ?qs.Tensor = if (spec.has_ple_layer)
        try sink.allocTensor(&.{81}, .int64)
    else
        null;
    var pp_tok_id: [2]qs.Tensor = undefined;
    var pp_tok_val: [2]qs.Tensor = undefined;
    var pp_nonfinite: [2]qs.Tensor = undefined;
    var pp_ple_hist: [2]qs.Tensor = undefined;
    for (0..2) |bi| {
        pp_tok_id[bi] = try sink.allocTensor(&.{1}, .int32);
        pp_tok_val[bi] = try sink.allocTensor(&.{ 1, 1 }, .float32);
        pp_nonfinite[bi] = try sink.allocTensor(&.{1}, .uint32);
        pp_ple_hist[bi] = try sink.allocTensor(&.{ 1, @intCast(ple_hash.MAX_NGRAM_SIZE - 1) }, .uint32);
    }
    if (!sink.isPlan()) {
        @memset(pp_ones_lr.hostSlice(u16).?, qs.f32ToBf16(1.0));
        pp_two_s.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);
        pp_qsa_pos.hostSlice(i32).?[0] = 0;
        const pr = pp_rope_probe.hostSlice(f32).?;
        @memset(pr[0..32], 1.0);
        @memset(pr[32..64], 0.0);
        const mit = pp_moe_ids.hostSlice(u32).?;
        for (0..@as(usize, @intCast(topk_i))) |idx| mit[idx] = @intCast(idx);
        if (pp_ple_params) |pp| @memset(pp.hostSlice(i64).?, 0);
        for (0..2) |bi| {
            pp_tok_id[bi].hostSlice(i32).?[0] = 0;
            pp_tok_val[bi].hostSlice(f32).?[0] = 0.0;
            pp_nonfinite[bi].hostSlice(u32).?[0] = 0;
            @memset(pp_ple_hist[bi].hostSlice(u32).?, 0);
        }
    }
    const plain_pipe_bufs: forward_dataflow.PlainPipeBuffers = .{
        .ones_lr = pp_ones_lr,
        .two_s = pp_two_s,
        .qsa_pos_i32 = pp_qsa_pos,
        .attn_rope_probe = pp_rope_probe,
        .moe_id_toks = pp_moe_ids,
        .ple_params = pp_ple_params,
        .ple_params_ready = false,
        .tok_id = pp_tok_id,
        .tok_val = pp_tok_val,
        .nonfinite = pp_nonfinite,
        .ple_prev_hist = pp_ple_hist,
    };

    return .{
        .gdn_states = gdn_arr,
        .gdn_conv_states = conv_arr,
        .gdn_states_alt = gdn_alt_arr,
        .gdn_conv_states_alt = conv_alt_arr,
        .gdn_buf_idx = @splat(0),
        .kv_k_caches = kvk_arr,
        .kv_v_caches = kvv_arr,
        .qsa_k_pools = qsa_arr,
        .qsa_k_pool_q = qsa_pool_q_arr,
        .qsa_k_pool_s = qsa_pool_s_arr,
        .qsa_k_pool_q_len = qsa_pool_q_len,
        .qsa_k_raw_tails = qsa_tail_arr,
        .qsa_k_tail_lens = qsa_tail_lens,
        .qsa_nb_cached = qsa_nb_arr,
        .ple_conv_state = ple_cs,
        .ple_conv_state_alt = ple_cs_alt,
        .ple_conv_buf_idx = 0,
        .ple_conv_valid = false,
        .ple_prev_toks = @splat(0),
        .ple_prev_valid = false,
        .kv_pos = 0,
        .dirty = false,
        .logits_f32 = logits_t,
        .verify_capture = verify_cap_opt,
        .mtp = mtp_st_opt,
        .plain_pipe = plain_pipe_bufs,
        .mtp_lazy = mtp_lazy_opt,
    };
}

/// Single-arena slot builder strictly for `max_concurrent == 1` (multi-slot builds must use
/// `planStateArenaLayout` + per-slot `buildOneSlotStateWithSink` so every slot owns its arena).
pub fn buildSlotStatesWithSink(
    allocator: Allocator,
    sink: *StateArenaSink,
    spec: SlotStateSpec,
) ExecutorError![]SlotGpuState {
    if (spec.max_concurrent != 1) return error.InvalidSlot;
    if (spec.gdn_layers > forward_dataflow.SlotDataflowState.MAX_GDN_LAYERS) {
        return error.TooManyGdnLayers;
    }
    const slot_states = try allocator.alloc(SlotGpuState, 1);
    errdefer allocator.free(slot_states);
    slot_states[0] = try buildOneSlotStateWithSink(allocator, sink, spec, 0);
    return slot_states;
}

pub fn buildDFlash2SlotsWithSink(
    allocator: Allocator,
    sink: *StateArenaSink,
    spec: SlotStateSpec,
) ExecutorError![]drafter_dflash2.DFlash2SlotState {
    if (!spec.has_dflash2 or spec.df2_layers == 0) return &.{};
    const count: usize = if (spec.shared_drafter_once) 1 else spec.max_concurrent;
    const out = try allocator.alloc(drafter_dflash2.DFlash2SlotState, count);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |*s| s.deinitSlices(allocator);
        allocator.free(out);
    }
    for (0..count) |si| {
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
            prefill_taps[ti] = try sink.allocTensor(&.{ @intCast(spec.df2_sliding_window + spec.df2_tail_rows), @intCast(spec.hidden_size) }, .bfloat16);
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

/// Exact open-time byte size for Block 0 (`state_arena`, 1 place + shared 1x drafter/verify-capture).
/// Extra places live in lazily allocated `pool_blocks.PoolBlock`s (`k >= 1`), never allocated at open.
pub const StateArenaLayout = struct {
    slot0_bytes: u64,
    extra_slot_bytes: u64,
    extra_slot_count: u32,
};

pub fn planStateArenaLayout(allocator: Allocator, spec: SlotStateSpec) ExecutorError!StateArenaLayout {
    if (spec.max_concurrent == 0 or spec.max_concurrent > pool_blocks.MAX_CONCURRENT_HARD_CAP) return error.InvalidSlot;
    var sink0: StateArenaSink = .{ .plan = 0 };
    var sl0 = try buildOneSlotStateWithSink(allocator, &sink0, spec, 0);
    defer freeSlotStateSlices(allocator, &sl0);
    const df2_planned = try buildDFlash2SlotsWithSink(allocator, &sink0, spec);
    defer {
        for (df2_planned) |*s| s.deinitSlices(allocator);
        if (df2_planned.len > 0) allocator.free(df2_planned);
    }
    return .{
        .slot0_bytes = sink0.plan,
        .extra_slot_bytes = 0,
        .extra_slot_count = 0,
    };
}

/// Computes the exact byte size required in a single `state_arena` for `max_concurrent == 1`
/// by delegating to the single-owner `planStateArenaLayout`.
pub fn planStateArenaBytes(allocator: Allocator, spec: SlotStateSpec) ExecutorError!u64 {
    if (spec.max_concurrent != 1) return error.InvalidSlot;
    return (try planStateArenaLayout(allocator, spec)).slot0_bytes;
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

    pub fn statusTag(self: ArenaResidencyReport) []const u8 {
        if (self.wired_count == self.total_count and self.total_count > 0) return "all_wired";
        if (self.wired_count == 0) return "unwired";
        return "partial_limit_refused";
    }
};

pub fn inspectArenaResidency(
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
    if (num_pages_u64 == 0 or num_pages_u64 > std.math.maxInt(i32)) return;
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
        try qs_ops.ops.fillU32(dev, pcache, enc, view, 0);
        return;
    }
    var view = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), &.{@intCast(count)}, .uint32);
    view.owner = t.owner;
    try qs_ops.ops.fillU32(dev, pcache, enc, view, 0);
}

fn linearOutDim(lin: model_weights.LinearTensor) u32 {
    return switch (lin) {
        .bf16 => |w| @intCast(w.shape[0]),
        inline .hint8, .hint_v2 => |h| @intCast(h.w_q.shape[0]),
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
    try shard_cache.finish();
    weights.pending_mtp_q4_len = 0;
}

/// Quantizes resident HINT8 or affine Q6-G64 `lm_head` once at load time into the pre-allocated
/// Q2-G64 buffers (`weights.lm_head_q2`) on GPU (~152 MiB for 248K vocab, ~1 ms).
pub fn executeLmHeadQ2Quant(
    ctx: *qs.Context,
    weights: *const model_weights.LoadedQwen4Weights,
) ExecutorError!void {
    const q2 = weights.lm_head_q2 orelse return;
    if (weights.lm_head == .hint8) {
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
    } else if (weights.lm_head == .hint_v2) {
        const hv2 = weights.lm_head.hint_v2;
        const pfmt = linear_dispatch.hintTrunkFormat(hv2.format) orelse return error.UnsupportedLinearLayout;
        const bundle = try turbonax_nax_int8.q2_lm_head.hintV2ToQ2BundleFor(pfmt);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginCompute();
        errdefer enc.end();
        try turbonax_nax_int8.q2_lm_head.encodeHintV2ToQ2WithPso(
            &enc,
            pso,
            .{ .format = pfmt, .n_rows = q2.vocab, .k_dim = q2.k_dim },
            hv2.w_q,
            hv2.w_m,
            hv2.w_s,
            q2.wq_q2,
            q2.ws_q2,
            q2.wb_q2,
        );
        enc.end();
        _ = try cb.commitAndWait();
    } else if (model_weights.isAffineQ6G64(weights.lm_head)) {
        const af = weights.lm_head.affine;
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginCompute();
        errdefer enc.end();
        _ = try qwen4_model.dispatch.encodeQ6G64ToQ2G64(ctx.dev, &ctx.pipelines, &enc, .{
            .w_q = af.w_q,
            .scales = af.scales,
            .biases = af.biases,
            .wq_q2 = q2.wq_q2,
            .ws_q2 = q2.ws_q2,
            .wb_q2 = q2.wb_q2,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
}

pub const GreedySpecRoundResult = struct {
    n_draft: u32,
    receipt: ?gpu_step.StepReceipt = null,
};

/// The arenas for plain decode: one for the running step, one for the step queued behind it.
pub const PLAIN_SCRATCH_ARENAS: usize = 2;
/// The arenas for sparse oQ4e lazy MTP pre-draft: one for the running draft, one for the next draft.
pub const MTP_DRAFT_ARENAS: usize = 2;

/// How many arenas a value of type `T` can own. A pointer or a slice only refers to an arena, so it counts as none.
fn arenaCount(comptime T: type) usize {
    @setEvalBranchQuota(100_000);
    if (T == qs.Arena) return 1;
    return switch (@typeInfo(T)) {
        .optional => |o| arenaCount(o.child),
        .array => |a| a.len * arenaCount(a.child),
        .@"struct" => |s| blk: {
            var n: usize = 0;
            for (s.field_types) |F| n += arenaCount(F);
            break :blk n;
        },
        else => 0,
    };
}

/// The part of the memory plan for a field of `MetalExecutor` that owns arenas. A new one does not compile without its part.
fn arenaPart(comptime field: []const u8) memory_plan.Part {
    const parts = .{
        .weights_arena = .weights,
        .ple_arena = .ple_table,
        .state_arena = .slot_state,
        .scratch_arena = .scratch,
        .plain_scratch_arenas = .plain_scratch,
        .mtp_draft_arenas = .mtp_draft,
        .dflash2 = .drafter,
        .turn = .kept_turn,
    };
    if (!@hasField(@TypeOf(parts), field)) @compileError("MetalExecutor." ++ field ++ " owns an arena: add its part of the memory plan");
    return @field(parts, field);
}

/// The arenas of an executor and their parts of the memory plan. The check at open, the startup line and the tests all read it.
pub const GpuArenas = struct {
    arenas: [arenaCount(MetalExecutor)]*const qs.Arena = undefined,
    parts: [arenaCount(MetalExecutor)]memory_plan.Part = undefined,
    len: usize = 0,

    /// Adds every arena in `owner`, a pointer to a field of the executor.
    fn addAll(self: *GpuArenas, part: memory_plan.Part, owner: anytype) void {
        const T = @typeInfo(@TypeOf(owner)).pointer.child;
        if (T == qs.Arena) {
            self.arenas[self.len] = owner;
            self.parts[self.len] = part;
            self.len += 1;
        } else switch (@typeInfo(T)) {
            .optional => if (owner.*) |*value| self.addAll(part, value),
            .array => for (owner) |*item| self.addAll(part, item),
            .@"struct" => |s| inline for (s.field_names, s.field_types) |name, F| {
                if (comptime arenaCount(F) > 0) self.addAll(part, &@field(owner, name));
            },
            else => comptime unreachable,
        }
    }

    pub fn slice(self: *const GpuArenas) []const *const qs.Arena {
        return self.arenas[0..self.len];
    }

    /// The first part whose arenas do not have the planned size, or null.
    pub fn differsFrom(self: *const GpuArenas, plan: *const memory_plan.MemoryPlan) memory_plan.Error!?memory_plan.quickplan.Mismatch {
        var reserved = plan.count();
        for (self.slice(), self.parts[0..self.len]) |arena, part| try reserved.add(part, arena.capacity());
        return plan.verify(&reserved);
    }
};

test "metal_executor: the plan check sees every arena of the executor, also a plain decode arena that the plan misses" {
    const testing = std.testing;
    const page: u64 = qs.types.APPLE_PAGE_SIZE;
    const arenaOf = struct {
        fn get(pages: usize) qs.Arena {
            var a: qs.Arena = undefined;
            a.buf.len = pages * qs.types.APPLE_PAGE_SIZE;
            return a;
        }
    }.get;
    var drafter: drafter_dflash2.DFlash2Weights = undefined;
    drafter.arena = arenaOf(7);
    var exec: MetalExecutor = .forTest(&.{});
    exec.weights_arena = arenaOf(1);
    exec.ple_arena = arenaOf(2);
    exec.state_arena = arenaOf(3);
    exec.scratch_arena = arenaOf(4);
    exec.plain_scratch_arenas = .{ arenaOf(5), arenaOf(5) };
    exec.mtp_draft_arenas = .{ arenaOf(6), arenaOf(6) };
    exec.dflash2 = drafter;
    exec.turn = .{ .arena = arenaOf(8), .state = undefined };

    var plan: memory_plan.MemoryPlan = try .init(page, true);
    try plan.add(.weights, page);
    try plan.add(.ple_table, 2 * page);
    try plan.add(.slot_state, 3 * page);
    try plan.add(.scratch, 4 * page);
    try plan.add(.plain_scratch, 5 * page);
    try plan.add(.mtp_draft, 6 * page);
    try plan.add(.drafter, 7 * page);
    const missing = (try exec.gpuArenas().differsFrom(&plan)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("plain_scratch", missing.part);

    try plan.add(.plain_scratch, 5 * page);
    const missing_mtp = (try exec.gpuArenas().differsFrom(&plan)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("mtp_draft", missing_mtp.part);

    try plan.add(.mtp_draft, 6 * page);
    const missing_turn = (try exec.gpuArenas().differsFrom(&plan)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("kept_turn", missing_turn.part);

    try plan.add(.kept_turn, 8 * page);
    try testing.expect(try exec.gpuArenas().differsFrom(&plan) == null);
    try testing.expectEqual(plan.loadBytes(), exec.allocatedGpuArenaBytes());

    exec.ple_arena = null;
    exec.mtp_draft_arenas = @splat(null);
    exec.dflash2 = null;
    exec.turn = null;
    try testing.expectEqual(5, exec.gpuArenas().len);
}

pub const MetalExecutor = struct {
    allocator: Allocator,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    context_window: u32,
    prefill_chunk: u32,
    max_concurrent: u32,
    ctx: qs.Context,
    /// The memory of this model. The arenas below have exactly the planned sizes.
    memory: memory_plan.MemoryPlan,
    weights_arena: qs.Arena,
    ple_arena: ?qs.Arena = null,
    ple_mode: ple_storage.PleMode = .cached,
    ple_choice: ?load_policy.Choice = null,
    context_choice: load_policy.ContextChoice = .{},
    ple_disk: ?*ple_storage.PleDiskTable = null,
    ple_prefetch_buf: []u16 = &.{},
    ple_prefetch_hits: u64 = 0,
    pending_chunk_ple_prefetch: ?PendingChunkPlePrefetch = null,
    ple_emb_dim: u32 = 0,
    ple_table_bytes: u64 = 0,
    ple_used_external_table: bool = false,
    state_arena: qs.Arena,
    /// Single-owner `quickbatch` ABI 6 + Pool Block memory contract computed at `open()`.
    memory_contract: pool_blocks.QuickbatchMemoryContract = .{
        .bytes_per_page = 1,
        .num_pages = 1,
        .max_batch_size = 1,
        .memory_budget_bytes = 1,
        .effective_server_budget_bytes = 0,
        .places_per_block = 0,
        .num_full_blocks = 0,
        .tail_places = 0,
        .extra_block_count = 0,
        .full_block_bytes = 0,
        .tail_block_bytes = 0,
    },
    /// Pool-block readiness, explicit `gpu_slot <-> (block, place)` map, trim & OS-refusal latch.
    pool_registry: ?pool_blocks.PoolRegistry = null,
    /// Lazily allocated extra pool blocks (`k = 1..extra_block_count`, indexed `k - 1`).
    extra_blocks: []?pool_blocks.PoolBlock = &.{},
    /// Dedicated background thread that builds/wires/prefaults extra pool blocks off the step thread.
    pool_worker: ?*pool_blocks.PoolAllocWorker = null,
    /// Wall-clock allocation time (ms) of the most recently published extra pool block.
    last_block_alloc_ms: f64 = 0.0,
    /// Optional in-flight async batched decode step (submit-before-stream pipelining).
    pending_batched: ?PendingBatchedDecode = null,
    /// Null only on struct-literal test executors: they have no steps for several requests.
    group_memory: ?*GroupStepMemory = null,
    scratch_arena: qs.Arena,
    /// Two dedicated `M = 1` decode scratch arenas alternated by `buf_idx` (`0`/`1`) for
    /// 1-token-ahead plain greedy pipelining (`qwen4#3`) so `submitPlainGreedyNext` resets
    /// `buf_idx ^ 1` (already idle from step `t - 1`) without blocking on step `t`'s arena hold.
    plain_scratch_arenas: [PLAIN_SCRATCH_ARENAS]?qs.Arena = @splat(null),
    /// Two dedicated sparse oQ4e lazy MTP pre-draft arenas (`D_N`, null on HINT8/HINT4L).
    mtp_draft_arenas: [MTP_DRAFT_ARENAS]?qs.Arena = @splat(null),
    weights: model_weights.LoadedQwen4Weights,
    dflash2: ?drafter_dflash2.DFlash2Weights = null,
    dflash2_path: ?[]u8 = null,
    dflash2_missing_path: ?[]u8 = null,
    dflash2_unsupported_reason: ?[]u8 = null,
    mtp_unsupported_reason: ?[]u8 = null,
    /// The most tokens that the MTP head drafts in one round, from the open plan.
    mtp_depth: u32 = 0,
    dflash2_slots: []drafter_dflash2.DFlash2SlotState = &.{},
    /// Slot that currently owns the shared 1x drafter (`dflash2_slots[0]`, `verify_capture`, `mtp`).
    /// `null` defaults to slot 0 when `dflash2_slots.len == 1`.
    df2_owner_slot: ?u32 = null,
    /// The slot whose prompt rows are in the prompt taps. There is one set of taps for all places.
    df2_taps_slot: u32 = 0,
    /// Made with the first extra block, off the step thread, or in a test by the first `lendVerifyCapture`. Not in the
    /// plan of the open, as the extra blocks: `liveMemoryStats` adds both.
    group_captures: ?*GroupCaptures = null,
    /// What the block worker made, until the step thread takes it (`takeBuiltCaptures`).
    built_captures: ?*GroupCaptures = null,
    /// The block worker could not make them. Also until the step thread takes it.
    captures_failed: bool = false,
    /// No memory for the captures: groups decode without drafts until the engine closes.
    group_drafts_off: bool = false,
    dflash2_tap_mode: spec_decode.DFlash2TapMode = .attn_mix,
    dflash2_layer_shift: i32 = 1,
    /// Per-executor env snapshots populated ONCE in `MetalExecutor.init()` (null on struct-literal
    /// test executors, which fall back to live env parsing so tests that mutate env vars work).
    dflash2_selector_cfg: ?drafter_dflash2.SelectorConfig = null,
    dflash2_max_draft: ?u32 = null,
    hint4l_thresholds: ?forward_dataflow.Hint4lThresholds = null,
    verify_profile_enabled: bool = false,
    commit_profile_mode: CommitProfileMode = .off,
    slot_states: []SlotGpuState,
    /// The state of the last conversation, for its next turn (#80). `trimTurnState` frees it, and the
    /// next `planTurn` allocates it again, with the size of `kept_turn` in `memory`. That size is 0
    /// with `prompt_reuse` false.
    turn: ?TurnStateArena = null,
    /// The copy that the running request makes, until its DFlash2 rings are copied too (`finishTurnRings`).
    turn_plan: ?TurnPlan = null,
    state_spec: ?SlotStateSpec = null,
    /// Open-time single-owner kernel-form lookup table (`work/row-caps/design.md` PR 1).
    /// Null only on struct-literal `forTest` executors.
    form_table: ?step_forms.FormTable = null,
    /// Single owner of load-time FC prewarm state for this executor's `ctx.pipelines` (`qwen4#208`).
    /// Set once after `warmModelFixedFcPipelines` completes on Metal; every served dispatcher
    /// receives `self.fcCache()` or `self.fcCtx()` with zero per-call `require_fc` booleans.
    fc_pipelines_prewarmed: bool = false,
    last_receipt: ?gpu_step.StepReceipt = null,
    last_runtime_compile_count: u64 = 0,
    fused_commit_draft_rounds: u64 = 0,
    step_log_count: u32 = 0,
    verify_profile_calls: u32 = 0,
    verify_ready: bool = false,
    /// Set when a call for several requests gives its work to the GPU. The caller clears it before the call. If the call
    /// fails without it, no request has changed.
    group_call_sent: bool = false,
    /// Tests only: every call for several requests with this one fails just before or just after it is sent.
    group_fault_for_test: ?struct { slot: u32, sent: bool } = null,
    /// MTP round times: measured at open (or pinned by the environment), then corrected by served rounds.
    mtp_round_costs: ?round_costs.RoundCosts = null,
    /// Single-owner in-flight plain greedy decode step queue (at most 1 step ahead: `[0]` = step `t`
    /// awaited next, `[1]` = step `t + 1` overlapped in the same Metal FIFO queue).
    pending_plain: [2]?PendingPlainStep = .{ null, null },
    pending_plain_len: usize = 0,
    /// Single-owner in-flight sparse oQ4e lazy MTP pre-draft (`D_N`), strictly read-only on live state.
    pending_mtp_lazy: ?PendingMtpLazy = null,
    /// Cumulative lazy MTP pre-draft telemetry counters (reported in `step_timing` / `spec_summary`).
    mtp_lazy_built: u64 = 0,
    mtp_lazy_kept: u64 = 0,
    mtp_lazy_boundary_refused: u64 = 0,
    /// Count of `draftStep` / `runGreedySpeculativeRound` calls on a slot that does not own the
    /// shared 1x drafter while a drafter is loaded (intended `0`-draft plain path beside a
    /// drafting slot; exposed in telemetry so lost drafter ownership never goes silent).
    drafts_skipped_not_owner: u64 = 0,
    /// Host-visible BF16 logits slice from the most recent solo plain-greedy or batched greedy step.
    /// Zero-copy view into the step's scratch arena — valid only until the next step, tests only
    /// (never expose on `engine` or `vtable`).
    last_bf16_logits_for_test: ?[]const u16 = null,
    /// Only for a test of the group step, `setPromptLogitsGroup`. 0: off.
    prompt_logits_group: u32 = 0,
    /// Counters of `#368` commit-requests, `#372` score/select-requests, `#378` attention-requests,
    /// `#375` pooled GDN decode, and `#376` GDN round launches from the most recent batched decode step (tests only).
    last_qsa_commit_requests_launches: u32 = 0,
    last_qsa_score_select_requests_launches: u32 = 0,
    last_qsa_attention_requests_launches: u32 = 0,
    last_qsa_prep_chunks_max: u32 = 0,
    last_gdn_decode_pool_launches: u32 = 0,
    last_gdn_decode_pool_quant_launches: u32 = 0,
    last_gdn_round_launches: u32 = 0,
    last_gdn_round_quant_launches: u32 = 0,
    /// Hyper connection reads of the last batched step that took all rows in one launch (tests only).
    last_group_hc_reads: u32 = 0,
    last_regdirect_moe_launches: u32 = 0,
    last_group_q2_head_used: bool = false,
    /// Planned MTP chained scratch budget (`drafter_mtp.requiredChainedScratchBytes`), retained for
    /// `#139` runtime high-water <= planned verification.
    planned_drafter_chained_scratch: u64 = 0,
    /// Running monotonic high-water mark of total live GPU bytes (Block 0 + kept turn + building +
    /// published extra blocks), updated on every allocation, refusal, turn, and trim (`1798720454088-0`).
    peak_total_bytes: std.atomic.Value(u64) = .init(0),

    /// An executor for tests without a device: no arenas, no context, no weights, and the given slots. A literal, so that
    /// a new field gets its default or does not compile. Never call `deinit` on it.
    pub fn forTest(slot_states: []SlotGpuState) MetalExecutor {
        return .{
            .allocator = undefined,
            .cfg = .{},
            .active_route = .hint8,
            .context_window = 0,
            .prefill_chunk = 0,
            .max_concurrent = 1,
            .ctx = undefined,
            .memory = undefined,
            .weights_arena = undefined,
            .state_arena = undefined,
            .scratch_arena = undefined,
            .weights = .forTest(.hint8),
            .slot_states = slot_states,
        };
    }

    pub const FusedGroupCommitRecord = struct {
        slot: u32 = 0,
        base_pos: u32 = 0,
        k_commit: u32 = 0,
        n_full: usize = 0,
        pending_nb: [128]u32 = @splat(0),
        pending_tl: [128]u32 = @splat(0),
        ple_conv_committed: bool = false,
        verified_tokens: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
        df2_plan_opt: ?drafter_dflash2.DFlash2SlotState.RingWritePlan = null,
    };

    pub const PendingBatchedDecode = struct {
        pub const Mode = enum { bf16_greedy, bf16_topk, f32_host };
        mode: Mode,
        // The lists are in `GroupStepMemory`.
        slots: []const u32,
        count: usize = 0,
        k_req: u32 = 0,
        lm_out_mode: forward_dataflow.LmHeadOutputMode = .bf16_only,
        group: forward_dataflow.GroupRows,
        /// The drafts of the requests that check some, at their rows. Only in mode `bf16_greedy`.
        tokens: []u32 = &.{},
        /// The ring positions of a request with one row after this step.
        ring_plans: []const ?drafter_dflash2.DFlash2SlotState.RingWritePlan = &.{},
        /// Requests that left the running step (`leaveGroupStep`).
        gone: []bool,
        /// Set if somebody waited for the GPU before `finish...`.
        waited: ?(qs.Error!qs.GpuTiming) = null,
        has_taps: bool = false,
        /// Optional Round `N-1` commits fused into this CB (`submitCommitDraftAndVerifyGroupGreedy`).
        fused_commits: []const FusedGroupCommitRecord = &.{},
        fused_ple_ngram: ?*const ple_hash.NgramHash = null,
        fused_qsa_commit_launches: u32 = 0,
        /// Device-produced `[B * W] i32` draft IDs + non-finite flag when Draft + Verify are fused.
        draft_ids_gpu: ?qs.Tensor = null,
        draft_nonfinite_flag: ?qs.Tensor = null,
        /// Those of `draft_ids_gpu` that were drawn with a temperature.
        sampled_drafts: ?drafter_dflash2.SampledResults = null,
        step: gpu_step.StepScope,
        meta: forward_dataflow.BatchedDecodeMeta,
        out_idx_gpu: ?qs.Tensor = null,
        out_val_gpu: ?qs.Tensor = null,
        nonfinite_flag: ?qs.Tensor = null,
        logits_bf16: ?[]const u16 = null,
        logits_f32: ?[]const f32 = null,
        q2_out_v: ?[]const f32 = null,
        t_start_ns: u64 = 0,
        t_before_commit_ns: u64 = 0,
        rt0: u64 = 0,
    };

    /// The lists are in `GroupStepMemory`, and the next `finish...` writes over them.
    pub const BatchedDecodeOutcome = struct {
        receipt: gpu_step.StepReceipt,
        count: usize,
        /// Per-row finiteness: `true` for every healthy request, `false` ONLY for row(s) with
        /// non-finite logits so healthy requests commit normally while only bad row(s) fail+reset.
        row_finite: []bool,
        /// The request left the step while it ran. It has no result, and `row_finite` is false.
        gone: []const bool,
        /// Sampled greedy token IDs for `.bf16_greedy` (valid iff `row_finite[bi]`). One for each row of the step: request
        /// `bi` has `rows[bi]` of them, after those of the requests before it.
        out_tokens: []u32,
        /// Device-drafted `[B * W]` token IDs (`[anchor, d1, ..., d_{W-1}]` per request) when
        /// produced by `submitCommitDraftAndVerifyGroupGreedy`.
        draft_tokens: []u32,
        /// `#237 B1`: Round `N` draft was non-finite; Round `N-1` commits succeeded cleanly and
        /// Round `N` verify captures were discarded without failing the requests.
        draft_aborted: bool = false,
        /// All logits of each row, only after `finishGroupStep`.
        logits: RowLogits = .{},
    };

    /// The logits of the rows of a group step. They are still in the memory of the step, and the next step writes over
    /// them. So once a newer one has begun on this thread, there are no rows here.
    pub const RowLogits = struct {
        values: Values = .{ .bf16 = &.{} },
        rows: usize = 0,
        step: u64 = 0,

        /// BF16, or F32 rounded to BF16 (`LmHeadOutputMode`).
        pub const Values = union(enum) { bf16: []const u16, f32: []const f32 };

        /// Of the newest step: its first `rows` rows.
        pub fn ofNewestStep(values: Values, rows: usize, vocab: usize) RowLogits {
            const room = switch (values) {
                inline else => |all| all.len / vocab,
            };
            return .{ .values = values, .rows = @min(rows, room), .step = gpu_step.begun };
        }

        pub fn count(self: RowLogits) usize {
            return if (self.step == gpu_step.begun) self.rows else 0;
        }

        /// Row `at` for the host. `buf` has room for one row, and the next call can write over it.
        pub fn row(self: RowLogits, at: usize, buf: []f32) ?[]const f32 {
            if (at >= self.count()) return null;
            const vocab = buf.len;
            switch (self.values) {
                .bf16 => |all| {
                    for (all[at * vocab ..][0..vocab], buf) |bits, *v| v.* = @bitCast(@as(u32, bits) << 16);
                    return buf;
                },
                .f32 => |all| return all[at * vocab ..][0..vocab],
            }
        }
    };

    pub const PendingMtpLazy = struct {
        slot: u32,
        bank_idx: u1,
        draft_step: gpu_step.StepScope,
        prev_active_len: u32,
        d_next: u32,
        p0_at_submit: u32,
        base_pos_at_submit: u32,
        /// Expected greedy verdict computed on host by `spec_decode.verifyLinearGreedy`
        /// once `V_N` completed; checked BEFORE keeping `D_N` in `submitMtpLazyCommitAndNext`.
        has_expected_verdict: bool = false,
        expected_accepted: u32 = 0,
        expected_root: u32 = 0,
    };

    pub const SubmittedMtpLazyVerify = struct {
        slot: u32,
        is_keep: bool,
        src_bank_idx: u1,
        cur_bank_idx: u1,
        n_draft: u32,
        root_token: u32,
        accepted: u32,
        k_commit: u32,
        base_pos: u32,
        n_full: usize,
        pending_nb: [128]u32,
        pending_tl: [128]u32,
        /// The request's list, which outlives the round.
        end_tokens: []const i32,
        ple_conv_committed: bool,
        mtp_commit_cursor: spec_decode.MtpCursorState,
        verify_meta: forward_dataflow.EncodedForwardMeta,
        verify_step: gpu_step.StepScope,
        prev_lazy_step: ?gpu_step.StepScope,
        next_lazy: ?PendingMtpLazy,
        t_start_ns: u64,
        encode_ms: f64,
        rt0: u64,
    };

    pub const PendingPlainStep = struct {
        slot: u32,
        buf_idx: u1,
        step: gpu_step.StepScope,
        meta: forward_dataflow.EncodedForwardMeta,
        /// Input token fed into this step (known on host for step 0; filled when step `t - 1` finishes
        /// for step `t` so `ple_prev_toks` advances with the exact fed token).
        fed_token: ?u32,
        kv_pos_at_submit: u32,
        t_submit_ns: u64,
        encode_ms: f64,
        rt_compiles_at_submit: u64,
        logits_bf16: ?[]const u16 = null,
    };

    /// Initializes the live Metal 4.0 executor from a real SafeTensors checkpoint directory.
    /// Pre-allocates weight arena, persistent per-slot state arena, and reusable scratch arena once.
    /// Single-owner open plan computed once from headers and config BEFORE any weight bytes are
    /// read or GPU arenas allocated (`work/quicksilver-bees/recipes/designs/qwen4-plan-load.md`).
    pub const PendingChunkPlePrefetch = struct {
        slot: u32,
        expected_kv_pos: u32,
        pregathered: forward_dataflow.PreGatheredPle,
    };

    /// Caller-supplied lookahead metadata for chunked `.prefill` execution.
    /// Carries the plain (unsplit) next chunk so `MetalExecutor` remains the single owner of
    /// `planPrefillSplit` (1A/1B split + skipping 1-token final-chunk async prefetch).
    pub const ChunkPleLookahead = struct {
        next_tokens: []const u32 = &.{},
        rem_after_chunk: usize = 0,
        next_emit_logits: bool = false,
    };

    pub const OpenPlan = struct {
        allocator: Allocator,
        idx: ckpt.CheckpointIndex,
        resolved_cfg: config.Config,
        active_route: route.ActiveRoute,
        resolved_ple_mode: ple_storage.PleMode = .cached,
        ple_choice: ?load_policy.Choice = null,
        context_choice: load_policy.ContextChoice = .{},
        /// The prefill chunk that `memory` is sized for. `setChunk` is the only writer.
        resolved_chunk: u32,
        /// The largest chunk whose row counts all have a kernel in this pack.
        largest_served_chunk: u32,
        /// Most rows in one MTP observe pass, and the largest size that the pack has kernels for.
        mtp_observe_rows: u32 = drafter_mtp.MIN_OBSERVE_ROWS,
        largest_served_observe_rows: u32,
        context_window: u32,
        prefix: []const u8,
        load_opts: model_weights.LoadOptions,
        /// The PLE table folder outside the checkpoint, already open.
        ext_ple_index: ?ckpt.CheckpointIndex = null,
        ext_ple_prefix: ?[]const u8 = null,
        ple_table_bytes: u64 = 0,
        /// The caller's hash with the hash tensors of the checkpoint applied. Every row it can give is in the table.
        ple_ngram: ?ple_hash.NgramHash = null,
        ple_raw_bytes: u64 = 0,
        ple_cache_mb: u32 = 0,
        ple_cache_plan: ple_storage.PleRowCache.Plan = .{},
        /// Every size that `init` allocates, and the answer of `load_bytes`.
        memory: memory_plan.MemoryPlan,
        /// GPU core count from the `DeviceProfile` used to size `scratch_peak` (single owner into step dispatch).
        planned_gpu_cores: u32 = 0,
        /// The parts of `memory` that are the same for every prefill chunk.
        fixed_memory: memory_plan.MemoryPlan,
        scratch_peak: forward_dataflow.ScratchPeak,
        mtp_keep_commit_bytes: u64,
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
        /// Several requests could draft together, but there is no memory for it.
        dropped_group_drafts: bool = false,
        /// Why the MTP head of the pack makes no drafts. Null: it does, the user turned it off, or the pack has none.
        mtp_unsupported_reason: ?[]u8 = null,
        df2_q4: bool = true,
        df2_tap_mode: spec_decode.DFlash2TapMode = .attn_mix,
        df2_layer_shift: i32 = 1,
        draft_opts: draft_options.ResolvedDraftOptions = .{},
        df2_plan: ?drafter_dflash2.DFlash2OpenPlan = null,
        /// The index that `df2_plan` was made from. Set together with it.
        df2_index: ?ckpt.CheckpointIndex = null,
        verify_ready: bool,
        state_spec: SlotStateSpec,
        state_layout: StateArenaLayout,
        /// Single-owner `quickbatch` + Pool Block memory contract computed from `memory.loadBytes()`.
        memory_contract: pool_blocks.QuickbatchMemoryContract = .{
            .bytes_per_page = 1,
            .num_pages = 1,
            .max_batch_size = 1,
            .memory_budget_bytes = 1,
            .effective_server_budget_bytes = 0,
            .places_per_block = 0,
            .num_full_blocks = 0,
            .tail_places = 0,
            .extra_block_count = 0,
            .full_block_bytes = 0,
            .tail_block_bytes = 0,
        },
        /// The largest step, without the room that the arena has above it.
        scratch_need_bytes: u64,
        drafter_chained_scratch_bytes: u64,
        has_lm_head_q2: bool = false,

        pub fn deinit(self: *OpenPlan) void {
            if (self.ext_ple_index) |*ix| ix.deinit();
            if (self.df2_index) |*ix| ix.deinit();
            self.idx.deinit();
            if (self.df2_path) |p| self.allocator.free(p);
            if (self.df2_missing_path) |p| self.allocator.free(p);
            if (self.df2_unsupported_reason) |r| self.allocator.free(r);
            if (self.mtp_unsupported_reason) |r| self.allocator.free(r);
        }

        /// Everything that depends on the prefill chunk.
        const ChunkSizes = struct {
            chunk: u32,
            memory: memory_plan.MemoryPlan,
            scratch_peak: forward_dataflow.ScratchPeak,
            mtp_observe_rows: u32,
            drafter_chained_scratch_bytes: u64,
        };

        /// Sizes the scratch arena and the read-ahead buffer of a cached PLE table for `chunk`, which is not
        /// smaller than the chunk of the plan. Reads no file and leaves the plan as it is.
        fn sizesFor(self: *const OpenPlan, chunk: u32) ExecutorError!ChunkSizes {
            var scratch_peak = self.scratch_peak;
            std.debug.assert(chunk >= scratch_peak.prefill_rows);
            var memory = self.fixed_memory;
            if (self.resolved_ple_mode == .cached and self.resolved_cfg.has_ple) {
                try memory.add(.ple_read_ahead, ple_storage.hostAllocBytes(@as(u64, chunk) * self.ple_emb_dim * @sizeOf(u16)));
            }
            // DFlash2 needs the same for every chunk. The MTP drafter reads the whole chunk behind the prompt step.
            var chained = self.drafter_chained_scratch_bytes;
            var mtp_spec: drafter_mtp.MtpScratchSpec = .{
                .cfg = self.resolved_cfg,
                .active_route = self.active_route,
                .max_prefill_chunk = chunk,
                .context_window = self.context_window,
                .sh_inter = self.sh_inter,
            };
            if (self.state_spec.has_mtp) {
                chained = drafter_mtp.requiredChainedScratchBytes(mtp_spec);
                scratch_peak.extras.after_verify = @max(chained, self.mtp_keep_commit_bytes);
                scratch_peak.extras.after_prefill = chained;
            }
            scratch_peak.extendPrefill(chunk);
            try memory.add(.scratch, scratch_peak.arenaBytes());

            // The arena is sized for observe passes of `MIN_OBSERVE_ROWS`. Longer passes are free where they fit into it.
            var mtp_observe_rows: u32 = drafter_mtp.MIN_OBSERVE_ROWS;
            if (self.state_spec.has_mtp) for (drafter_mtp.OBSERVE_ROWS) |rows| {
                if (rows > self.largest_served_observe_rows) continue;
                if (rows / 2 >= chunk) continue; // The next size also takes the whole chunk in one pass.
                mtp_spec.observe_rows = rows;
                const with_rows = drafter_mtp.requiredChainedScratchBytes(mtp_spec);
                if (!scratch_peak.fitsAfterPrefill(with_rows)) continue;
                mtp_observe_rows = rows;
                chained = with_rows;
                break;
            };
            return .{
                .chunk = chunk,
                .memory = memory,
                .scratch_peak = scratch_peak,
                .mtp_observe_rows = mtp_observe_rows,
                .drafter_chained_scratch_bytes = chained,
            };
        }

        fn setChunk(self: *OpenPlan, sizes: ChunkSizes) void {
            self.resolved_chunk = sizes.chunk;
            self.memory = sizes.memory;
            self.scratch_peak = sizes.scratch_peak;
            self.scratch_need_bytes = sizes.scratch_peak.needBytes();
            self.mtp_observe_rows = sizes.mtp_observe_rows;
            self.drafter_chained_scratch_bytes = sizes.drafter_chained_scratch_bytes;
        }

        /// Single-owner DFlash2 chained scratch + `ScratchExtras` planner used both at initial
        /// `planOpenForPleMode` and when `dropGroupDrafts` re-plans with `draft_requests = 0`.
        const DFlash2ScratchPlan = struct {
            chained_bytes: u64 = 0,
            extras: forward_dataflow.ScratchExtras = .{},
        };

        fn planDFlash2Scratch(
            dp: drafter_dflash2.DFlash2OpenPlan,
            cfg: config.Config,
            active_route: route.ActiveRoute,
            gdn_layers: u32,
            full_attn_layers: u32,
            has_ple_layer: bool,
            ple_k_size: u32,
            draft_group_rows: u32,
            max_concurrent: u32,
            draft_requests: u32,
            has_lm_head_q2: bool,
        ) DFlash2ScratchPlan {
            const stage = planDf21SyncStageBytes(if (has_ple_layer) ple_k_size else 0, drafter_dflash2.MAX_BLOCK_SIZE, 16);
            // A commit keeps what it gathers until the accepted rows are in the context.
            const commit = planDFlash2CommitBytes(cfg, active_route, gdn_layers, full_attn_layers, dp.config) +
                drafter_dflash2.maxAppendScratchBytes(dp.config, dp.scratch_forms, spec_decode.MAX_VERIFY_TOKENS);
            // The context rows go first and give their buffers back to the draft, except the
            // tiny gathered `kraw_list` kept live until QSA pool+tail runs during Selector Head.
            const kraw_keep = planDFlash2CommitKrawBytes(cfg, full_attn_layers);
            var chained: u64 = @max(
                commit,
                drafter_dflash2.maxAppendScratchBytes(dp.config, dp.scratch_forms, dp.config.maxWaitingRows()),
                kraw_keep + drafter_dflash2.maxDraftScratchBytes(dp.config, dp.scratch_forms, cfg.vocab_size),
            );
            var fused_group_rows: u32 = 0;
            if (draft_requests >= 2) {
                const grp_rows = step_kernels.BatchGroupPolicy.draftStepRows(draft_group_rows, max_concurrent, draft_requests);
                fused_group_rows = grp_rows;
                const grp_draft_scratch = drafter_dflash2.maxDraftBatchScratchBytes(dp.config, dp.scratch_forms, cfg.vocab_size, grp_rows, has_lm_head_q2);
                const grp_append_scratch = drafter_dflash2.maxAppendBatchScratchBytes(dp.config, dp.scratch_forms, grp_rows);
                const grp_commit_scratch = @as(u64, draft_requests) * planDFlash2CommitBytes(cfg, active_route, gdn_layers, full_attn_layers, dp.config);
                chained = @max(chained, grp_commit_scratch + @max(grp_append_scratch, grp_draft_scratch));
            }
            // The host tables of the commits and the draft in the same step: 1 MiB for 16 rows.
            const grp_stage: u64 = if (draft_requests >= 2) 64 * 1024 * @as(u64, draft_group_rows) else 0;
            return .{
                .chained_bytes = chained,
                .extras = .{
                    .alone = stage + chained,
                    .before_verify = stage + grp_stage,
                    .after_verify = chained,
                    .fused_group_rows = fused_group_rows,
                },
            };
        }

        /// Groups do not draft: plans the steps again without the rows or drafter scratch for it.
        fn dropGroupDrafts(self: *OpenPlan, max_concurrent: u32) ExecutorError!void {
            self.dropped_group_drafts = true;
            self.state_spec.draft_requests = 0;
            var base = self.scratch_peak.base;
            base.max_decode_batch = step_kernels.BatchGroupPolicy.stepRows(self.state_spec.group_rows, self.state_spec.draft_group_rows, max_concurrent, 0);
            var extras = self.scratch_peak.extras;
            if (self.df2_plan) |dp| {
                const sp = planDFlash2Scratch(
                    dp,
                    self.resolved_cfg,
                    self.active_route,
                    @intCast(self.state_spec.gdn_layers),
                    @intCast(self.state_spec.full_attn_layers),
                    self.has_ple_layer,
                    self.ple_k_size,
                    self.state_spec.draft_group_rows,
                    max_concurrent,
                    0,
                    self.has_lm_head_q2,
                );
                self.drafter_chained_scratch_bytes = sp.chained_bytes;
                extras = sp.extras;
            }
            self.scratch_peak = .init(base, MAX_STEP_TOKENS, extras);
            self.setChunk(try self.sizesFor(self.resolved_chunk));
        }

        /// The chunk of the plan, and the larger sizes of `route.PREFILL_CHUNKS` that the pack can run.
        pub fn servedChunks(self: *const OpenPlan, buf: *[route.PREFILL_CHUNKS.len]u32) []const u32 {
            buf[0] = self.resolved_chunk;
            var n: usize = 1;
            for (route.PREFILL_CHUNKS[1..]) |size| {
                const chunk = route.resolvePrefillChunk(size, self.context_window);
                if (chunk <= buf[n - 1]) continue;
                if (chunk > self.largest_served_chunk) break;
                buf[n] = chunk;
                n += 1;
            }
            return buf[0..n];
        }

        /// Everything of the load with this chunk. Apple GPUs use the memory of the host.
        fn needFor(self: *const OpenPlan, chunk: u32) ExecutorError!load_policy.Need {
            if (chunk == self.resolved_chunk) return .{ .gpu = self.memory.loadBytes() };
            return .{ .gpu = (try self.sizesFor(chunk)).memory.loadBytes() };
        }
    };

    /// Makes sure that the refusal text names the draft model folder, and returns `err`.
    fn refuseDraftModel(refusal_out: ?*model_weights.Refusal, dir: []const u8, err: drafter_dflash2.DFlash2Error) drafter_dflash2.DFlash2Error {
        const out = refusal_out orelse return err;
        const prev = out.*;
        if (prev.len == 0) {
            out.setFmt("qwen4 draft_model '{s}' failed to load: {s}", .{ dir, @errorName(err) });
        } else if (std.mem.indexOf(u8, prev.slice(), dir) == null) {
            out.setFmt("qwen4 draft_model '{s}': {s}", .{ dir, prev.slice() });
        }
        return err;
    }

    fn setMissingPleTableRefusal(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: *const config.Config,
        explicit_dir: ?[]const u8,
        explicit_from_env: bool,
        refusal_out: ?*model_weights.Refusal,
    ) void {
        const ple_li: u32 = cfg.ple_layer_idx orelse 1;
        if (explicit_dir) |dir| {
            const source_name: []const u8 = if (explicit_from_env) "MLX_SERVE_QWEN4_NGRAM_TABLE" else "engine_options.ngram_table";
            const clear_verb: []const u8 = if (explicit_from_env) "unset" else "clear";
            if (cfg.pleTableRepo()) |repo| {
                model_weights.Refusal.setOpt(
                    refusal_out,
                    "{s}='{s}' has no PLE ngram embedding table for ple_layer_idx={d}; download '{s}' into it or {s} {s}",
                    .{ source_name, dir, ple_li, repo, clear_verb, source_name },
                );
            } else {
                model_weights.Refusal.setOpt(
                    refusal_out,
                    "{s}='{s}' has no PLE ngram embedding table for ple_layer_idx={d}",
                    .{ source_name, dir, ple_li },
                );
            }
            return;
        }
        if (cfg.pleTableDir()) |dir| {
            if (pack_fs.pleTableLookupPaths(allocator, model_dir, dir)) |paths| {
                defer paths.deinit(allocator);
                if (cfg.pleTableRepo()) |repo| {
                    if (std.mem.eql(u8, repo, load_policy.PINNED_NGRAM_HINT4_REPO)) {
                        model_weights.Refusal.setOpt(
                            refusal_out,
                            "PLE table '{s}' not found in '{s}' or '{s}'; run `hf download {s} --revision {s} --local-dir {s}` or `qpk add -g hf://{s}@{s} --name {s}`, or set engine_options.ngram_table",
                            .{ dir, paths.inside, paths.beside, repo, load_policy.PINNED_NGRAM_HINT4_REV, paths.beside, repo, load_policy.PINNED_NGRAM_HINT4_REV, dir },
                        );
                    } else {
                        model_weights.Refusal.setOpt(
                            refusal_out,
                            "PLE table '{s}' not found in '{s}' or '{s}'; run `hf download {s} --local-dir {s}`, or set engine_options.ngram_table",
                            .{ dir, paths.inside, paths.beside, repo, paths.beside },
                        );
                    }
                } else {
                    model_weights.Refusal.setOpt(
                        refusal_out,
                        "PLE table '{s}' not found in '{s}' or '{s}'; place it there or set engine_options.ngram_table",
                        .{ dir, paths.inside, paths.beside },
                    );
                }
                return;
            } else |_| {}
        }
        model_weights.Refusal.setOpt(refusal_out, "config has PLE layers (ple_layer_idx={d}) but no PLE ngram embedding table was found", .{ple_li});
    }

    /// Opens the PLE table folder from `engine_options.ngram_table` (relative paths resolve
    /// lexically against `model_dir`, matching `draft_model`) or `MLX_SERVE_QWEN4_NGRAM_TABLE`
    /// (relative paths keep their CWD meaning from the server working directory), or else from
    /// `config.json`. Returns null if none is configured or the one from `config.json` is absent.
    /// A folder that the operator explicitly named must exist and be readable.
    fn openExternalPleIndex(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: *const config.Config,
        explicit_dir: ?[]const u8,
        explicit_from_env: bool,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!?ckpt.CheckpointIndex {
        const resolved_explicit: ?[]u8 = if (explicit_dir) |dir|
            if (explicit_from_env)
                try allocator.dupe(u8, dir)
            else
                try pack_fs.resolveDraftModelDir(allocator, model_dir, dir)
        else
            null;
        defer if (resolved_explicit) |p| allocator.free(p);
        const shown = resolved_explicit orelse cfg.pleTableDir() orelse return null;
        const open = struct {
            fn run(alloc: Allocator, explicit: ?[]const u8, model: []const u8, name: []const u8) pack_fs.Error!?pack_fs.ModelPack {
                if (explicit) |dir| return try pack_fs.ModelPack.open(alloc, dir);
                return pack_fs.openPleTable(alloc, model, name);
            }
        }.run;
        var pack = (open(allocator, resolved_explicit, model_dir, shown) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (explicit_dir != null) {
                const source_name: []const u8 = if (explicit_from_env) "MLX_SERVE_QWEN4_NGRAM_TABLE" else "engine_options.ngram_table";
                model_weights.Refusal.setOpt(refusal_out, "{s}='{s}' cannot be opened: {s}", .{ source_name, shown, @errorName(err) });
            } else {
                model_weights.Refusal.setOpt(refusal_out, "PLE table folder '{s}' cannot be opened: {s}", .{ shown, @errorName(err) });
            }
            return error.PleTableUnreadable;
        }) orelse return null;
        if (cfg.pleTableSha256()) |want_hex| {
            errdefer pack.deinit();
            const manifest_bytes = (pack.readOptional(allocator, "ple_ngram_table.json", 1024 * 1024) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                model_weights.Refusal.setOpt(
                    refusal_out,
                    "PLE table folder '{s}': cannot read ple_ngram_table.json: {s}",
                    .{ shown, @errorName(err) },
                );
                return error.PleTableUnreadable;
            }) orelse {
                model_weights.Refusal.setOpt(
                    refusal_out,
                    "PLE table folder '{s}': missing ple_ngram_table.json (required by config.json ple_ngram_table.sha256={s}...)",
                    .{ shown, want_hex[0..12] },
                );
                return error.PleTableDigestMismatch;
            };
            defer allocator.free(manifest_bytes);
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(manifest_bytes, &digest, .{});
            const got_hex = std.fmt.bytesToHex(digest, .lower);
            if (!std.mem.eql(u8, &got_hex, want_hex)) {
                model_weights.Refusal.setOpt(
                    refusal_out,
                    "PLE table folder '{s}': ple_ngram_table.json sha256 mismatch (expected {s}..., got {s}...)",
                    .{ shown, want_hex[0..12], got_hex[0..12] },
                );
                return error.PleTableDigestMismatch;
            }
        }
        var why: model_weights.Refusal = .{};
        return ckpt.indexCheckpointPack(allocator, pack, &why) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const no_weights = err == error.NoSafetensorsFound;
            // The caller has a text for an explicit folder: it may be the wrong folder.
            if (no_weights and explicit_dir != null) return null;
            model_weights.Refusal.setOpt(refusal_out, "PLE table folder '{s}' cannot be used: {s}", .{ shown, if (why.len > 0) why.slice() else @errorName(err) });
            return if (no_weights) error.MissingPleTable else error.PleTableUnreadable;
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
        return planOpenWithOptions(
            allocator,
            model_dir,
            cfg,
            active_route,
            .auto,
            null,
            context_window,
            prefill_chunk,
            route.DEFAULT_PREFILL_ROUTER,
            true,
            max_concurrent,
            memory_budget_bytes,
            0,
            ple_ngram,
            device_profile_opt,
            supports_nax,
            draft_model_path,
            refusal_out,
        );
    }

    /// `planOpen` with every engine option. Without a memory budget, `ple_mode` `auto` and the prefill
    /// chunk measure the plan against `device_memory_limit_bytes` (0 = not known); no plan is refused
    /// for that limit. `load_policy.choose` picks the PLE mode (`auto`) and the chunk (null) together.
    pub fn planOpenWithOptions(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        device_memory_limit_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!OpenPlan {
        return planOpenWithDrafterWindow(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            device_memory_limit_bytes,
            ple_ngram,
            device_profile_opt,
            supports_nax,
            draft_model_path,
            null,
            refusal_out,
        );
    }

    /// The smallest context that the startup line names as one with room for the draft model.
    const MIN_CONTEXT_HINT: u32 = 4096;

    /// The load with this budget. What it can do without is dropped: the drafts of several requests, then the draft model.
    pub const FittedPlan = struct {
        plan: OpenPlan,
        /// False: also without all that the load is over the budget. `plan` is then the smallest one.
        fits: bool,
    };

    /// The one owner of what a budget allows, for `open`, `load_bytes` and `context_for`: the server compares the bytes of
    /// the plan with its budget before it calls `open`, so all must ask with the same budget. Never refuses for memory.
    /// `drafter_window`: null or 0 is the `sliding_window` of the draft model's config, else the smaller of the two.
    ///
    /// When `context_window == 0`, chooses the largest context on `memory_plan.AUTO_CONTEXT_LADDER`
    /// (up to `memory_plan.autoContextCap(cfg)`) that fits one request within the memory limit
    /// without moving a resident PLE table to disk or lowering `prefill_chunk`. The draft model is only dropped
    /// if no context has room for it. `max_concurrent` is the most requests, and the memory that one request leaves
    /// decides how many there are (`fitRequests`).
    pub fn planFitting(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        device_memory_limit_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!FittedPlan {
        return planFittingWithGroupOptions(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            device_memory_limit_bytes,
            ple_ngram,
            device_profile_opt,
            supports_nax,
            draft_model_path,
            drafter_window,
            .{},
            refusal_out,
        );
    }

    pub fn planFittingWithGroupOptions(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        device_memory_limit_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        group_options: route.GroupEngineOptions,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!FittedPlan {
        return planFittingWithEngineOptions(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            device_memory_limit_bytes,
            ple_ngram,
            device_profile_opt,
            supports_nax,
            draft_model_path,
            drafter_window,
            group_options,
            .{},
            refusal_out,
        );
    }

    pub fn planFittingWithEngineOptions(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        device_memory_limit_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        group_options: route.GroupEngineOptions,
        draft_opts_in: draft_options.DraftEngineOptionsView,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!FittedPlan {
        try checkMaxConcurrent(max_concurrent, refusal_out);
        const limit: load_policy.MemoryLimit = .of(memory_budget_bytes, device_memory_limit_bytes);
        if (context_window > 0 and (max_concurrent == 1 or limit.bytes == 0)) {
            var fixed = try planFittingAt(
                allocator,
                model_dir,
                cfg,
                active_route,
                ple_mode_opt,
                ple_cache_mb_opt,
                context_window,
                prefill_chunk,
                prefill_router,
                prompt_reuse,
                max_concurrent,
                memory_budget_bytes,
                device_memory_limit_bytes,
                ple_ngram,
                device_profile_opt,
                supports_nax,
                draft_model_path,
                drafter_window,
                group_options,
                draft_opts_in,
                refusal_out,
            );
            fixed.plan.context_choice = .{ .context = fixed.plan.context_window, .auto = false, .why = .explicit };
            return fixed;
        }

        if (max_concurrent > 1 and limit.bytes > 0) {
            // With a context of the user, the requests may use all of the limit.
            const reserve: u64 = if (context_window == 0) route.PREFILL_CHUNK_RESERVE_BYTES else 0;
            var one = try planFittingWithEngineOptions(
                allocator,
                model_dir,
                cfg,
                active_route,
                ple_mode_opt,
                ple_cache_mb_opt,
                context_window,
                prefill_chunk,
                prefill_router,
                prompt_reuse,
                1,
                memory_budget_bytes,
                device_memory_limit_bytes,
                ple_ngram,
                device_profile_opt,
                supports_nax,
                draft_model_path,
                drafter_window,
                group_options,
                draft_opts_in,
                refusal_out,
            );
            errdefer one.plan.deinit();
            if (one.fits) try fitRequests(
                allocator,
                &one.plan,
                model_dir,
                cfg,
                active_route,
                ple_cache_mb_opt,
                prefill_router,
                prompt_reuse,
                max_concurrent,
                limit.bytes -| reserve,
                ple_ngram,
                device_profile_opt,
                supports_nax,
                draft_model_path,
                drafter_window,
                group_options,
                draft_opts_in,
            );
            return one;
        }

        const baseline_ctx: u32 = memory_plan.quickplan.contextLength(0, cfg.max_position_embeddings);
        const auto_cap: u32 = memory_plan.autoContextCap(cfg);
        if (limit.bytes == 0) {
            var fixed = try planFittingAt(
                allocator,
                model_dir,
                cfg,
                active_route,
                ple_mode_opt,
                ple_cache_mb_opt,
                baseline_ctx,
                prefill_chunk,
                prefill_router,
                prompt_reuse,
                max_concurrent,
                memory_budget_bytes,
                device_memory_limit_bytes,
                ple_ngram,
                device_profile_opt,
                supports_nax,
                draft_model_path,
                drafter_window,
                group_options,
                draft_opts_in,
                refusal_out,
            );
            fixed.plan.context_choice = .{ .context = fixed.plan.context_window, .auto = true, .why = .no_limit };
            return fixed;
        }

        // Step 1: Plan at the baseline context (32K, or model_max if smaller) without throwing on
        // budget yet, so we can step down if 32K is too large or grow up to `auto_cap` while keeping
        // the baseline `(ple_mode, prefill_chunk)` untouched. Without a budget `planFittingAt` drops nothing.
        var plan = (try planFittingAt(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            baseline_ctx,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            0,
            limit.bytes,
            ple_ngram,
            device_profile_opt,
            supports_nax,
            draft_model_path,
            drafter_window,
            group_options,
            draft_opts_in,
            refusal_out,
        )).plan;
        errdefer plan.deinit();

        const base_fits = plan.memory.loadBytes() <= limit.bytes and plan.memory.fits(memory_budget_bytes);
        if (!base_fits) {
            // Try stepping down below baseline_ctx (16K, 8K, 4K, 2K) from largest to smallest.
            var idx_rev: usize = memory_plan.AUTO_CONTEXT_LADDER.len;
            var smallest_plan: ?OpenPlan = null;
            errdefer if (smallest_plan) |*sp| sp.deinit();
            while (idx_rev > 0) {
                idx_rev -= 1;
                const cand_ctx = memory_plan.AUTO_CONTEXT_LADDER[idx_rev];
                if (cand_ctx >= baseline_ctx) continue;
                var cand = (planFittingAt(
                    allocator,
                    model_dir,
                    cfg,
                    active_route,
                    ple_mode_opt,
                    ple_cache_mb_opt,
                    cand_ctx,
                    prefill_chunk,
                    prefill_router,
                    prompt_reuse,
                    max_concurrent,
                    0,
                    limit.bytes,
                    ple_ngram,
                    device_profile_opt,
                    supports_nax,
                    draft_model_path,
                    drafter_window,
                    group_options,
                    draft_opts_in,
                    null,
                ) catch continue).plan;
                if (cand.memory.loadBytes() <= limit.bytes and cand.memory.fits(memory_budget_bytes)) {
                    errdefer cand.deinit();
                    try finalizeMemoryContract(allocator, &cand, max_concurrent, memory_budget_bytes, device_memory_limit_bytes);
                    cand.context_choice = .{
                        .context = cand.context_window,
                        .auto = true,
                        .why = .{ .step_down = .{ .need = cand.memory.loadBytes(), .limit = limit } },
                    };
                    if (smallest_plan) |*sp| sp.deinit();
                    plan.deinit();
                    return .{ .plan = cand, .fits = true };
                }
                if (smallest_plan) |*sp| sp.deinit();
                smallest_plan = cand;
            }
            if (memory_budget_bytes > 0 and plan.df2_plan != null) {
                // No context has room for the draft model, so the contexts are tried again without it.
                var without = try planFittingWithEngineOptions(
                    allocator,
                    model_dir,
                    cfg,
                    active_route,
                    ple_mode_opt,
                    ple_cache_mb_opt,
                    0,
                    prefill_chunk,
                    prefill_router,
                    prompt_reuse,
                    max_concurrent,
                    memory_budget_bytes,
                    device_memory_limit_bytes,
                    ple_ngram,
                    device_profile_opt,
                    supports_nax,
                    null,
                    drafter_window,
                    group_options,
                    draft_opts_in,
                    null,
                );
                errdefer without.plan.deinit();
                if (without.fits) without.plan.df2_unsupported_reason = try allocator.dupe(u8, "no memory for it");
                if (smallest_plan) |*sp| sp.deinit();
                plan.deinit();
                return without;
            }
            // The smallest plan, so that the caller sees the least that the load needs. Without an explicit budget no load
            // is refused.
            if (smallest_plan) |sp| {
                plan.deinit();
                plan = sp;
            }
            plan.context_choice = .{
                .context = plan.context_window,
                .auto = true,
                .why = .{ .step_down = .{ .need = plan.memory.loadBytes(), .limit = limit } },
            };
            return .{ .plan = plan, .fits = memory_budget_bytes == 0 };
        }

        try finalizeMemoryContract(allocator, &plan, max_concurrent, memory_budget_bytes, device_memory_limit_bytes);

        // Lock `(ple_mode, prefill_chunk)` from the 32K baseline so growing context never evicts a
        // resident PLE table to disk or lowers prefill_chunk.
        const locked_ple_opt: ple_storage.PleModeOption = if (plan.resolved_ple_mode == .resident) .resident else .cached;
        const locked_chunk: u32 = plan.resolved_chunk;
        const fit_ceiling: u64 = limit.bytes -| route.PREFILL_CHUNK_RESERVE_BYTES;

        var candidates: [memory_plan.AUTO_CONTEXT_LADDER.len + 1]u32 = undefined;
        var cand_len: usize = 0;
        for (memory_plan.AUTO_CONTEXT_LADDER) |c| {
            if (c > baseline_ctx and c <= auto_cap) {
                candidates[cand_len] = c;
                cand_len += 1;
            }
        }
        if (auto_cap > baseline_ctx and (cand_len == 0 or candidates[cand_len - 1] < auto_cap)) {
            candidates[cand_len] = auto_cap;
            cand_len += 1;
        }

        for (candidates[0..cand_len]) |cand_ctx| {
            var cand = (planFittingAt(
                allocator,
                model_dir,
                cfg,
                active_route,
                locked_ple_opt,
                ple_cache_mb_opt,
                cand_ctx,
                locked_chunk,
                prefill_router,
                prompt_reuse,
                max_concurrent,
                0,
                fit_ceiling,
                ple_ngram,
                device_profile_opt,
                supports_nax,
                draft_model_path,
                drafter_window,
                group_options,
                draft_opts_in,
                null,
            ) catch break).plan;
            // Never silently drop speculative decoding or shrink prefill_chunk when growing context.
            if ((plan.df2_plan != null and cand.df2_plan == null) or
                (plan.state_spec.has_mtp and !cand.state_spec.has_mtp) or
                cand.resolved_chunk < locked_chunk)
            {
                cand.deinit();
                break;
            }
            if (cand.memory.loadBytes() > fit_ceiling or !cand.memory.fits(memory_budget_bytes)) {
                cand.deinit();
                break;
            }
            // Recompute memory_contract under the real server ceiling (while preserving baseline ple_choice).
            finalizeMemoryContract(allocator, &cand, max_concurrent, memory_budget_bytes, device_memory_limit_bytes) catch {
                cand.deinit();
                break;
            };
            cand.ple_choice = plan.ple_choice;
            plan.deinit();
            plan = cand;
        }

        if (plan.context_window == auto_cap) {
            if (cfg.max_position_embeddings > 0 and cfg.max_position_embeddings < memory_plan.AUTO_MAX_CONTEXT) {
                plan.context_choice = .{ .context = plan.context_window, .auto = true, .why = .{ .model_cap = cfg.max_position_embeddings } };
            } else {
                plan.context_choice = .{ .context = plan.context_window, .auto = true, .why = .{ .auto_cap = .{
                    .cap = auto_cap,
                    .need = plan.memory.loadBytes(),
                    .limit = limit,
                    .slots = plan.memory_contract.num_pages,
                } } };
            }
        } else {
            plan.context_choice = .{ .context = plan.context_window, .auto = true, .why = .{ .memory_fit = .{
                .need = plan.memory.loadBytes(),
                .limit = limit,
                .slots = plan.memory_contract.num_pages,
            } } };
        }
        return .{ .plan = plan, .fits = true };
    }

    /// Changes `plan`, made for one request, to the plan for the largest number up to `max_concurrent` whose requests
    /// all fit into `usable_bytes`. What one request has stays: the context, the prefill chunk, the place of the PLE
    /// table and the draft model.
    ///
    /// A plan for more requests never needs less, so whether all of them fit changes only once, and the result never
    /// falls when `max_concurrent` rises. Drafts of several requests need memory too: they go only if two requests
    /// with drafts do not fit.
    fn fitRequests(
        allocator: Allocator,
        plan: *OpenPlan,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_cache_mb_opt: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        usable_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        group_options: route.GroupEngineOptions,
        draft_opts_in: draft_options.DraftEngineOptionsView,
    ) ExecutorError!void {
        // A budget of 0 would mean no limit.
        if (usable_bytes == 0) return;
        var keep_drafts = true;
        var dropped_drafts = false;
        // `plan` has room for all of its requests. More than `most` do not fit.
        var most = max_concurrent;
        var requests = max_concurrent;
        var step: u32 = 1;
        while (true) {
            const have = plan.memory_contract.num_pages;
            if (have >= most) {
                if (!keep_drafts or !dropped_drafts or have > 1) return;
                // Not even two requests fit with drafts.
                keep_drafts = false;
                most = max_concurrent;
                requests = max_concurrent;
                step = 1;
                continue;
            }
            const fitted = try planFittingAt(
                allocator,
                model_dir,
                cfg,
                active_route,
                if (plan.resolved_ple_mode == .resident) .resident else .cached,
                ple_cache_mb_opt,
                plan.context_window,
                plan.resolved_chunk,
                prefill_router,
                prompt_reuse,
                requests,
                usable_bytes,
                0,
                ple_ngram,
                device_profile_opt,
                supports_nax,
                if (plan.df2_unsupported_reason == null) draft_model_path else null,
                drafter_window,
                group_options,
                draft_opts_in,
                null,
            );
            var several = fitted.plan;
            const same = fitted.fits and
                (several.df2_plan == null) == (plan.df2_plan == null) and
                several.state_spec.has_mtp == plan.state_spec.has_mtp and
                several.resolved_chunk == plan.resolved_chunk;
            const without_drafts = keep_drafts and several.dropped_group_drafts;
            if (without_drafts) dropped_drafts = true;
            const places = several.memory_contract.num_pages;
            if (!same or without_drafts or places < requests) {
                several.deinit();
                most = requests - 1;
                step = 1;
                // With the step memory of fewer requests, at least as many places fit. Without drafts the places say
                // nothing about a plan with them, and two requests decide whether drafts are possible at all.
                const hint: u32 = if (!same) 1 else if (without_drafts) 2 else places;
                requests = if (hint > have) @min(hint, most) else have + (most - have + 1) / 2;
                continue;
            }
            requests = @min(requests +| step, most);
            step *|= 2;
            several.ple_choice = plan.ple_choice;
            several.context_choice = plan.context_choice;
            switch (several.context_choice.why) {
                inline .auto_cap, .memory_fit => |*why| {
                    why.need = several.memory.loadBytes() +| several.memory_contract.totalExtraBlockBytes();
                    why.slots = several.memory_contract.num_pages;
                },
                else => {},
            }
            if (plan.df2_unsupported_reason != null) std.mem.swap(?[]u8, &several.df2_unsupported_reason, &plan.df2_unsupported_reason);
            plan.deinit();
            plan.* = several;
        }
    }

    fn checkMaxConcurrent(max_concurrent: u32, refusal_out: ?*model_weights.Refusal) ExecutorError!void {
        if (max_concurrent >= 1 and max_concurrent <= pool_blocks.MAX_CONCURRENT_HARD_CAP) return;
        model_weights.Refusal.setOpt(
            refusal_out,
            "max_concurrent={d} is outside the supported Metal range 1..{d}",
            .{ max_concurrent, pool_blocks.MAX_CONCURRENT_HARD_CAP },
        );
        return error.InvalidSlot;
    }

    fn finalizeMemoryContract(
        allocator: Allocator,
        plan: *OpenPlan,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        device_memory_limit_bytes: u64,
    ) ExecutorError!void {
        const spec = &plan.state_spec;
        while (true) {
            plan.memory_contract = pool_blocks.planQuickbatchMemoryContract(
                spec.toPoolPlaceSpec(),
                plan.memory.loadBytes(),
                plan.memory.plan.page,
                memory_budget_bytes,
                device_memory_limit_bytes,
                0,
                max_concurrent,
                0,
                if (spec.draft_requests > 0) try GroupCaptures.planBytes(allocator, spec.*) else 0,
            );
            if (spec.draft_requests == 0 or plan.memory_contract.extra_block_count > 0) return;
            try plan.dropGroupDrafts(max_concurrent);
        }
    }

    /// `planFitting` for one context.
    fn planFittingAt(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        device_memory_limit_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        group_options: route.GroupEngineOptions,
        draft_opts_in: draft_options.DraftEngineOptionsView,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!FittedPlan {
        const requested = try ple_storage.pleModeForRoute(ple_mode_opt, active_route);
        const args = .{ allocator, model_dir, cfg, active_route, ple_cache_mb_opt, context_window, prefill_chunk, prefill_router, prompt_reuse, max_concurrent, ple_ngram, device_profile_opt, supports_nax, draft_model_path, drafter_window, group_options, draft_opts_in, refusal_out };
        const first: ple_storage.PleMode = if (requested == .cached) .cached else .resident;
        var plan = try @call(.auto, planOpenForPleMode, .{first} ++ args);
        errdefer plan.deinit();
        var on_disk: ?OpenPlan = if (requested == .auto and plan.ple_table_bytes > 0)
            try @call(.auto, planOpenForPleMode, .{ple_storage.PleMode.cached} ++ args)
        else
            null;
        defer if (on_disk) |*p| p.deinit();

        var chunk_buf: [route.PREFILL_CHUNKS.len]u32 = undefined;
        chunk_buf[0] = plan.resolved_chunk;
        const chunks: []const u32 = if (prefill_chunk == null) plan.servedChunks(&chunk_buf) else chunk_buf[0..1];
        var costs: [route.PREFILL_CHUNKS.len]load_policy.ChunkCost = undefined;
        for (chunks, costs[0..chunks.len]) |chunk, *cost| {
            // With one plan, `choose` reads only the need of its mode.
            const need = try plan.needFor(chunk);
            cost.* = .{ .chunk = chunk, .in_memory = need, .on_disk = if (on_disk) |*p| try p.needFor(chunk) else need };
        }
        const choice = load_policy.choose(.{
            .ple_mode = requested,
            .table_bytes = plan.ple_table_bytes,
            .chunks = costs[0..chunks.len],
            .gpu_limit = .of(memory_budget_bytes, device_memory_limit_bytes),
        });
        if (choice.mode != first) std.mem.swap(OpenPlan, &plan, &on_disk.?);
        if (choice.chunk > plan.resolved_chunk) plan.setChunk(try plan.sizesFor(choice.chunk));
        plan.ple_choice = choice;

        // The budget check includes the drafter and the PLE cache, and comes before any allocation
        // or weight read (P09, P10, R3).
        if (!plan.memory.fits(memory_budget_bytes) and plan.state_spec.draft_requests > 0) try plan.dropGroupDrafts(max_concurrent);
        if (plan.memory.fits(memory_budget_bytes)) {
            // The captures of the requests that draft together come with the first extra block. If there is no room for
            // both, a second request is worth more than its drafts.
            try finalizeMemoryContract(allocator, &plan, max_concurrent, memory_budget_bytes, device_memory_limit_bytes);
            return .{ .plan = plan, .fits = true };
        }

        if (plan.df2_plan == null) return .{ .plan = plan, .fits = false };

        // If only the draft model is too much, the model opens without it, and the startup line says why.
        var without = try planFittingAt(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            device_memory_limit_bytes,
            ple_ngram,
            device_profile_opt,
            supports_nax,
            null,
            drafter_window,
            group_options,
            draft_opts_in,
            null,
        );
        errdefer without.plan.deinit();
        if (without.fits) {
            // The smallest plan for each context: the table on disk if the engine may choose that.
            const smallest: ple_storage.PleMode = if (requested == .auto and plan.ple_table_bytes > 0) .cached else first;
            var smaller = args;
            smaller[args.len - 1] = null;
            var context = context_window / 2;
            const fits = while (context >= MIN_CONTEXT_HINT) : (context /= 2) {
                smaller[5] = context;
                var with = try @call(.auto, planOpenForPleMode, .{smallest} ++ smaller);
                defer with.deinit();
                if (with.state_spec.draft_requests > 0) try with.dropGroupDrafts(max_concurrent);
                if (with.memory.fits(memory_budget_bytes)) break true;
            } else false;
            without.plan.df2_unsupported_reason = if (fits)
                try std.fmt.allocPrint(allocator, "no memory for it; --context {d} fits", .{context})
            else
                try allocator.dupe(u8, "no memory for it");
        }
        plan.deinit();
        return without;
    }

    /// The plan of `open`: `planFitting`, or a refusal with the sizes of the smallest plan.
    pub fn planOpenWithDrafterWindow(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        device_memory_limit_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!OpenPlan {
        return planOpenWithGroupOptions(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            device_memory_limit_bytes,
            ple_ngram,
            device_profile_opt,
            supports_nax,
            draft_model_path,
            drafter_window,
            .{},
            refusal_out,
        );
    }

    pub fn planOpenWithGroupOptions(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        device_memory_limit_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        group_options: route.GroupEngineOptions,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!OpenPlan {
        return planOpenWithEngineOptions(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            device_memory_limit_bytes,
            ple_ngram,
            device_profile_opt,
            supports_nax,
            draft_model_path,
            drafter_window,
            group_options,
            .{},
            refusal_out,
        );
    }

    pub fn planOpenWithEngineOptions(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        device_memory_limit_bytes: u64,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        group_options: route.GroupEngineOptions,
        draft_opts_in: draft_options.DraftEngineOptionsView,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!OpenPlan {
        const fitted = try planFittingWithEngineOptions(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            device_memory_limit_bytes,
            ple_ngram,
            device_profile_opt,
            supports_nax,
            draft_model_path,
            drafter_window,
            group_options,
            draft_opts_in,
            refusal_out,
        );
        var plan = fitted.plan;
        if (fitted.fits) {
            if (plan.dropped_group_drafts) std.log.warn("qwen4: no memory for the drafts of several requests, they decode without", .{});
            return plan;
        }
        defer plan.deinit();
        if (context_window == 0) {
            // No context fits. The refusal names the default one.
            return planOpenWithEngineOptions(
                allocator,
                model_dir,
                cfg,
                active_route,
                ple_mode_opt,
                ple_cache_mb_opt,
                memory_plan.quickplan.contextLength(0, cfg.max_position_embeddings),
                prefill_chunk,
                prefill_router,
                prompt_reuse,
                max_concurrent,
                memory_budget_bytes,
                device_memory_limit_bytes,
                ple_ngram,
                device_profile_opt,
                supports_nax,
                draft_model_path,
                drafter_window,
                group_options,
                draft_opts_in,
                refusal_out,
            );
        }

        // Name the setting of the user that makes the load too large, with a value that fits. Each try drops the same
        // things as the plan itself.
        var advice_buf: [96]u8 = undefined;
        var advice: []const u8 = "";
        for ([_]struct { drop_mode: bool, drop_chunk: bool }{
            .{ .drop_mode = true, .drop_chunk = false },
            .{ .drop_mode = false, .drop_chunk = true },
            .{ .drop_mode = true, .drop_chunk = true },
        }) |t| {
            if (t.drop_mode and ple_mode_opt != .resident) continue;
            if (t.drop_chunk and prefill_chunk == null) continue;
            var tried = planFittingAt(
                allocator,
                model_dir,
                cfg,
                active_route,
                if (t.drop_mode) .cached else ple_mode_opt,
                ple_cache_mb_opt,
                context_window,
                if (t.drop_chunk) null else prefill_chunk,
                prefill_router,
                prompt_reuse,
                1,
                memory_budget_bytes,
                device_memory_limit_bytes,
                ple_ngram,
                device_profile_opt,
                supports_nax,
                draft_model_path,
                drafter_window,
                group_options,
                draft_opts_in,
                null,
            ) catch continue;
            defer tried.plan.deinit();
            if (!tried.fits) continue;
            advice = (if (!t.drop_chunk)
                std.fmt.bufPrint(&advice_buf, " (ple_mode=cached fits)", .{})
            else if (!t.drop_mode)
                std.fmt.bufPrint(&advice_buf, " (prefill_chunk={d} fits)", .{tried.plan.resolved_chunk})
            else
                std.fmt.bufPrint(&advice_buf, " (ple_mode=cached with prefill_chunk={d} fits)", .{tried.plan.resolved_chunk})) catch "";
            break;
        }
        const gib: f64 = 1024.0 * 1024.0 * 1024.0;
        const needed_bytes = plan.memory.loadBytes();
        var pack_hint_buf: [160]u8 = undefined;
        var pack_hint: []const u8 = "";
        if (advice.len == 0) {
            const ple_in_weights = (active_route == .oq4e) or (plan.ext_ple_index == null and plan.ple_table_bytes > 0 and plan.resolved_ple_mode == .resident);
            const non_weight = needed_bytes -| plan.memory.bytes(.weights);
            if (load_policy.suggestSmallerPack(
                &load_policy.RECOMMENDED_PACKS,
                plan.memory.bytes(.weights),
                non_weight,
                ple_in_weights,
                plan.ple_table_bytes,
                ple_mode_opt == .resident,
                memory_budget_bytes,
            )) |smaller| {
                pack_hint = std.fmt.bufPrint(&pack_hint_buf, "; try smaller pack {s} (qpk install -g --weight {s})", .{ smaller.name, smaller.name }) catch "";
            } else if (needed_bytes >= (@as(u64, 10) << 30)) {
                pack_hint = "; even the smallest pack (Qwen4-35B-A3B-HINT4-E2-P4) needs more memory";
            }
        }
        model_weights.Refusal.setOpt(
            refusal_out,
            "memory budget exceeded for ctx={d} slots={d} chunk={d}{s}: needed={d} ({d:.2} GiB; {f}) > budget={d} ({d:.2} GiB){s}",
            .{
                context_window,
                max_concurrent,
                plan.resolved_chunk,
                advice,
                needed_bytes,
                @as(f64, @floatFromInt(needed_bytes)) / gib,
                plan.memory,
                memory_budget_bytes,
                @as(f64, @floatFromInt(memory_budget_bytes)) / gib,
                pack_hint,
            },
        );
        return error.MemoryBudgetExceeded;
    }

    /// The load plan for one PLE mode, without a memory check. If `prefill_chunk` is null, it is
    /// sized for the smallest chunk, and `OpenPlan.setChunk` may take a larger one.
    fn planOpenForPleMode(
        ple_mode: ple_storage.PleMode,
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        device_profile_opt: ?turbonax_nax_bf16.affine_matmul.DeviceProfile,
        supports_nax: bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        group_options: route.GroupEngineOptions,
        draft_opts_in: draft_options.DraftEngineOptionsView,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!OpenPlan {
        // First of all: the code below multiplies and divides by these values.
        if (served_model.firstUnserved(&cfg)) |unserved| {
            model_weights.Refusal.setOpt(refusal_out, "config.json: {f}", .{unserved});
            return error.ModelValueNotServed;
        }
        try checkMaxConcurrent(max_concurrent, refusal_out);
        const first_chunk: u32 = route.resolvePrefillChunk(prefill_chunk, context_window);
        const profile: turbonax_nax_bf16.affine_matmul.DeviceProfile = device_profile_opt orelse .{ .arch_size = 'd', .gpu_cores = 80 };

        // 1. Read every environment/runtime setting ONCE so plan and load never split (P22).
        var group_why: []const u8 = "";
        const group_opts = step_kernels.resolveGroupOptions(active_route, group_options, &group_why) catch |err| {
            model_weights.Refusal.setOpt(refusal_out, "{s}", .{group_why});
            return err;
        };
        var draft_why: []const u8 = "";
        const resolved_draft = draft_options.resolveDraftLoadOptions(active_route, draft_opts_in, &draft_why) catch |err| {
            model_weights.Refusal.setOpt(refusal_out, "{s}", .{draft_why});
            return err;
        };
        const mtp_q4_enabled = resolved_draft.mtpQ4Enabled();
        const mtp_requested = resolved_draft.mtp_depth_requested;
        var mtp_depth = resolved_draft.mtp_depth;
        const df2_tap_mode = spec_decode.DFlash2TapMode.fromEnv();
        const df2_layer_shift = spec_decode.DFlash2TapMode.layerShiftFromEnv();
        const df2_q4 = resolved_draft.dflash2_q4;
        var df2_path_owned: ?[]u8 = try route.resolveDraftModelPath(allocator, model_dir, draft_model_path);
        errdefer if (df2_path_owned) |p| allocator.free(p);
        var df2_missing_path_owned: ?[]u8 = null;
        errdefer if (df2_missing_path_owned) |p| allocator.free(p);
        var df2_unsupported_reason_owned: ?[]u8 = null;
        errdefer if (df2_unsupported_reason_owned) |r| allocator.free(r);
        var mtp_unsupported_reason_owned: ?[]u8 = null;
        errdefer if (mtp_unsupported_reason_owned) |r| allocator.free(r);

        var idx = try ckpt.indexCheckpointDirWithRefusal(allocator, model_dir, refusal_out);
        errdefer idx.deinit();

        // 2. Resolve norm convention ONCE with a single 4 KiB read when `.unknown` (P21).
        const prefix = model_weights.probeModelPrefix(&idx) orelse return error.MissingModelPrefix;
        var resolved_cfg = cfg;
        if (resolved_cfg.norm_convention == .unknown) {
            resolved_cfg.norm_convention = try model_weights.resolveNormConvention(&idx, prefix, cfg);
        }
        const load_opts: model_weights.LoadOptions = .{
            .mtp_q4_enabled = mtp_q4_enabled,
            .load_ple_table_resident = (ple_mode == .resident),
            .norm_convention_override = resolved_cfg.norm_convention,
            .prefill_router = prefill_router,
            .group_hc = group_opts.hc,
        };
        var plan_load_opts = load_opts;
        plan_load_opts.refusal = refusal_out;

        // 3. Plan target weights + kernel servability + plain dtypes + embed shape + P30 + P32.
        var planned_w = try model_weights.planServableWeightsDetailed(allocator, &idx, resolved_cfg, active_route, null, .{
            .profile = profile,
            .max_rows = @max(first_chunk, MAX_STEP_TOKENS),
        }, plan_load_opts);
        defer planned_w.deinit();
        const weights = &planned_w.weights;
        // A larger chunk can have row counts without a kernel, or that need more split-K scratch than
        // there is. Then the plan takes a smaller chunk; it does not refuse the pack.
        var largest_served_chunk = first_chunk;
        if (prefill_chunk == null) for (route.PREFILL_CHUNKS) |size| {
            const chunk = route.resolvePrefillChunk(size, context_window);
            if (chunk <= largest_served_chunk) continue;
            if (!try model_weights.servesRows(weights, resolved_cfg, .{ .profile = profile, .max_rows = chunk })) break;
            largest_served_chunk = chunk;
        };
        // The Metal routes run only on Apple GPUs, which use the memory of the host.
        var memory: memory_plan.MemoryPlan = try .init(qs.types.APPLE_PAGE_SIZE, true);

        // Single-owner GDN state precision from the recognised trunk format (#98).
        const detected_trunk = try model_weights.detectTrunkFormatFromWeights(weights, refusal_out);
        resolved_cfg.gdn_state_f32 = config.gdnStateF32ForTrunk(detected_trunk);

        // 4. External PLE table planning via `mw.planWrappedPleTableAny` (P06), P07 missing-table
        //    refusal, and P08 hash override header validation — all BEFORE reading any weights.
        var ext_ple_index: ?ckpt.CheckpointIndex = null;
        errdefer if (ext_ple_index) |*ix| ix.deinit();
        var ext_ple_prefix: ?[]const u8 = null;
        if (resolved_cfg.has_ple and !weights.ple_has_table) {
            ext_ple_index = try openExternalPleIndex(allocator, model_dir, &resolved_cfg, resolved_draft.ngram_table, resolved_draft.ngram_table_from_env, refusal_out);
            if (ext_ple_index) |*ext_idx| {
                var lb_ext: [256]u8 = undefined;
                var lb_own: [256]u8 = undefined;
                const ple_li: u32 = resolved_cfg.ple_layer_idx orelse 1;
                const own_base = std.fmt.bufPrint(&lb_own, "{s}.layers.{d}", .{ weights.prefix, ple_li }) catch return error.MissingPleTable;
                const ext_prefixes = [_][]const u8{ weights.prefix, "model.language_model", "language_model.model", "model" };
                for (ext_prefixes) |epfx| {
                    const lbase = std.fmt.bufPrint(&lb_ext, "{s}.layers.{d}", .{ epfx, ple_li }) catch continue;
                    if (try mw.planWrappedPleTableAnyForConfig(ext_idx, lbase, resolved_cfg, refusal_out)) |res| {
                        // The scale goes to the weights arena, after everything from the checkpoint.
                        var sink = model_weights.WeightSink.forPlanFrom(planned_w.planned_bytes, refusal_out);
                        try weights.takePleTable(&sink, res, false, &.{ .{ .idx = ext_idx, .layer_base = lbase }, .{ .idx = &idx, .layer_base = own_base } });
                        planned_w.planned_bytes = sink.planOffset();
                        if (ple_mode == .resident) try memory.add(.ple_table, res.table.nbytes());
                        ext_ple_prefix = epfx;
                        break;
                    }
                }
            }
        }
        try memory.add(.weights, planned_w.planned_bytes);
        const ple_table_bytes = weights.ple_table_bytes;
        const ple_total_rows = weights.ple_total_rows;
        const ple_raw_bytes = weights.ple_raw_bytes;
        const ple_format = weights.ple_format;
        const ple_row_bytes = weights.ple_row_bytes;
        const has_ple_table = weights.ple_has_table;
        if (resolved_cfg.has_ple and !has_ple_table) {
            setMissingPleTableRefusal(allocator, model_dir, &resolved_cfg, resolved_draft.ngram_table, resolved_draft.ngram_table_from_env, refusal_out);
            return error.MissingPleTable;
        }
        const ple_n_heads: u32 = if (ple_ngram) |nh| nh.n_heads else @max(resolved_cfg.ple.heads_per_ngram * @max(resolved_cfg.ple.ngram_size -| 1, 1), 1);
        const ple_ngram_size: u32 = if (ple_ngram) |nh| nh.ngram_size else @max(resolved_cfg.ple.ngram_size, 2);
        var resolved_ple_ngram: ?ple_hash.NgramHash = if (ple_ngram) |nh| nh.* else null;
        if (resolved_cfg.has_ple) {
            var lb: [256]u8 = undefined;
            const ple_li: u32 = resolved_cfg.ple_layer_idx orelse 1;
            const lbase = std.fmt.bufPrint(&lb, "{s}.layers.{d}", .{ weights.prefix, ple_li }) catch return error.InvalidPleHashOverride;
            if (resolved_ple_ngram) |*nh| {
                try model_weights.maybeOverridePleHash(&idx, lbase, nh, refusal_out);
                try model_weights.requirePleHashInTable(nh, ple_total_rows, refusal_out);
            } else try model_weights.validatePleHashOverride(&idx, lbase, ple_ngram_size, ple_n_heads, refusal_out);
        }

        // 5. Infer exact geometry from planned weight headers (no data read). `planServableWeightsDetailed`
        //    has checked the tensors of the linear attention layers against these sizes.
        const gdn_hv = served_model.GDN_VALUE_HEADS;
        const gdn_hk = served_model.GDN_KEY_HEADS;
        const gdn_dk = served_model.GDN_HEAD_DIM;
        const gdn_qkv_dim = served_model.GDN_QKV_DIM;
        const gdn_conv_k = served_model.GDN_CONV_TAPS;
        var sh_inter: u32 = @max(resolved_cfg.shared_expert_intermediate_size, resolved_cfg.moe_intermediate_size);
        var ple_emb_dim: u32 = resolved_cfg.hidden_size;
        var ple_k_size: u32 = @max(resolved_cfg.ple_conv_kernel, 2);
        var has_ple_layer = resolved_cfg.has_ple;
        for (weights.layers, 0..) |lw, li| {
            sh_inter = linearOutDim(lw.moe.shared_gate);
            if (forward_dataflow.unifiedMoePackFault(&lw.moe, resolved_cfg, @intCast(sh_inter))) |why| {
                const shared = lw.moe.shared_down;
                if (shared == .hint_v2) {
                    model_weights.Refusal.setOpt(refusal_out, "layer {d}: {s} (experts {s}, shared expert {s})", .{ li, why, resolved_cfg.hint8.expert_format.jsonName(), shared.hint_v2.format.jsonName() });
                } else model_weights.Refusal.setOpt(refusal_out, "layer {d}: {s}", .{ li, why });
                return error.UnsupportedLinearLayout;
            }
            if (lw.ple) |pw| {
                has_ple_layer = true;
                ple_k_size = @intCast(pw.conv_w.shape[1]);
                ple_emb_dim = switch (pw.key_proj) {
                    .bf16 => |w| @intCast(w.shape[1]),
                    .hint8 => |h8| @intCast(h8.w_q.shape[1]),
                    .hint_v2 => |h| @intCast(h.w_s.shape[0] * 256),
                    .q4_g64 => |q4| @intCast(q4.w_q.shape[1] * 8),
                    .affine => |af| @intCast(af.scales.shape[1] * @as(i32, af.group_size)),
                };
            }
        }

        const counts = kv_cache.countLayers(resolved_cfg);
        if (counts.gdn_layers > forward_dataflow.SlotDataflowState.MAX_GDN_LAYERS) {
            model_weights.Refusal.setOpt(
                refusal_out,
                "qwen4 checkpoint has {d} GDN layers (maximum supported: {d})",
                .{ counts.gdn_layers, forward_dataflow.SlotDataflowState.MAX_GDN_LAYERS },
            );
            return error.TooManyGdnLayers;
        }

        // Single-owner PLE gather width check and cache plan (R1): the row width must fit
        // `ple_emb_dim` across `ple_n_heads` and is checked at open.
        const effective_ple_cache_mb: u32 = if (ple_mode == .cached and resolved_cfg.has_ple and has_ple_table)
            (ple_cache_mb_opt orelse ple_storage.DEFAULT_PLE_CACHE_MB)
        else
            0;
        var ple_cache_plan: ple_storage.PleRowCache.Plan = .{};
        if (resolved_cfg.has_ple and has_ple_table) {
            _ = try ple_storage.validatePleRowWidth(ple_format, ple_row_bytes, ple_emb_dim, ple_n_heads, refusal_out);
            ple_cache_plan = try ple_storage.PleRowCache.planForTable(
                ple_format,
                ple_row_bytes,
                ple_total_rows,
                ple_raw_bytes,
                effective_ple_cache_mb,
            );
        }
        try memory.add(.ple_cache, ple_cache_plan.allocated_bytes);
        // A chunk is never longer than the context, so the KV cache does not depend on it.
        const kv_cap: u32 = @max(context_window, 1);
        const qsa_blk_sz: u32 = @max(resolved_cfg.qsa.compress_ratio, 1);
        const qsa_hd: u32 = @max(resolved_cfg.qsa.head_dim, 128);
        const qsa_pool_blocks: u32 = @max((kv_cap + qsa_blk_sz - 1) / qsa_blk_sz, MIN_QSA_POOL_BLOCKS);
        const ple_dilation: u32 = @max(resolved_cfg.ple.ngram_size, 1);
        const ple_state_len: u32 = @max((ple_k_size -| 1) * ple_dilation, 1);
        const ple_c_tot: u32 = @max(resolved_cfg.hc_count, 1) * resolved_cfg.hidden_size;
        const use_gdn_pingpong = active_route == .hint8 or active_route == .oq4e;
        const conv_hist: i32 = gdn_conv_k - 1;

        // 6. Plan & validate DFlash2 drafter (geometry + headers + exact arena size, P02/P12)
        //    and check `verifyReady` (V01-V06, B1/B2) BEFORE reading any target weights.
        //    Policy for `serve.engine_options.draft_model`:
        //    - Missing folder (`error.NotFound`): start without DFlash2 and report
        //      `drafter=<active> (draft_model not found: <path>)` in the startup line.
        //    - Unreadable folder, non-directory path, or broken config/weights: refuse at load,
        //      naming `<path>` (for both verifiable and non-verifiable formats).
        //    - Valid folder on a pack/route that cannot verify (e.g. `oQ4e` with the shared recipe):
        //      start without DFlash2 (no drafter bytes in the plan) and report the reason in the
        //      startup line (`drafter=<active> (dflash2: <reason>)`).
        const vr = forward_dataflow.verifyReady(active_route, resolved_cfg, weights, qsa_pool_blocks);
        const is_verify_ready = (vr == .ready);
        var df2_plan_opt: ?drafter_dflash2.DFlash2OpenPlan = null;
        var df2_index_opt: ?ckpt.CheckpointIndex = null;
        errdefer if (df2_index_opt) |*ix| ix.deinit();
        if (df2_path_owned) |df2_dir| {
            if (pack_fs.ModelPack.open(allocator, df2_dir)) |opened| {
                var df2_pack = opened;
                defer df2_pack.deinit();
                // Branching/DFlash2 stays disabled on oQ4e (linear MTP only); also disable if trunk cannot verify.
                if (!is_verify_ready or active_route == .oq4e) {
                    const dcfg = drafter_dflash2.readDrafterConfig(allocator, &df2_pack, refusal_out) catch |err|
                        return refuseDraftModel(refusal_out, df2_dir, err);
                    var unused: model_weights.Refusal = .{};
                    dcfg.validateTrunkLayers(resolved_cfg.num_hidden_layers, df2_layer_shift, refusal_out orelse &unused) catch |err|
                        return refuseDraftModel(refusal_out, df2_dir, err);
                    dcfg.validateVocab(resolved_cfg.vocab_size, refusal_out orelse &unused) catch |err|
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
                    const planned = drafter_dflash2.planFromDir(allocator, df2_dir, active_route, df2_q4, resolved_cfg.num_hidden_layers, resolved_cfg.vocab_size, df2_layer_shift, refusal_out) catch |err|
                        return refuseDraftModel(refusal_out, df2_dir, err);
                    df2_plan_opt = planned.plan;
                    df2_index_opt = planned.index;
                    const min_win = @max(df2_plan_opt.?.config.block_size, 1);
                    df2_plan_opt.?.config.sliding_window = route.resolveDrafterWindowChecked(
                        drafter_window,
                        df2_plan_opt.?.config.sliding_window,
                        min_win,
                    ) catch {
                        var mbuf: [192]u8 = undefined;
                        model_weights.Refusal.setOpt(refusal_out, "{s}", .{route.formatDrafterWindowTooSmall(&mbuf, drafter_window.?, min_win)});
                        return error.InvalidDrafterWindowValue;
                    };
                }
            } else |err| switch (err) {
                error.NotFound => {
                    if (active_route == .oq4e) {
                        allocator.free(df2_dir);
                    } else {
                        df2_missing_path_owned = df2_dir;
                    }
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
        // Above, a pack that cannot check drafts has lost its DFlash2 path. An MTP head is in the pack, so its drafts are
        // refused only if the user asked for them. Else the model opens without drafts, and the startup line says why.
        if (weights.mtp != null and mtp_depth > 0 and !is_verify_ready) {
            var rbuf: [256]u8 = undefined;
            const reason = vr.unsupported.formatMessage(&rbuf);
            if (mtp_requested) |requested| {
                const src_name: []const u8 = if (resolved_draft.mtp_depth_from_env) "MLX_SERVE_QWEN4_MTP_DEPTH" else "engine_options.mtp_depth";
                model_weights.Refusal.setOpt(refusal_out, "{s}={d} asks for drafts, but this model cannot check them ({s}); unset it or set it to 0", .{ src_name, requested, reason });
                return error.VerifyUnsupported;
            }
            mtp_unsupported_reason_owned = try allocator.dupe(u8, reason);
            mtp_depth = 0;
        }
        if (df2_plan_opt) |dp| try memory.add(.drafter, dp.arena_bytes);

        // 7. Compute exact state arena + scratch arena (including verify P31 + drafter P27).
        const group_rows = group_opts.rows;
        const draft_group_rows = group_opts.draft_rows;
        const group_dense = group_opts.dense;
        const group_gdn_quant = group_opts.gdn_quant;
        const group_experts_regdirect = group_opts.experts == .regdirect;
        const group_q2_head = group_opts.q2_head;
        const state_spec: SlotStateSpec = .{
            .max_concurrent = max_concurrent,
            .active_route = active_route,
            .gdn_layers = counts.gdn_layers,
            .full_attn_layers = counts.full_attn_layers,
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
            .df2_tail_rows = if (df2_plan_opt != null and prompt_reuse) TURN_TAP_ROWS else 0,
            .df2_num_taps = if (df2_plan_opt) |dp| @intCast(dp.config.num_target_layers) else 0,
            .draft_requests = blk: {
                if (df2_plan_opt == null or active_route != .hint8) break :blk 0;
                const n = @min(group_opts.draft_requests, max_concurrent);
                break :blk if (n < 2) 0 else n;
            },
            .group_rows = group_rows,
            .draft_group_rows = draft_group_rows,
            .group_dense = group_dense,
            .group_gdn_quant = group_gdn_quant,
            .group_experts_regdirect = group_experts_regdirect,
            .group_q2_head = group_q2_head,
            .speed_borders = group_opts.borders,
            .hc_count = resolved_cfg.hc_count,
            .hc_lowrank = resolved_cfg.hc_lowrank,
            .num_experts_per_tok = resolved_cfg.num_experts_per_tok,
            .hidden_size = resolved_cfg.hidden_size,
        };
        const state_layout = try planStateArenaLayout(allocator, state_spec);
        try memory.add(.slot_state, state_layout.slot0_bytes);
        for (0..state_layout.extra_slot_count) |_| {
            try memory.add(.slot_state, state_layout.extra_slot_bytes);
        }
        if (prompt_reuse) try memory.add(.kept_turn, try TurnState.planBytes(allocator, state_spec));

        var fast_caps = forward_dataflow.FastWeightCaps.fromWeights(weights, supports_nax);
        fast_caps.ple_host_rows = ple_mode == .cached and has_ple_layer;
        // The two pipelines that queue a step ahead read the PLE rows on the GPU. They refuse a cached table, so it gets no arenas for them.
        const has_step_ahead = !fast_caps.ple_host_rows;
        const has_mtp_lazy_pipeline = has_step_ahead and state_spec.has_mtp and active_route == .oq4e;
        var drafter_chained_scratch: u64 = 0;
        var mtp_keep_commit: u64 = 0;
        var scratch_extras: forward_dataflow.ScratchExtras = .{};
        const has_lm_head_q2 = weights.lm_head_q2 != null and
            (weights.lm_head == .hint8 or weights.lm_head == .hint_v2 or model_weights.isAffineQ6G64(weights.lm_head));
        if (df2_plan_opt) |dp| {
            const sp = OpenPlan.planDFlash2Scratch(
                dp,
                resolved_cfg,
                active_route,
                counts.gdn_layers,
                counts.full_attn_layers,
                has_ple_layer,
                ple_k_size,
                draft_group_rows,
                max_concurrent,
                state_spec.draft_requests,
                has_lm_head_q2,
            );
            drafter_chained_scratch = sp.chained_bytes;
            scratch_extras = sp.extras;
        } else if (state_spec.has_mtp) {
            // `OpenPlan.sizesFor` adds the parts that depend on the chunk.
            if (has_mtp_lazy_pipeline) mtp_keep_commit = planLazyKeepCommitScratchBytes(resolved_cfg, counts.gdn_layers);
            scratch_extras = .{ .before_verify = drafter_mtp.hostStageBytes(resolved_cfg) };
        }
        var largest_served_observe_rows: u32 = drafter_mtp.MIN_OBSERVE_ROWS;
        if (state_spec.has_mtp) for (drafter_mtp.OBSERVE_ROWS) |rows| {
            if (!try model_weights.servesRows(weights, resolved_cfg, .{ .profile = profile, .max_rows = rows, .max_observe_rows = rows })) continue;
            largest_served_observe_rows = rows;
            break;
        };

        const prefill_spec: forward_dataflow.StepScratchSpec = .{
            .cfg = resolved_cfg,
            .active_route = active_route,
            .regime = .prefill,
            .tokens_in_step = first_chunk,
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
            .gpu_cores = profile.gpu_cores,
            .group_experts_regdirect = group_experts_regdirect,
            .group_q2_head = group_q2_head,
            .speed_borders = group_opts.borders,
        };
        // A queued plain step is one decode row.
        const plain_keys: step_forms.ServedKeys = .{
            .max_batch_rows = 1,
            .max_verify_rows = 1,
            .max_prefill_rows = 0,
        };
        const plain_peak = forward_dataflow.ScratchPeak.initFromKeys(prefill_spec, plain_keys, .{});
        for (0..PLAIN_SCRATCH_ARENAS) |_| try memory.add(.plain_scratch, if (has_step_ahead) plain_peak.arenaBytes() else 0);
        const mtp_draft_one_raw: u64 = if (has_mtp_lazy_pipeline)
            drafter_mtp.requiredLazyDraftScratchBytes(.{
                .cfg = resolved_cfg,
                .active_route = active_route,
                .max_prefill_chunk = first_chunk,
                .context_window = context_window,
                .sh_inter = sh_inter,
            })
        else
            0;
        for (0..MTP_DRAFT_ARENAS) |_| try memory.add(.mtp_draft, mtp_draft_one_raw);

        var batched_prefill_spec = prefill_spec;
        const planned_batch_rows = step_kernels.BatchGroupPolicy.stepRows(state_spec.group_rows, state_spec.draft_group_rows, max_concurrent, state_spec.draft_requests);
        batched_prefill_spec.max_decode_batch = planned_batch_rows;
        const scratch_keys: step_forms.ServedKeys = .{
            .max_batch_rows = planned_batch_rows,
            .max_verify_rows = spec_decode.MAX_VERIFY_TOKENS,
            .max_forced_verify_rows = MAX_STEP_TOKENS,
            .max_prefill_rows = 0,
        };
        var plan: OpenPlan = .{
            .allocator = allocator,
            .idx = idx,
            .resolved_cfg = resolved_cfg,
            .active_route = active_route,
            .resolved_ple_mode = ple_mode,
            .resolved_chunk = first_chunk,
            .largest_served_chunk = largest_served_chunk,
            .largest_served_observe_rows = largest_served_observe_rows,
            .context_window = context_window,
            .prefix = prefix,
            .load_opts = load_opts,
            .ext_ple_index = ext_ple_index,
            .ext_ple_prefix = ext_ple_prefix,
            .memory = memory,
            .planned_gpu_cores = profile.gpu_cores,
            .fixed_memory = memory,
            .scratch_peak = .initFromKeys(batched_prefill_spec, scratch_keys, scratch_extras),
            .mtp_keep_commit_bytes = mtp_keep_commit,
            .ple_table_bytes = ple_table_bytes,
            .ple_ngram = resolved_ple_ngram,
            .ple_raw_bytes = ple_raw_bytes,
            .ple_cache_mb = effective_ple_cache_mb,
            .ple_cache_plan = ple_cache_plan,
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
            .mtp_unsupported_reason = mtp_unsupported_reason_owned,
            .df2_q4 = df2_q4,
            .df2_tap_mode = df2_tap_mode,
            .df2_layer_shift = df2_layer_shift,
            .draft_opts = resolved_draft,
            .df2_plan = df2_plan_opt,
            .df2_index = df2_index_opt,
            .verify_ready = is_verify_ready,
            .state_spec = state_spec,
            .state_layout = state_layout,
            .scratch_need_bytes = 0,
            .drafter_chained_scratch_bytes = drafter_chained_scratch,
            .has_lm_head_q2 = has_lm_head_q2,
        };
        plan.setChunk(try plan.sizesFor(first_chunk));
        return plan;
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
            .auto,
            null,
            context_window,
            prefill_chunk,
            route.DEFAULT_PREFILL_ROUTER,
            true,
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
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        ple_ngram_mut: ?*ple_hash.NgramHash,
        suppress_mask_host: ?[]const bool,
        draft_model_path: ?[]const u8,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!MetalExecutor {
        return initWithDrafterWindow(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            ple_ngram_mut,
            suppress_mask_host,
            draft_model_path,
            null,
            refusal_out,
        );
    }

    pub fn initWithDrafterWindow(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        ple_ngram_mut: ?*ple_hash.NgramHash,
        suppress_mask_host: ?[]const bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!MetalExecutor {
        return initWithGroupOptions(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            ple_ngram_mut,
            suppress_mask_host,
            draft_model_path,
            drafter_window,
            .{},
            refusal_out,
        );
    }

    pub fn initWithGroupOptions(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        ple_ngram_mut: ?*ple_hash.NgramHash,
        suppress_mask_host: ?[]const bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        group_options: route.GroupEngineOptions,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!MetalExecutor {
        return initWithEngineOptions(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            ple_ngram_mut,
            suppress_mask_host,
            draft_model_path,
            drafter_window,
            group_options,
            .{},
            refusal_out,
        );
    }

    pub fn initWithEngineOptions(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk: ?u32,
        prefill_router: route.PrefillRouter,
        prompt_reuse: bool,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        ple_ngram_mut: ?*ple_hash.NgramHash,
        suppress_mask_host: ?[]const bool,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        group_options: route.GroupEngineOptions,
        draft_opts_in: draft_options.DraftEngineOptionsView,
        refusal_out: ?*model_weights.Refusal,
    ) ExecutorError!MetalExecutor {
        var ctx = try gpu_device.openMetalContext(allocator, refusal_out);
        errdefer ctx.deinit();

        // Single-owner open plan BEFORE warming PSOs, allocating arenas, or reading any weight bytes.
        var open_plan = try planOpenWithEngineOptions(
            allocator,
            model_dir,
            cfg,
            active_route,
            ple_mode_opt,
            ple_cache_mb_opt,
            context_window,
            prefill_chunk,
            prefill_router,
            prompt_reuse,
            max_concurrent,
            memory_budget_bytes,
            gpu_device.memoryLimitBytes(ctx.dev),
            if (ple_ngram_mut) |p| p else null,
            .fromDevice(&ctx.dev),
            ctx.dev.info.supportsNax(),
            draft_model_path,
            drafter_window,
            group_options,
            draft_opts_in,
            refusal_out,
        );
        defer open_plan.deinit();
        if (open_plan.context_choice.auto) std.debug.print("qwen4[context]: {f}\n", .{open_plan.context_choice});
        if (open_plan.ple_table_bytes > 0) std.debug.print("qwen4[ple]: {f}\n", .{open_plan.ple_choice.?});

        const resolved_chunk = open_plan.resolved_chunk;
        const resolved_cfg = open_plan.resolved_cfg;
        const hint4l_thresholds = forward_dataflow.Hint4lThresholds.fromEnv();
        const warm_open_cfg: step_forms.OpenConfig = .{
            .active_route = active_route,
            .cfg = resolved_cfg,
            .weight_caps = .{
                .joined_hc = open_plan.fast_caps.joined_hc,
                .affine_q8_hc = open_plan.fast_caps.affine_q8_hc,
                .joined_gdn = open_plan.fast_caps.joined_gdn,
                .joined_qkvi = open_plan.fast_caps.joined_qkvi,
                .nax_qsa = open_plan.fast_caps.nax_qsa,
                .hint8_o_proj = open_plan.fast_caps.hint8_o_proj,
                .hint4l_experts = open_plan.fast_caps.transient_hint4l_unpack and !open_plan.fast_caps.hint4v2_experts,
                .hint4v2_experts = open_plan.fast_caps.hint4v2_experts,
                .oq4e_moe = open_plan.fast_caps.oq4e_compact_moe,
                .group_hc = open_plan.fast_caps.group_hc,
                .has_q2_lm_head = open_plan.has_lm_head_q2,
            },
            .group_opts = .{
                .rows = open_plan.state_spec.group_rows,
                .draft_rows = open_plan.state_spec.draft_group_rows,
                .draft_requests = open_plan.state_spec.draft_requests,
                .hc = open_plan.load_opts.group_hc,
                .dense = open_plan.state_spec.group_dense,
                .gdn_quant = open_plan.state_spec.group_gdn_quant,
                .experts = if (open_plan.state_spec.group_experts_regdirect) .regdirect else .unified,
                .q2_head = open_plan.state_spec.group_q2_head,
                .borders = open_plan.state_spec.speed_borders,
            },
            .draft_group_rows = open_plan.state_spec.draft_group_rows,
            .draft_requests = open_plan.state_spec.draft_requests,
            .max_concurrent = open_plan.memory_contract.num_pages,
            .prefill_router = prefill_router,
            .largest_served_chunk = open_plan.largest_served_chunk,
            .gpu_cores = open_plan.planned_gpu_cores,
            .sh_inter = open_plan.sh_inter,
            .hint4l_unpack_min_m = hint4l_thresholds.unpack_min_m,
            .has_mtp = open_plan.state_spec.has_mtp,
            .mtp_observe_rows = open_plan.mtp_observe_rows,
            .has_dflash2 = open_plan.df2_plan != null,
            .has_turn_tap = false,
            .has_gdn_pingpong = true,
            .has_gdn_rounds = open_plan.state_spec.draft_group_rows >= 2 and open_plan.state_spec.draft_requests >= 2,
            .has_qsa_shared_rows = open_plan.state_spec.draft_group_rows >= 2 and open_plan.state_spec.draft_requests >= 2,
            .supports_nax = ctx.dev.info.supportsNax(),
        };
        const t_init_0 = gpu_step.monotonicNowNs();
        try registerServedMetallib(ctx.dev);
        const t_after_metallib = gpu_step.monotonicNowNs();
        const rt_before_load = runtimeCompileCount(ctx.dev);
        var warmed_psos: usize = 0;
        if (served_capture.warmServedPipelines(allocator, &ctx, active_route, step_forms.ServedKeys.init(warm_open_cfg), warm_open_cfg.group_opts.borders)) |n| {
            warmed_psos = n;
        } else |err| {
            std.log.warn("qwen4: served pipeline load-time creation skipped ({s})", .{@errorName(err)});
        }
        const t_after_warm = gpu_step.monotonicNowNs();
        const rt_after_load = logRuntimeCompiles(ctx.dev, rt_before_load, "load");

        // Reuse the single `CheckpointIndex` already built by `planOpen` (`qwen4#72`, zero double header scan).
        const idx = &open_plan.idx;

        const memory = open_plan.memory;
        var weights_arena = try memory_plan.createArena(&ctx, .weights, memory.bytes(.weights), refusal_out);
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

        // PLE table wiring (exact planned size & cached index from `open_plan`, P06, `#72`):
        // - `.resident`: load optional external PLE table into wired `ple_arena` (in-checkpoint was loaded in `weights_arena`).
        // - `.cached` (#53): keep 0 bytes wired; open `PleDiskTable` over OS page cache and allocate
        //   pageable host staging buffer sized for the server's real `resolved_chunk`.
        var ple_arena_opt: ?qs.Arena = null;
        errdefer if (ple_arena_opt) |*pa| pa.deinit();
        var ple_disk_opt: ?*ple_storage.PleDiskTable = null;
        errdefer if (ple_disk_opt) |pd| pd.destroy();
        var ple_prefetch_buf: []u16 = &.{};
        errdefer if (ple_prefetch_buf.len > 0) allocator.free(ple_prefetch_buf);

        const ple_resident = open_plan.resolved_ple_mode == .resident;
        const ple_li: u32 = resolved_cfg.ple_layer_idx orelse 1;
        var lb_own: [256]u8 = undefined;
        const own_base = std.fmt.bufPrint(&lb_own, "{s}.layers.{d}", .{ weights.prefix, ple_li }) catch return error.MissingPleTable;
        var ple_from: model_weights.PleSource = .{ .idx = idx, .layer_base = own_base };
        var lb_ext: [256]u8 = undefined;
        if (open_plan.ext_ple_index) |*ext_idx| {
            const epfx = open_plan.ext_ple_prefix orelse weights.prefix;
            ple_from = .{ .idx = ext_idx, .layer_base = std.fmt.bufPrint(&lb_ext, "{s}.layers.{d}", .{ epfx, ple_li }) catch return error.MissingPleTable };
            if (ple_resident) ple_arena_opt = try memory_plan.createArena(&ctx, .ple_table, memory.bytes(.ple_table), refusal_out);
            const found = if (ple_resident)
                try mw.loadWrappedPleTableAnyForConfig(&ple_arena_opt.?, ext_idx, ple_from.layer_base, resolved_cfg, refusal_out)
            else
                try mw.planWrappedPleTableAnyForConfig(ext_idx, ple_from.layer_base, resolved_cfg, refusal_out);
            var sink = model_weights.WeightSink.forLoad(&weights_arena, refusal_out);
            try weights.takePleTable(&sink, found orelse return error.MissingPleTable, ple_resident, &.{ ple_from, .{ .idx = idx, .layer_base = own_base } });
            if (ple_arena_opt) |*pa| _ = pa.buf.wire();
        }
        if (!ple_resident and resolved_cfg.has_ple) {
            ple_disk_opt = try ple_storage.PleDiskTable.createWithPlanForConfig(allocator, ple_from.idx, ple_from.layer_base, null, open_plan.ple_cache_plan, resolved_cfg);
            const pd = ple_disk_opt.?;
            if (pd.cacheBytes() != memory.bytes(.ple_cache)) return error.PleCachePlanMismatch;
            ple_prefetch_buf = try allocator.alloc(u16, @intCast(memory.bytes(.ple_read_ahead) / @sizeOf(u16)));
        }

        if (ple_ngram_mut) |nh| nh.* = open_plan.ple_ngram.?;
        const t_after_ple = gpu_step.monotonicNowNs();

        const ple_emb_dim = open_plan.ple_emb_dim;
        const df2_tap_mode = open_plan.df2_tap_mode;
        const df2_layer_shift = open_plan.df2_layer_shift;
        const is_verify_ready = open_plan.verify_ready;
        const state_spec = open_plan.state_spec;
        const state_layout = open_plan.state_layout;
        const scratch_bytes = memory.bytes(.scratch);

        var state_arena = try memory_plan.createArena(&ctx, .slot_state, memory.arenaBytes(state_layout.slot0_bytes), refusal_out);
        errdefer state_arena.deinit();
        _ = state_arena.buf.wire();

        var scratch_arena = try memory_plan.createArena(&ctx, .scratch, scratch_bytes, refusal_out);
        errdefer scratch_arena.deinit();
        _ = scratch_arena.buf.wire();

        // `planOpen` sized every step. Nothing here sizes one again.
        if (scratch_arena.capacity() < open_plan.scratch_need_bytes) return error.ArenaOutOfMemory;
        var plain_scratch_arenas: [PLAIN_SCRATCH_ARENAS]?qs.Arena = @splat(null);
        errdefer {
            for (&plain_scratch_arenas) |*pa_opt| {
                if (pa_opt.*) |*pa| pa.deinit();
            }
        }
        if (memory.bytes(.plain_scratch) > 0) {
            for (&plain_scratch_arenas) |*pa_opt| {
                var pa = try memory_plan.createArena(&ctx, .plain_scratch, memory.bytes(.plain_scratch) / PLAIN_SCRATCH_ARENAS, refusal_out);
                errdefer pa.deinit();
                _ = pa.buf.wire();
                pa_opt.* = pa;
            }
        }
        var mtp_draft_arenas: [MTP_DRAFT_ARENAS]?qs.Arena = @splat(null);
        errdefer {
            for (&mtp_draft_arenas) |*ma_opt| {
                if (ma_opt.*) |*ma| ma.deinit();
            }
        }
        if (memory.bytes(.mtp_draft) > 0) {
            const mtp_draft_one_bytes = memory.bytes(.mtp_draft) / MTP_DRAFT_ARENAS;
            for (&mtp_draft_arenas) |*ma_opt| {
                var ma = try memory_plan.createArena(&ctx, .mtp_draft, mtp_draft_one_bytes, refusal_out);
                errdefer ma.deinit();
                _ = ma.buf.wire();
                ma_opt.* = ma;
            }
        }
        const t_after_alloc = gpu_step.monotonicNowNs();

        // Load-time GPU pre-quantization of MoE routers, H=256 rotation of `shared_expert_gate`, and
        // RoPE `inv_freq` via `#49` `turbonax_quant`.
        const pre_first_cb_rset_slots = countActiveResidencySlots(&ctx);
        const pre_first_cb_wired_bytes = ctx.holdContext().wiredBytes();
        const t_prep_0 = gpu_step.monotonicNowNs();
        {
            var prep_cb = try ctx.beginCommandBuffer(false);
            errdefer prep_cb.release();
            var prep_enc = try prep_cb.beginComputeConcurrent();
            errdefer prep_enc.end();
            if (weights.attn_rope_inv_freq_f32) |inv_f32| {
                _ = try qwen4_model.dispatch.encodeRopeInvFreqF32(ctx.dev, &ctx.pipelines, &prep_enc, .{
                    .out_f32 = inv_f32,
                    .theta = resolved_cfg.rope_theta,
                });
            }
            for (weights.layers) |lw| {
                const rq = lw.moe.router_q orelse continue;
                const rs = lw.moe.router_s orelse continue;
                const sgr = lw.moe.sg_rot_f32 orelse continue;
                const seg_bf16 = switch (lw.moe.shared_expert_gate) {
                    .bf16 => |t| t,
                    else => continue,
                };
                const router_bf16 = switch (lw.moe.router) {
                    .bf16 => |t| t,
                    else => continue,
                };
                _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &prep_enc, .{
                    .x = router_bf16,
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
        }
        const t_prep_1 = gpu_step.monotonicNowNs();

        // Execute pending load-time BF16 -> Q4-G64 MTP quantization jobs via `scratch_arena`
        // AND load-time HINT8 -> Q2-G64 LM-head quantization BEFORE prefault so all quantized
        // weights are populated and resident in `weights_arena`.
        try executePendingMtpQ4Jobs(&ctx, &scratch_arena, idx, &weights);
        const t_after_mtp_q4 = gpu_step.monotonicNowNs();
        try executeLmHeadQ2Quant(&ctx, &weights);
        const t_after_lm_q2 = gpu_step.monotonicNowNs();

        var dflash2_opt: ?drafter_dflash2.DFlash2Weights = if (open_plan.df2_index) |*df2_idx| blk_df2: {
            var df2_plan_rounded = open_plan.df2_plan.?;
            df2_plan_rounded.arena_bytes = memory.bytes(.drafter);
            break :blk_df2 try drafter_dflash2.loadWithPlan(allocator, &ctx, &scratch_arena, df2_idx, active_route, open_plan.df2_q4, df2_plan_rounded, refusal_out);
        } else null;
        errdefer if (dflash2_opt) |*dw| dw.deinit();
        if (dflash2_opt) |*dw| {
            if (dw.arena) |*da| {
                _ = da.buf.wire();
            }
        }
        const t_after_dflash2 = gpu_step.monotonicNowNs();
        const fc_warmed_psos = try warmModelFixedFcPipelinesForGroupRows(
            ctx.dev,
            &ctx.pipelines,
            resolved_cfg,
            &weights,
            if (dflash2_opt) |*dw| dw else null,
            state_spec.group_q2_head,
            state_spec.group_dense == .int8 and state_spec.group_gdn_quant,
            state_spec.group_rows,
            state_spec.speed_borders.hint8_unified_max_m,
        );
        const fc_pipelines_prewarmed = (ctx.dev.vt.kind == .metal);
        const t_after_fc_warm = gpu_step.monotonicNowNs();

        // Block 0 (`slot_states[0]`, 1 place) is allocated at open; extra places live in lazily
        // created `pool_blocks.PoolBlock`s (`k >= 1`) tracked by `pool_registry`.
        const slot_states = try allocator.alloc(SlotGpuState, 1);
        errdefer allocator.free(slot_states);
        var state_sink0: StateArenaSink = .{ .load = &state_arena };
        slot_states[0] = try buildOneSlotStateWithSink(allocator, &state_sink0, state_spec, 0);
        errdefer freeSlotStateSlices(allocator, &slot_states[0]);
        const dflash2_slots = try buildDFlash2SlotsWithSink(allocator, &state_sink0, state_spec);
        errdefer {
            for (dflash2_slots) |*ds| ds.deinitSlices(allocator);
            if (dflash2_slots.len > 0) allocator.free(dflash2_slots);
        }
        slot_states[0].planned_gpu_cores = open_plan.planned_gpu_cores;
        if (slot_states[0].mtp) |*mtp_st| {
            mtp_st.observe_rows = open_plan.mtp_observe_rows;
        }
        var pool_registry = try pool_blocks.PoolRegistry.init(allocator, open_plan.memory_contract);
        errdefer pool_registry.deinit();
        const group_memory = try GroupStepMemory.create(allocator, state_spec.group_rows);
        errdefer group_memory.destroy(allocator);
        const extra_blocks: []?pool_blocks.PoolBlock = if (open_plan.memory_contract.extra_block_count > 0) blk_eb: {
            const eb = try allocator.alloc(?pool_blocks.PoolBlock, open_plan.memory_contract.extra_block_count);
            @memset(eb, null);
            break :blk_eb eb;
        } else &.{};
        errdefer if (extra_blocks.len > 0) allocator.free(extra_blocks);
        const turn_bytes = memory.bytes(.kept_turn);
        var turn: ?TurnStateArena = if (turn_bytes > 0)
            try TurnStateArena.init(allocator, &ctx, state_spec, turn_bytes, refusal_out)
        else
            null;
        errdefer if (turn) |*t| t.deinit(allocator);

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
            for (&plain_scratch_arenas) |*pa_opt| {
                if (pa_opt.*) |*pa| {
                    try writeTouchArenaPages(ctx.dev, &ctx.pipelines, &pf_enc, pa);
                }
            }
            for (&mtp_draft_arenas) |*ma_opt| {
                if (ma_opt.*) |*ma| {
                    try writeTouchArenaPages(ctx.dev, &ctx.pipelines, &pf_enc, ma);
                }
            }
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
            if (turn) |*t| {
                // The copy once, of zeros: it compiles its kernel and maps its pages before the first request.
                pf_enc.memoryBarrierBuffers();
                try forward_dataflow.encodeGdnStateTap(ctx.dev, &ctx.pipelines, &pf_enc, &slot_states[0], t.state.tap(0));
                if (dflash2_slots.len > 0) try t.state.encodeRings(ctx.dev, &ctx.pipelines, &pf_enc, &dflash2_slots[0]);
            }
            pf_enc.end();
            _ = try pf_cb.commitAndWait();
            try scratch_arena.reset();
        }
        const t_after_prefault = gpu_step.monotonicNowNs();

        const rt_after_init = logRuntimeCompiles(ctx.dev, rt_after_load, "init");

        var form_open_cfg = warm_open_cfg;
        form_open_cfg.has_dflash2 = dflash2_opt != null;
        form_open_cfg.has_turn_tap = turn != null;
        var unserved_form: step_forms.UnservedStepForm = undefined;
        var form_table = step_forms.FormTable.buildFromWeights(allocator, form_open_cfg, &weights, &unserved_form) catch |err| {
            if (err == error.UnservedStepForm) {
                var msg_buf: [256]u8 = undefined;
                model_weights.Refusal.setOpt(refusal_out, "{s}", .{unserved_form.formatMessage(&msg_buf)});
            }
            return err;
        };
        errdefer form_table.deinit();
        form_table.logDeclaredSlowForms();
        const t_init_done = gpu_step.monotonicNowNs();

        const dflash2_path_owned: ?[]u8 = if (open_plan.df2_path) |p| try allocator.dupe(u8, p) else null;
        errdefer if (dflash2_path_owned) |p| allocator.free(p);
        const dflash2_missing_owned: ?[]u8 = if (open_plan.df2_missing_path) |p| try allocator.dupe(u8, p) else null;
        errdefer if (dflash2_missing_owned) |p| allocator.free(p);
        const dflash2_unsupported_owned: ?[]u8 = if (open_plan.df2_unsupported_reason) |r| try allocator.dupe(u8, r) else null;
        errdefer if (dflash2_unsupported_owned) |r| allocator.free(r);
        const mtp_unsupported_owned: ?[]u8 = if (open_plan.mtp_unsupported_reason) |r| try allocator.dupe(u8, r) else null;
        errdefer if (mtp_unsupported_owned) |r| allocator.free(r);

        const exec: MetalExecutor = .{
            .allocator = allocator,
            .cfg = resolved_cfg,
            .active_route = active_route,
            .context_window = open_plan.context_window,
            .prefill_chunk = resolved_chunk,
            .max_concurrent = open_plan.memory_contract.num_pages,
            .ctx = ctx,
            .memory = memory,
            .weights_arena = weights_arena,
            .ple_arena = ple_arena_opt,
            .ple_mode = open_plan.resolved_ple_mode,
            .ple_choice = open_plan.ple_choice,
            .context_choice = open_plan.context_choice,
            .ple_disk = ple_disk_opt,
            .ple_prefetch_buf = ple_prefetch_buf,
            .ple_emb_dim = ple_emb_dim,
            .ple_table_bytes = open_plan.ple_table_bytes,
            .ple_used_external_table = open_plan.ext_ple_index != null,
            .state_arena = state_arena,
            .memory_contract = open_plan.memory_contract,
            .pool_registry = pool_registry,
            .group_memory = group_memory,
            .extra_blocks = extra_blocks,
            .scratch_arena = scratch_arena,
            .plain_scratch_arenas = plain_scratch_arenas,
            .mtp_draft_arenas = mtp_draft_arenas,
            .weights = weights,
            .dflash2 = dflash2_opt,
            .dflash2_path = dflash2_path_owned,
            .dflash2_missing_path = dflash2_missing_owned,
            .dflash2_unsupported_reason = dflash2_unsupported_owned,
            .mtp_unsupported_reason = mtp_unsupported_owned,
            .mtp_depth = open_plan.mtp_depth,
            .dflash2_slots = dflash2_slots,
            .dflash2_tap_mode = df2_tap_mode,
            .dflash2_layer_shift = df2_layer_shift,
            .dflash2_selector_cfg = drafter_dflash2.configuredSelector(),
            .dflash2_max_draft = if (dflash2_opt) |dw| open_plan.draft_opts.effectiveDFlash2MaxDraft(dw.config.draftCount()) else null,
            .hint4l_thresholds = hint4l_thresholds,
            .verify_profile_enabled = readVerifyProfileEnabled(),
            .commit_profile_mode = readCommitProfileMode(),
            .slot_states = slot_states,
            .turn = turn,
            .state_spec = state_spec,
            .form_table = form_table,
            .fc_pipelines_prewarmed = fc_pipelines_prewarmed,
            .last_runtime_compile_count = rt_after_init,
            .verify_ready = is_verify_ready,
            .planned_drafter_chained_scratch = open_plan.drafter_chained_scratch_bytes,
        };
        const arenas = exec.gpuArenas();
        // The model must not hold other memory than `load_bytes` promised.
        if (try arenas.differsFrom(&memory)) |m| {
            var msg: memory_plan.quickplan.MessageBuffer = undefined;
            model_weights.Refusal.setOpt(refusal_out, "{s}", .{m.message(&msg)});
            return error.MemoryPlanMismatch;
        }
        const residency_audit = inspectArenaResidency(&exec.ctx, arenas.slice());

        const trunk_moe_tag: []const u8 = if (weights.layers.len > 0) weights.layers[0].moe.experts.name() else "none";
        const mtp_moe_tag: []const u8 = if (weights.mtp) |mw_b| switch (mw_b.moe.experts) {
            .hint4l => "hint4l_fast_dec",
            .hint_v2 => |e| switch (e.format) {
                inline else => |f| @tagName(f) ++ "_fast_dec",
            },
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
            "qwen4[init_timing]: metallib_ms={d:.2} warm_pso_ms={d:.2} warmed={d} fc_warm_ms={d:.2} fc_warmed={d} weights_ms={d:.2} unpack_ms={d:.2} state_scratch_ms={d:.2} prefault_ms={d:.2} form_table_ms={d:.2} form_keys={d} total_ms={d:.2} scratch_mb={d:.1} rt_jit={d} ple_ms={d:.2} alloc_ms={d:.2} mtp_q4_ms={d:.2} lm_q2_ms={d:.2} dflash2_ms={d:.2} slots_ms={d:.2} pre_first_cb_rset={d} pre_first_cb_wired_gib={d:.2} rset_slots={d} wired_arenas={d}/{d} wired_gib={d:.2} wired_limit_gib={d:.2} wired_status={s}\n",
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
                @as(f64, @floatFromInt(form_table.build_ns)) / 1_000_000.0,
                form_table.total_keys_checked,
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
                (exec.dflash2_max_draft orelse drafter_dflash2.configuredMaxDraft(dw.config.draftCount())) + 1,
                dw.quantized_q4,
                @tagName(df2_tap_mode),
                df2_layer_shift,
                @as(f64, @floatFromInt(dw.resident_bytes)) / (1024.0 * 1024.0),
            }) catch "dflash2"
        else
            "off";
        std.debug.print(
            "qwen4[route_audit]: route={s} prefill_chunk={d} prefill_router={s} trunk_moe={s} mtp_moe={s} dflash2={s} lm_head={s} q2_lm_head={s} fallback_debug={s} rt_jit={d} ple_mode={s} ple_table_gib={d:.2} ple_cache_mb={d:.1}\n",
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
                open_plan.resolved_ple_mode.name(),
                @as(f64, @floatFromInt(open_plan.ple_table_bytes)) / gib_div,
                @as(f64, @floatFromInt(memory.bytes(.ple_cache))) / (1024.0 * 1024.0),
            },
        );

        return exec;
    }

    /// Returns the single-owner FC cache handle binding `&self.ctx.pipelines` to this executor's
    /// prewarmed state.
    pub inline fn fcCache(self: *MetalExecutor) fc_dispatch.FcCache {
        return .fromOwner(&self.ctx.pipelines, self.fc_pipelines_prewarmed);
    }

    /// Returns the single-owner FC context handle binding `&self.ctx` to this executor's
    /// prewarmed state.
    pub inline fn fcCtx(self: *MetalExecutor) fc_dispatch.FcContext {
        return .fromOwner(&self.ctx, self.fc_pipelines_prewarmed);
    }

    pub const MtpChainedScratchStats = struct {
        planned: u64,
        observed_high_water: u64,
    };

    /// Returns planned MTP chained scratch budget and the monotonic runtime peak observed across
    /// all slots (`observe`, `draft chain`, `commit`) for `#139` verification.
    pub fn mtpChainedScratchStats(self: *const MetalExecutor) MtpChainedScratchStats {
        var peak: u64 = 0;
        for (self.slot_states) |sl| {
            if (sl.mtp) |m_st| {
                peak = @max(peak, m_st.chained_scratch_high_water);
            }
        }
        return .{
            .planned = self.planned_drafter_chained_scratch,
            .observed_high_water = peak,
        };
    }

    pub fn usesCachedPle(self: *const MetalExecutor) bool {
        return self.ple_disk != null;
    }

    pub fn pleCacheStats(self: *const MetalExecutor) ple_storage.PleCacheStats {
        if (self.ple_disk) |pd| return pd.cacheStats();
        return .{};
    }

    pub fn pleCacheBytes(self: *const MetalExecutor) u64 {
        if (self.ple_disk) |pd| return pd.cacheBytes();
        return 0;
    }

    /// Every arena that this executor owns. The list points into `self`.
    pub fn gpuArenas(self: *const MetalExecutor) GpuArenas {
        var out: GpuArenas = .{};
        const info = @typeInfo(MetalExecutor).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            if (comptime arenaCount(T) > 0) out.addAll(comptime arenaPart(name), &@field(self, name));
        }
        return out;
    }

    /// The GPU memory that the arenas really hold, for tests that compare it with the plan (P11).
    pub fn allocatedGpuArenaBytes(self: *const MetalExecutor) u64 {
        const arenas = self.gpuArenas();
        var total: u64 = 0;
        for (arenas.slice()) |a| total += a.capacity();
        return total;
    }

    const TurnStateArena = struct {
        arena: qs.Arena,
        state: TurnState,

        fn init(allocator: Allocator, ctx: *qs.Context, spec: SlotStateSpec, bytes: u64, refusal_out: ?*model_weights.Refusal) ExecutorError!TurnStateArena {
            var arena = try memory_plan.createArena(ctx, .kept_turn, bytes, refusal_out);
            errdefer arena.deinit();
            var sink: StateArenaSink = .{ .load = &arena };
            const state = try TurnState.init(allocator, &sink, spec);
            _ = arena.buf.wire();
            return .{ .arena = arena, .state = state };
        }

        fn deinit(self: *TurnStateArena, allocator: Allocator) void {
            self.state.deinit(allocator);
            self.arena.deinit();
        }
    };

    /// The rings of `slot`: those of the drafter's owner (`setDrafterOwner`), or the ones in its own place.
    pub fn dflash2Slot(self: *MetalExecutor, slot: u32) ?*drafter_dflash2.DFlash2SlotState {
        if (self.dflash2_slots.len == 0) return null;
        if (self.dflash2_slots.len > 1) return if (slot < self.dflash2_slots.len) &self.dflash2_slots[slot] else null;
        if (slot == self.df2_owner_slot orelse 0) return &self.dflash2_slots[0];
        const reg = &(self.pool_registry orelse return null);
        const c = reg.coordForHandle(slot) orelse return null;
        if (c.block_idx == 0 or c.block_idx > self.extra_blocks.len) return null;
        const blk = &(self.extra_blocks[c.block_idx - 1] orelse return null);
        return if (c.place_idx < blk.df2_slots.len) &blk.df2_slots[c.place_idx] else null;
    }

    fn dflash2SlotConst(self: *const MetalExecutor, slot: u32) ?*const drafter_dflash2.DFlash2SlotState {
        return @constCast(self).dflash2Slot(slot);
    }

    fn promptTaps(self: *const MetalExecutor) []const qs.Tensor {
        return if (self.dflash2_slots.len > 0) self.dflash2_slots[0].prefill_taps else &.{};
    }

    /// Makes the prompt taps free for a step of `slot`: rows of another request that wait there go into its rings.
    fn takePromptTaps(self: *MetalExecutor, slot: u32) ExecutorError!void {
        if (self.df2_taps_slot == slot) return;
        try self.flushPendingDFlash2AppendSync(self.df2_taps_slot);
        self.df2_taps_slot = slot;
    }

    fn groupCaptures(self: *MetalExecutor) ExecutorError!*GroupCaptures {
        if (self.group_captures) |gc| return gc;
        self.useGroupCaptures(try self.makeGroupCaptures());
        return self.group_captures.?;
    }

    fn useGroupCaptures(self: *MetalExecutor, gc: *GroupCaptures) void {
        self.group_captures = gc;
    }

    fn releaseGdnRound(self: *MetalExecutor, slot: u32) void {
        if (self.slotStatePtr(slot)) |sl| {
            if (sl.gdn_round) |*gr| gr.reset();
            sl.gdn_round = null;
        }
        if (self.group_captures) |gc| {
            for (gc.gdn_lent_to, gc.gdn_lent_shared) |*lent, *shared| {
                if (lent.* == slot) {
                    lent.* = null;
                    if (shared.*) {
                        shared.* = false;
                        gc.gdn_shared_count -|= 1;
                        if (gc.gdn_shared_count == 0) gc.gdn_shared_block = null;
                    }
                }
            }
        }
    }

    const PooledGdnInfo = struct {
        block_id: usize,
        places_cap: u32,
        place_idx: u32,
        states: [2][]const qs.Tensor,
        convs: [2][]const qs.Tensor,
    };

    fn pooledGdnInfo(self: *const MetalExecutor, slot: u32) ?PooledGdnInfo {
        const reg = &(self.pool_registry orelse return null);
        const c = reg.coordForHandle(slot) orelse return null;
        if (c.block_idx == 0 or c.block_idx > self.extra_blocks.len) return null;
        const blk = &(self.extra_blocks[c.block_idx - 1] orelse return null);
        if (c.place_idx >= blk.places_cap) return null;
        if (blk.gdn_state_pools.len == 0 or blk.gdn_state_alt_pools.len != blk.gdn_state_pools.len) return null;
        if (blk.gdn_conv_pools.len != blk.gdn_state_pools.len or blk.gdn_conv_alt_pools.len != blk.gdn_conv_pools.len) return null;
        return .{
            .block_id = @intFromPtr(blk.gdn_state_pools.ptr),
            .places_cap = blk.places_cap,
            .place_idx = c.place_idx,
            .states = .{ blk.gdn_state_pools, blk.gdn_state_alt_pools },
            .convs = .{ blk.gdn_conv_pools, blk.gdn_conv_alt_pools },
        };
    }

    pub fn supportsGdnRounds(self: *const MetalExecutor) bool {
        if (self.active_route != .hint8) return false;
        const spec = self.state_spec orelse return false;
        return spec.hasGdnRounds();
    }

    pub fn supportsFusedGroupDraftVerify(self: *const MetalExecutor) bool {
        if (self.active_route != .hint8 or self.dflash2 == null or !self.verify_ready) return false;
        if (self.weights.ple_has_table and self.weights.ple_table == null) return false;
        if (self.weights.embed_tokens != .bf16 and self.weights.embed_tokens != .affine) return false;
        return self.groupDraftRequests() >= 2;
    }

    /// Lets requests take part in the GDN checks for many requests. From then on they only run in steps in which all
    /// requests do, until `leaveGdnRounds` or the end of the request.
    pub fn enterGdnRounds(self: *MetalExecutor, slots: []const u32) ExecutorError!void {
        if (!self.supportsGdnRounds()) return error.VerifyUnsupported;
        try self.refuseInGroupStep();
        const gc = try self.groupCaptures();
        const base_rounds = gc.gdn_rounds orelse return error.VerifyUnsupported;
        const p_gdn: u32 = @intCast(gc.gdn_lent_to.len);
        // Fail-closed validation BEFORE mutating any slot so no group is ever left half-entered.
        var needed: usize = 0;
        for (slots, 0..) |slot, i| {
            for (slots[0..i]) |prev| if (prev == slot) return error.InvalidShape;
            const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
            if (!forward_dataflow.inGdnRounds(sl)) {
                if (sl.verify_capture) |vc| if (vc.active_len > 0) return error.GroupStepNotCommitted;
                needed += 1;
            }
        }
        var free_cnt: usize = 0;
        for (gc.gdn_lent_to) |lent| if (lent == null) {
            free_cnt += 1;
        };
        if (free_cnt < needed) return error.VerifyUnsupported;
        var entered_here: [step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS]u32 = undefined;
        var entered_n: usize = 0;
        errdefer for (entered_here[0..entered_n]) |s| self.releaseGdnRound(s);

        // Pass 1: direct-index pooled slots in the shared extra PoolBlock (`place_idx < p_gdn`)
        // so all requests in that block share one GDN launch per layer (`0 B` extra pool memory).
        // Align a late joiner's starting bank to any already-entered peer in `gdn_shared_block`
        // so the block never splits into two launches/layer (`qwen4#492`).
        var shared_bank: u1 = 0;
        if (gc.gdn_shared_count > 0) {
            for (gc.gdn_lent_to, gc.gdn_lent_shared) |lent_opt, is_shared| {
                if (!is_shared) continue;
                const peer_slot = lent_opt orelse continue;
                if (self.slotStateConstPtr(peer_slot)) |peer_sl| {
                    if (peer_sl.gdn_round) |pr| if (pr.entered) {
                        shared_bank = pr.bank;
                        break;
                    };
                }
            }
        }
        for (slots) |slot| {
            const sl = self.slotStatePtr(slot).?;
            if (forward_dataflow.inGdnRounds(sl)) continue;
            const info = self.pooledGdnInfo(slot) orelse continue;
            if (info.place_idx >= p_gdn) continue;
            if (gc.gdn_shared_block) |sb| {
                if (sb != info.block_id) continue;
            }
            if (gc.gdn_lent_to[info.place_idx] != null) continue;
            const k: u32 = @min(info.places_cap, p_gdn);
            const view = try base_rounds.prefixView(k);
            gc.gdn_lent_to[info.place_idx] = slot;
            gc.gdn_lent_shared[info.place_idx] = true;
            gc.gdn_shared_block = info.block_id;
            gc.gdn_shared_count += 1;
            sl.gdn_round = .{
                .rounds = view,
                .block = info.block_id,
                .place = info.place_idx,
                .pools = .{ .states = info.states, .convs = info.convs },
                .bank = shared_bank,
            };
            entered_here[entered_n] = slot;
            entered_n += 1;
            try forward_dataflow.enterGdnRounds(sl);
        }

        // Pass 2: Block 0 and any remaining slots borrow a 1-place view from the top of `base_rounds`
        // (searching downward so Block 0 takes `p_gdn - 1` and stays out of Block 1's low indices).
        for (slots) |slot| {
            const sl = self.slotStatePtr(slot).?;
            if (forward_dataflow.inGdnRounds(sl)) continue;
            var rev: usize = gc.gdn_lent_to.len;
            const idx: usize = while (rev > 0) {
                rev -= 1;
                if (gc.gdn_lent_to[rev] == null) break rev;
            } else unreachable;
            const view = try base_rounds.singleView(@intCast(idx));
            gc.gdn_lent_to[idx] = slot;
            gc.gdn_lent_shared[idx] = false;
            sl.gdn_round = .{
                .rounds = view,
                .block = @intFromPtr(gc) + idx,
                .place = 0,
            };
            entered_here[entered_n] = slot;
            entered_n += 1;
            try forward_dataflow.enterGdnRounds(sl);
        }
    }

    /// Brings the states of those `slots` that are in the GDN rounds up to date, in a step of its own.
    /// Returns `true` iff at least one slot was in GDN rounds and replayed (so callers skip
    /// snapshot publication on no-op `N = 1` / non-GDN-round paths, preserving S1).
    pub fn leaveGdnRoundsDetailed(self: *MetalExecutor, slots: []const u32) ExecutorError!bool {
        try self.refuseInGroupStep();
        var any = false;
        for (slots, 0..) |slot, i| {
            for (slots[0..i]) |prev| if (prev == slot) return error.InvalidShape;
            if (forward_dataflow.inGdnRounds(self.slotStatePtr(slot) orelse return error.InvalidSlot)) any = true;
        }
        if (!any) return false;
        const memory = self.group_memory orelse return error.VerifyUnsupported;
        const work = memory.startWork();
        const inside = try work.alloc(*forward_dataflow.SlotDataflowState, slots.len);
        const inside_slots = try work.alloc(u32, slots.len);
        var n: usize = 0;
        for (slots) |slot| {
            const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
            if (!forward_dataflow.inGdnRounds(sl)) continue;
            // Fail closed if a GDN-round verify capture has not been committed yet (`prev_acc` still 0).
            if (sl.verify_capture) |vc| {
                if (vc.active_len > 0 and vc.gdn_in_rounds) return error.GroupStepNotCommitted;
            }
            inside[n] = sl;
            inside_slots[n] = slot;
            n += 1;
        }
        try self.scratch_arena.reset();
        var step = try gpu_step.StepScope.begin(&self.ctx, &self.scratch_arena);
        errdefer step.abort();
        try forward_dataflow.encodeGdnRoundsReplay(self.ctx.dev, self.fcCache(), &step.enc, &self.scratch_arena, work, inside[0..n]);
        _ = try step.commitAndWait();
        for (inside_slots[0..n]) |slot| self.releaseGdnRound(slot);
        return true;
    }

    pub fn leaveGdnRounds(self: *MetalExecutor, slots: []const u32) ExecutorError!void {
        _ = try self.leaveGdnRoundsDetailed(slots);
    }

    fn makeGroupCaptures(self: *MetalExecutor) ExecutorError!*GroupCaptures {
        const spec = self.state_spec orelse return error.InvalidSlot;
        // Without drafts for groups they are not in the memory plan.
        if (self.groupDraftRequests() == 0) return error.VerifyUnsupported;
        if (comptime @import("builtin").is_test) if (fail_captures_for_test) return error.OutOfMemory;
        const made = try self.allocator.create(GroupCaptures);
        errdefer self.allocator.destroy(made);
        made.* = try GroupCaptures.init(self.allocator, &self.ctx, spec);
        return made;
    }

    /// On the thread of the block worker.
    fn buildCaptures(ctx: *anyopaque) void {
        const self: *MetalExecutor = @ptrCast(@alignCast(ctx));
        self.built_captures = self.makeGroupCaptures() catch |err| {
            std.log.warn("qwen4: no memory for the drafts of several requests ({s}), they decode without", .{@errorName(err)});
            self.captures_failed = true;
            return;
        };
    }

    pub var fail_captures_for_test = false;

    /// On the step thread, when the block worker is idle.
    fn takeBuiltCaptures(self: *MetalExecutor) void {
        if (self.captures_failed) self.group_drafts_off = true;
        const built = self.built_captures orelse return;
        self.built_captures = null;
        if (self.group_captures == null) {
            self.useGroupCaptures(built);
            return;
        }
        built.deinit(self.allocator);
        self.allocator.destroy(built);
    }

    /// Single-owner maximum active rows in one plain batched decode step WITHOUT drafts for this opened model.
    pub fn groupRows(self: *const MetalExecutor) u32 {
        return if (self.state_spec) |spec| spec.group_rows else step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS;
    }

    /// Single-owner maximum active rows in one batched check/draft step WITH drafts for this opened model.
    pub fn draftGroupRows(self: *const MetalExecutor) u32 {
        return if (self.state_spec) |spec| spec.draft_group_rows else step_kernels.BatchGroupPolicy.DRAFT_GROUP_MAX_ROWS;
    }

    /// Single-owner maximum total rows of a check/draft step sized for this opened model's scratch and captures.
    pub fn draftStepRows(self: *const MetalExecutor) u32 {
        const draft_requests = if (self.state_spec) |s| s.draft_requests else 0;
        return step_kernels.BatchGroupPolicy.draftStepRows(self.draftGroupRows(), self.max_concurrent, draft_requests);
    }

    /// Resolved `group_dense` snapshot fixed at model open (`.int8` by default on `.hint8`, `.pieces` on `.oq4e`).
    pub fn groupDense(self: *const MetalExecutor) step_kernels.GroupDense {
        return if (self.state_spec) |spec| spec.group_dense else .pieces;
    }

    /// Resolved `group_gdn_quant` snapshot fixed at model open (`false` by default).
    pub fn groupGdnQuant(self: *const MetalExecutor) bool {
        return if (self.state_spec) |spec| spec.group_gdn_quant else false;
    }

    /// Test-only override of `group_dense` on an already-opened executor (used by dense parity tests).
    pub fn setGroupDenseForTest(self: *MetalExecutor, dense: step_kernels.GroupDense) !void {
        if (self.form_table) |*ft| {
            var new_cfg = ft.open_cfg;
            new_cfg.group_opts.dense = dense;
            const rebuilt = try step_forms.FormTable.buildFromWeights(self.allocator, new_cfg, &self.weights, null);
            ft.deinit();
            ft.* = rebuilt;
        }
        if (self.state_spec) |*spec| spec.group_dense = dense;
    }

    /// Resolved `group_experts == .regdirect` snapshot fixed at model open (`true` by default on `.hint8`).
    pub fn groupExpertsRegdirect(self: *const MetalExecutor) bool {
        return if (self.state_spec) |spec| spec.group_experts_regdirect else false;
    }

    /// Resolved `group_q2_head` snapshot fixed at model open (`false` by default).
    pub fn groupQ2Head(self: *const MetalExecutor) bool {
        return if (self.state_spec) |spec| spec.group_q2_head else false;
    }

    /// Resolved Metal `hint8` speed-border overrides fixed at model open.
    pub fn speedBorders(self: *const MetalExecutor) step_kernels.SpeedBorders {
        return if (self.state_spec) |spec| spec.speed_borders else step_kernels.SpeedBorders.default;
    }

    /// The most requests of a step: those of `groupRows` with one row each.
    pub fn groupRequests(self: *const MetalExecutor) u32 {
        return step_kernels.BatchGroupPolicy.maxGroupRows(self.groupRows(), step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS);
    }

    /// The `rows` of a step in which each of `requests` requests has one. Null: so many do not fit.
    pub fn oneRowEach(self: *const MetalExecutor, requests: usize) ?[]const u32 {
        const memory = self.group_memory orelse return null;
        return if (requests <= memory.requests.ones.len) memory.requests.ones[0..requests] else null;
    }

    /// Pack family selecting `PluginGroupDepths` defaults (`qwen4_hint8.env` vs `qwen4_hint4l.env`).
    pub fn groupPackFamily(self: *const MetalExecutor) group_drafts.PluginGroupDepths.PackFamily {
        return group_drafts.PluginGroupDepths.packFamilyFor(forward_dataflow.kernelPack(self.active_route, &self.weights));
    }

    /// How many requests may draft while they decode together. 0: none.
    pub fn groupDraftRequests(self: *const MetalExecutor) u32 {
        if (self.group_drafts_off) return 0;
        return if (self.state_spec) |spec| spec.draft_requests else 0;
    }

    /// Whether the captures for the drafts of several requests are there. Without them a group has no drafts.
    pub fn groupDraftsReady(self: *const MetalExecutor) bool {
        return self.group_captures != null;
    }

    /// A step for several requests ends only with its `finish...`: it has changed states on the GPU that the host follows
    /// there, and its results are in the scratch. So until then every other step is refused, for all requests, before it
    /// changes anything.
    fn refuseInGroupStep(self: *const MetalExecutor) error{GroupStepRunning}!void {
        if (self.pending_batched != null) return error.GroupStepRunning;
    }

    /// Whether a step for several requests runs with `slot`. Then only the end of the request may change its state or its
    /// capture (`leaveGroupStep`).
    pub fn inGroupStep(self: *const MetalExecutor, slot: u32) bool {
        const pb = if (self.pending_batched) |*p| p else return false;
        const bi = std.mem.indexOfScalar(u32, pb.slots[0..pb.count], slot) orelse return false;
        return !pb.gone[bi];
    }

    /// For the end of a request, before its state goes: if a step for several requests runs with it, waits until the GPU
    /// has finished, and the step then has no result for it. The other requests do not notice.
    fn leaveGroupStep(self: *MetalExecutor, slot: u32) void {
        const pb = if (self.pending_batched) |*p| p else return;
        const bi = std.mem.indexOfScalar(u32, pb.slots[0..pb.count], slot) orelse return;
        if (pb.waited == null) pb.waited = pb.step.waitSubmitted();
        pb.gone[bi] = true;
    }

    /// Whether `slot` can draft in a group: drafting is on for it, and the rings of the drafter miss no token that a draft
    /// can look at. After a gap it is false until the request ends.
    pub fn mayDraft(self: *const MetalExecutor, slot: u32) bool {
        const sl = self.slotStateConstPtr(slot) orelse return false;
        const ds = self.dflash2SlotConst(slot) orelse return false;
        return self.groupDraftRequests() > 0 and self.verify_ready and sl.dflash2_tap_enabled and ds.completeAt(sl.kv_pos);
    }

    /// Whether a request still needs its rows of the last group step: it has neither committed nor given them up.
    fn holdsGroupRows(self: *const MetalExecutor, slot: u32) bool {
        const sl = self.slotStateConstPtr(slot) orelse return false;
        return if (sl.verify_capture) |*vc| vc.holdsGroupRows() else false;
    }

    /// Whether a request that is not in `slots` does.
    fn othersHoldGroupRows(self: *const MetalExecutor, slots: []const u32) bool {
        const gc = self.group_captures orelse return false;
        // Place 0 has a capture of its own.
        if (std.mem.indexOfScalar(u32, slots, 0) == null and self.holdsGroupRows(0)) return true;
        for (gc.lent_to) |lent| {
            const slot = lent orelse continue;
            if (std.mem.indexOfScalar(u32, slots, slot) == null and self.holdsGroupRows(slot)) return true;
        }
        return false;
    }

    /// A call for several requests, with one entry for each in its lists.
    pub const GroupCall = union(enum) {
        /// `submitGroupGreedy`.
        step: struct { slots: []const u32, tokens: []const u32, rows: []const u32 },
        /// `submitBatchedDecode` and `submitBatchedDecodeTopK`: one row for each request.
        plain: struct { slots: []const u32, tokens: []const u32 },
        /// `submitCommitDraftAndVerifyGroupGreedy`. The commits are of requests in `slots`.
        commit_and_step: struct { commits: []const GroupCommitItem, slots: []const u32, anchors: []const u32, rows: u32 },
        /// `commitAndDraftGroupGreedy`. Its drafts are not in the plan: without them the commits are still good.
        commit: []const GroupCommitItem,
        /// `draftGroupGreedy`.
        draft: struct { slots: []const u32, anchors: []const u32, rows: u32 },

        pub fn requests(self: GroupCall) usize {
            return switch (self) {
                .commit => |commits| commits.len,
                inline else => |c| c.slots.len,
            };
        }

        pub fn slot(self: GroupCall, i: usize) u32 {
            return switch (self) {
                .commit => |commits| commits[i].slot,
                inline else => |c| c.slots[i],
            };
        }

        /// The rows that request `i` has in the step.
        pub fn rowsOf(self: GroupCall, i: usize) u32 {
            return switch (self) {
                .step => |c| c.rows[i],
                .plain => 1,
                .commit_and_step => |c| c.rows,
                .commit, .draft => 0,
            };
        }

        pub fn commitOf(self: GroupCall, i: usize) ?*const GroupCommitItem {
            switch (self) {
                .commit => |commits| return &commits[i],
                .commit_and_step => |c| for (c.commits) |*cm| if (cm.slot == c.slots[i]) return cm,
                .step, .plain, .draft => {},
            }
            return null;
        }
    };

    /// The one place that says what a call for several requests needs. It changes nothing.
    ///
    /// An error refuses the call as a whole, and no request is to blame. Without one, `refused` has for each request why
    /// it cannot take part, and the result is how many cannot. Only a call in which all can may run.
    pub fn planGroupStep(self: *const MetalExecutor, call: GroupCall, refused: []?ExecutorError) ExecutorError!usize {
        try self.refuseInGroupStep();
        const memory = self.group_memory orelse return error.VerifyUnsupported;
        const n = call.requests();
        if (refused.len != n or n > memory.requests.slots.len or n < @as(usize, if (call == .commit) 1 else 2)) return error.InvalidShape;
        // The same place twice would write its state twice.
        for (0..n) |i| for (0..i) |j| if (call.slot(i) == call.slot(j)) return error.InvalidShape;

        switch (call) {
            .step => |c| {
                if (c.rows.len != n) return error.InvalidShape;
                var total: usize = 0;
                for (c.rows) |rows| {
                    if (rows == 0 or rows > spec_decode.MAX_VERIFY_TOKENS) return error.InvalidShape;
                    total += rows;
                }
                if (total != c.tokens.len or total > memory.rows.tokens.len) return error.InvalidShape;
                if (total > n) {
                    const draft_requests = if (self.state_spec) |s| s.draft_requests else 0;
                    if (!self.verify_ready or draft_requests == 0) return error.VerifyUnsupported;
                    // Scratch, captures and kernels for check steps are sized by it.
                    if (total > self.draftStepRows()) return error.InvalidShape;
                }
                try forward_dataflow.checkGroupKernels(&self.cfg, self.active_route, total, n);
                // The step writes over the rows of the last one.
                if (self.othersHoldGroupRows(c.slots)) return error.GroupStepNotCommitted;
            },
            .plain => |c| {
                if (c.tokens.len != n) return error.InvalidShape;
                try forward_dataflow.checkGroupKernels(&self.cfg, self.active_route, n, n);
            },
            .commit_and_step => |c| {
                if (!self.supportsFusedGroupDraftVerify()) return error.VerifyUnsupported;
                if (c.anchors.len != n) return error.InvalidShape;
                try self.checkDraftRows(n, c.rows);
                for (c.commits, 0..) |cm, i| {
                    if (std.mem.indexOfScalar(u32, c.slots, cm.slot) == null) return error.InvalidShape;
                    for (c.commits[0..i]) |before| if (before.slot == cm.slot) return error.InvalidShape;
                }
                try forward_dataflow.checkGroupKernels(&self.cfg, self.active_route, n * c.rows, n);
                if (self.othersHoldGroupRows(c.slots)) return error.GroupStepNotCommitted;
            },
            .commit => if (self.active_route != .hint8) return error.VerifyUnsupported,
            .draft => |c| {
                if (c.anchors.len != n) return error.InvalidShape;
                try self.checkDraftRows(n, c.rows);
            },
        }

        var n_refused: usize = 0;
        var first: usize = 0;
        for (refused, 0..) |*why, i| {
            const tokens: []const u32 = switch (call) {
                .step => |c| c.tokens[first..][0..c.rows[i]],
                .plain => |c| c.tokens[i..][0..1],
                .commit_and_step => |c| c.anchors[i..][0..1],
                .draft => |c| c.anchors[i..][0..1],
                .commit => &.{},
            };
            first += tokens.len;
            why.* = if (self.checkInGroup(call, i, tokens)) |_| null else |err| err;
            n_refused += @intFromBool(why.* != null);
        }
        if (n_refused > 0) return n_refused;

        // Either all requests of a step are in the GDN rounds or none is, and only steps that can check drafts run them.
        var in_rounds: usize = 0;
        for (0..n) |i| in_rounds += @intFromBool(forward_dataflow.inGdnRounds(self.slotStateConstPtr(call.slot(i)).?));
        switch (call) {
            .commit, .draft => {},
            .plain => if (in_rounds > 0) return error.VerifyUnsupported,
            .step, .commit_and_step => if (in_rounds > 0) {
                if (in_rounds != n) return error.VerifyUnsupported;
                for (0..n) |i| if (call.rowsOf(i) > forward_dataflow.GDN_ROUND_ROWS) return error.VerifyUnsupported;
            },
        }
        // A commit from outside the rounds cannot go into a step of them: the request entered with its conv state from
        // before the commit. The other way round its GDN state would be lost.
        if (call == .commit_and_step) for (call.commit_and_step.commits) |cm| {
            if (self.slotStateConstPtr(cm.slot).?.verify_capture.?.gdn_in_rounds != (in_rounds > 0)) return error.InvalidShape;
        };
        return 0;
    }

    /// The part of `planGroupStep` for request `i`. `tokens` are its tokens that the host knows before the step.
    fn checkInGroup(self: *const MetalExecutor, call: GroupCall, i: usize, tokens: []const u32) ExecutorError!void {
        const slot = call.slot(i);
        const sl = self.slotStateConstPtr(slot) orelse return error.InvalidSlot;
        for (tokens) |t| if (t >= self.cfg.vocab_size) return error.TokenOutOfRange;
        if (call == .commit_and_step or call == .draft) {
            try self.validateDraftSpeculativeTree(slot);
            if (@constCast(self).resolveDFlash2PoolBlock(slot) == null) return error.InvalidSlot;
        }
        var kv_pos = sl.kv_pos;
        if (call.commitOf(i)) |cm| {
            for (cm.verified_tokens) |t| if (t >= self.cfg.vocab_size) return error.TokenOutOfRange;
            try self.validateCommitSpeculative(slot, cm.accepted, cm.verified_tokens, cm.accepted_path);
            if (!spec_decode.isSequentialPrefix(cm.accepted_path)) return error.VerifyUnsupported;
            if (sl.gdn_states_alt == null or sl.gdn_conv_states_alt == null) return error.NoActiveVerifyCapture;
            const vc = &sl.verify_capture.?;
            if (vc.qsa_group_rows) |own| {
                const gc = self.group_captures orelse return error.NoActiveVerifyCapture;
                if (own.step_rows > gc.qsa_rows.max_rows or own.first + vc.active_len > own.step_rows) return error.NoActiveVerifyCapture;
            }
            if (vc.dflash2_num_taps > 0) if (self.dflash2SlotConst(slot)) |ds| {
                _ = try ds.planAppend(cm.accepted + 1);
            };
            kv_pos += cm.accepted + 1;
        } else if ((call == .step or call == .commit_and_step) and self.holdsGroupRows(slot)) {
            return error.GroupStepNotCommitted;
        }
        const rows = call.rowsOf(i);
        if (sl.kv_k_caches.len > 0 and kv_pos + rows > @as(u32, @intCast(sl.kv_k_caches[0].shape[2]))) return error.ContextOverflow;
        if (rows > 1) {
            try self.checkVerifyAt(kv_pos, rows);
            if (sl.verify_capture == null) return error.NoActiveVerifyCapture;
        }
    }

    /// `rows`: of each of `requests` requests, its next token and the drafts after it.
    fn checkDraftRows(self: *const MetalExecutor, requests: usize, rows: u32) ExecutorError!void {
        if (rows < 2 or rows > drafter_dflash2.MAX_BLOCK_SIZE or requests * @as(usize, rows) > self.draftStepRows()) return error.InvalidShape;
    }

    /// Right before a call for several requests gives its work to the GPU.
    fn sendGroupCall(self: *MetalExecutor, call: GroupCall) ExecutorError!void {
        if (comptime @import("builtin").is_test) if (self.group_fault_for_test) |fault| {
            for (0..call.requests()) |i| if (call.slot(i) == fault.slot) {
                self.group_call_sent = fault.sent;
                return error.InvalidShape;
            };
        };
        self.group_call_sent = true;
    }

    /// Before the first change of a call for several requests: refuses it if `planGroupStep` refuses it or one request.
    fn requireGroupPlan(self: *const MetalExecutor, call: GroupCall) ExecutorError!void {
        var refused: [step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS]?ExecutorError = undefined;
        const n = call.requests();
        if (n > refused.len) return error.InvalidShape;
        if (try self.planGroupStep(call, refused[0..n]) == 0) return;
        for (refused[0..n]) |why| if (why) |err| return err;
        unreachable;
    }

    /// Brings the new keys and values of a request from the shared rows of its last check step into its own capture,
    /// for a commit of this request alone. On the host: they are a few KiB, and the step has finished.
    fn takeQsaRows(self: *const MetalExecutor, vc: *spec_decode.VerifyCaptureState) ExecutorError!void {
        const own = vc.qsa_group_rows orelse return;
        const shared = self.group_captures.?.qsa_rows;
        const n: usize = vc.active_len;
        for (vc.attn_cand_k, vc.attn_cand_v, vc.attn_cand_kraw, 0..) |k, v, k_raw, fi| {
            const from = try shared.layer(fi, @intCast(own.step_rows));
            for ([_]qs.Tensor{ k, v }, [_]qs.Tensor{ from.k_new, from.v_new }) |dst, src| {
                const width: usize = 256;
                for (0..2) |h| @memcpy(
                    dst.hostSlice(u16).?[h * n * width ..][0 .. n * width],
                    src.hostSlice(u16).?[(h * own.step_rows + own.first) * width ..][0 .. n * width],
                );
            }
            @memcpy(k_raw.hostSlice(u16).?[0 .. n * 128], from.k_raw.hostSlice(u16).?[@as(usize, own.first) * 128 ..][0 .. n * 128]);
        }
        vc.qsa_group_rows = null;
    }

    /// Gives `slot` a verify capture for its next check step, if its place has none. The loan ends with the commit,
    /// a reset, or `returnVerifyCapture`.
    pub fn lendVerifyCapture(self: *MetalExecutor, slot: u32) ExecutorError!void {
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        if (sl.verify_capture != null) return;
        const gc = try self.groupCaptures();
        for (gc.lent_to, gc.captures) |*lent, *vc| {
            if (lent.* != null) continue;
            vc.clearActive();
            lent.* = slot;
            sl.verify_capture = vc.*;
            return;
        }
        return error.NoActiveVerifyCapture;
    }

    /// Ends the loan, and the request gives up its drafts of the last check step. A step that runs keeps the capture.
    pub fn returnVerifyCapture(self: *MetalExecutor, slot: u32) void {
        if (self.inGroupStep(slot)) return;
        const gc = self.group_captures orelse return;
        // Place 0 keeps its own capture, but not its rows of a group step.
        if (slot == 0) if (self.slot_states[0].verify_capture) |*vc| if (vc.holdsGroupRows()) vc.clearActive();
        for (gc.lent_to) |*lent| {
            if (lent.* != slot) continue;
            lent.* = null;
            if (self.slotStatePtr(slot)) |sl| sl.verify_capture = null;
        }
    }

    /// Takes back the captures and GDN round leases of places whose block is gone, so that a
    /// block made again there starts without loans (`qwen4#492`).
    fn returnCapturesOfFreedBlocks(self: *MetalExecutor) void {
        const gc = self.group_captures orelse return;
        for (gc.lent_to) |*lent| {
            if (lent.*) |slot| if (self.slotStatePtr(slot) == null) {
                lent.* = null;
            };
        }
        for (gc.gdn_lent_to, gc.gdn_lent_shared) |*lent, *shared| {
            if (lent.*) |slot| if (self.slotStatePtr(slot) == null) {
                lent.* = null;
                if (shared.*) {
                    shared.* = false;
                    gc.gdn_shared_count -|= 1;
                    if (gc.gdn_shared_count == 0) gc.gdn_shared_block = null;
                }
            };
        }
    }

    /// Resolves a logical `gpu_slot` (`0` = Block 0; `> 0` = place in an extra `PoolBlock`)
    /// to its live `SlotGpuState`. Returns `null` if out of bounds or its block is not ready.
    pub fn slotStatePtr(self: *MetalExecutor, slot: u32) ?*SlotGpuState {
        if (slot < self.slot_states.len) return &self.slot_states[slot];
        const reg = &(self.pool_registry orelse return null);
        const c = reg.coordForHandle(slot) orelse return null;
        if (c.block_idx == 0) return if (c.place_idx < self.slot_states.len) &self.slot_states[c.place_idx] else null;
        const ei = c.block_idx - 1;
        if (ei >= self.extra_blocks.len) return null;
        const blk = &(self.extra_blocks[ei] orelse return null);
        return if (c.place_idx < blk.places.len) &blk.places[c.place_idx] else null;
    }

    pub fn slotStateConstPtr(self: *const MetalExecutor, slot: u32) ?*const SlotGpuState {
        if (slot < self.slot_states.len) return &self.slot_states[slot];
        const reg = &(self.pool_registry orelse return null);
        const c = reg.coordForHandle(slot) orelse return null;
        if (c.block_idx == 0) return if (c.place_idx < self.slot_states.len) &self.slot_states[c.place_idx] else null;
        const ei = c.block_idx - 1;
        if (ei >= self.extra_blocks.len) return null;
        const blk = &(self.extra_blocks[ei] orelse return null);
        return if (c.place_idx < blk.places.len) &blk.places[c.place_idx] else null;
    }

    /// Live memory stats including dynamically published, currently building, and trimmed extra
    /// pool blocks (`conc-full` §1.2, M6). `peak` is a single running max of total active bytes,
    /// strictly monotonic across builds, OS refusals, kept turns, and `trim()`.
    pub fn liveMemoryStats(self: *const MetalExecutor, kept_turn_held: bool) memory_plan.Stats {
        var st = self.memory.stats(kept_turn_held);
        if (self.pool_registry) |*reg| {
            st.active += reg.live_extra_bytes + reg.buildingBytes();
        }
        // Never freed before the model closes.
        if (self.group_captures) |gc| st.active += gc.arena.capacity();
        const cand = @max(st.active, st.peak);
        const prev = @constCast(&self.peak_total_bytes).fetchMax(cand, .acq_rel);
        st.peak = @max(prev, cand);
        return st;
    }

    pub fn hasExtraPoolBlocks(self: *const MetalExecutor) bool {
        return self.extra_blocks.len > 0;
    }

    pub fn osAllocRefusals(self: *const MetalExecutor) u64 {
        return if (self.pool_registry) |*reg| reg.osAllocRefusals() else 0;
    }

    pub fn osRefusalRetries(self: *const MetalExecutor) u64 {
        return if (self.pool_registry) |*reg| reg.osRefusalRetries() else 0;
    }

    pub fn poolBuildingBlockIdx(self: *const MetalExecutor) u32 {
        return if (self.pool_registry) |*reg| reg.buildingBlockIdx() else 0;
    }

    pub fn poolBuildingBytes(self: *const MetalExecutor) u64 {
        return if (self.pool_registry) |*reg| reg.buildingBytes() else 0;
    }

    pub fn onRequestEnded(self: *MetalExecutor) void {
        if (self.pool_registry) |*reg| reg.onRequestEnded();
    }

    pub fn readyPlacesCount(self: *const MetalExecutor) u32 {
        return if (self.pool_registry) |*reg| reg.ready_places else @intCast(self.slot_states.len);
    }

    pub fn isPoolAllocBusy(self: *const MetalExecutor) bool {
        return if (self.pool_worker) |w| w.isBusy() else false;
    }

    pub const PollPoolResult = struct {
        ready_places: ?u32 = null,
        changed: bool = false,
    };

    /// Step-thread publication of any block completed by `pool_alloc_worker`.
    /// Reports `changed = true` ONLY when a block was published or refused so `vtable` never
    /// republishes snapshots on idle/N=1 steps (S1).
    pub fn pollPoolBlockReadyDetailed(self: *MetalExecutor) PollPoolResult {
        const w = self.pool_worker orelse return .{};
        const done = w.takeCompleted() orelse return .{};
        self.takeBuiltCaptures();
        const reg = &(self.pool_registry orelse return .{});
        switch (done) {
            .ready => |r| {
                if (r.extra_idx >= self.extra_blocks.len or self.extra_blocks[r.extra_idx] != null) {
                    reg.clearBuilding();
                    var b = r.block;
                    b.deinit();
                    return .{ .changed = true };
                }
                const bytes = r.block.total_bytes;
                self.last_block_alloc_ms = r.block.alloc_ms;
                self.extra_blocks[r.extra_idx] = r.block;
                const new_ready = reg.publishReadyBlock(r.extra_idx, bytes);
                _ = self.liveMemoryStats(self.turn != null);
                std.debug.print(
                    "qwen4[pool_block]: published block={d} places={d} bytes={d} ({d:.2} GiB) alloc_ms={d:.1} ready_places={d}\n",
                    .{ r.extra_idx + 1, self.extra_blocks[r.extra_idx].?.places_cap, bytes, @as(f64, @floatFromInt(bytes)) / (1 << 30), self.last_block_alloc_ms, new_ready },
                );
                return .{ .ready_places = new_ready, .changed = true };
            },
            .refused => |rf| {
                // Record peak before clearing `buildingBytes` so a refused build never lowers peak.
                _ = self.liveMemoryStats(self.turn != null);
                reg.recordOsRefusal();
                std.log.warn(
                    "qwen4[pool_block]: OS refused block={d} ({s}); refusals={d}, staying on ready_places={d}",
                    .{ rf.extra_idx + 1, rf.err_name, reg.osAllocRefusals(), reg.ready_places },
                );
                return .{ .changed = true };
            },
        }
    }

    pub fn pollPoolBlockReady(self: *MetalExecutor) ?u32 {
        return self.pollPoolBlockReadyDetailed().ready_places;
    }

    pub const RequestPoolResult = struct {
        started: bool = false,
        changed: bool = false,
    };

    /// Starts the block that `PoolRegistry.nextBlockToAllocate` asks for, off the step thread.
    pub fn requestPoolBlockIfNeededDetailed(
        self: *MetalExecutor,
        pending_count: usize,
        wake_fn: ?*const fn (?*anyopaque) void,
        wake_ctx: ?*anyopaque,
    ) RequestPoolResult {
        if (self.extra_blocks.len == 0) return .{};
        const reg = &(self.pool_registry orelse return .{});
        const next_ei = reg.nextBlockToAllocate(pending_count) orelse return .{};
        if (self.pool_worker == null) {
            const spec = (self.state_spec orelse return .{}).toPoolPlaceSpec();
            self.pool_worker = pool_blocks.PoolAllocWorker.start(
                self.allocator,
                &self.ctx,
                spec,
                self.memory.plan.page,
                self.slot_states[0].planned_gpu_cores orelse 0,
            ) catch {
                reg.recordOsRefusal();
                return .{ .changed = true };
            };
        }
        const w = self.pool_worker.?;
        w.setWake(wake_fn, wake_ctx);
        const places = reg.contract.placesInExtraBlock(next_ei);
        const first: ?pool_blocks.PoolAllocWorker.BeforeBlock = if (self.groupDraftRequests() > 0 and self.group_captures == null)
            .{ .ctx = self, .run = buildCaptures }
        else
            null;
        if (w.requestBlock(next_ei, places, first)) {
            reg.setBuilding(next_ei, reg.contract.bytesInExtraBlock(next_ei));
            _ = self.liveMemoryStats(self.turn != null);
            return .{ .started = true, .changed = true };
        }
        return .{};
    }

    pub fn requestPoolBlockIfNeeded(
        self: *MetalExecutor,
        pending_count: usize,
        wake_fn: ?*const fn (?*anyopaque) void,
        wake_ctx: ?*anyopaque,
    ) bool {
        return self.requestPoolBlockIfNeededDetailed(pending_count, wake_fn, wake_ctx).started;
    }

    /// Synchronously materializes all planned extra pool blocks (for direct `MetalExecutor` GPU
    /// tests that bypass `engine_entry` and `PoolAllocWorker`).
    pub fn materializeExtraBlocksSync(self: *MetalExecutor) ExecutorError!void {
        if (self.extra_blocks.len == 0) return;
        const reg = &(self.pool_registry orelse return);
        const spec = (self.state_spec orelse return error.InvalidSlot).toPoolPlaceSpec();
        for (self.extra_blocks, 0..) |*slot_opt, ei| {
            if (slot_opt.* != null) continue;
            const places = reg.contract.placesInExtraBlock(@intCast(ei));
            if (places == 0) continue;
            var blk = try pool_blocks.PoolBlock.createAndPrefault(
                self.allocator,
                &self.ctx,
                spec,
                places,
                self.memory.plan.page,
                self.slot_states[0].planned_gpu_cores orelse 0,
                null,
            );
            errdefer blk.deinit();
            const bytes = blk.total_bytes;
            self.last_block_alloc_ms = blk.alloc_ms;
            slot_opt.* = blk;
            _ = reg.publishReadyBlock(@intCast(ei), bytes);
            _ = self.liveMemoryStats(self.turn != null);
        }
    }

    /// Test helper: materializes lazy extra pool blocks on demand and returns the live
    /// `*SlotGpuState` for `slot` (`0..max_concurrent-1`). Keeps production lazy Block-0-only
    /// open intact while giving direct `MetalExecutor` tests one call for any slot.
    pub fn ensureTestSlotState(self: *MetalExecutor, slot: u32) ExecutorError!*SlotGpuState {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        if (self.slotStatePtr(slot)) |p| return p;
        try self.materializeExtraBlocksSync();
        return self.slotStatePtr(slot) orelse error.InvalidSlot;
    }

    pub const TrimBlocksResult = struct {
        freed_bytes: u64 = 0,
        ready_places: u32 = 1,
    };

    /// Frees every extra pool block (`k >= 1`) with `active_places == 0 && in_flight == 0`,
    /// waiting for and discarding any in-flight build so no block is published after `trim` (N2).
    /// M2 invariant: solo drafter stays on Block 0 (`owner_block == 0`).
    /// Must be called on the step thread. A step for several requests that runs keeps its blocks (`in_flight`).
    pub fn trimEmptyExtraBlocks(self: *MetalExecutor) TrimBlocksResult {
        _ = self.liveMemoryStats(self.turn != null);
        if (self.pool_worker) |w| {
            w.waitAndDiscardInFlight();
            self.takeBuiltCaptures();
        }
        const reg = &(self.pool_registry orelse return .{ .freed_bytes = 0, .ready_places = @intCast(self.slot_states.len) });
        reg.clearBuilding();
        const owner_block: u32 = if (self.df2_owner_slot) |o|
            (if (reg.coordForHandle(o)) |c| c.block_idx else 0)
        else
            0;
        std.debug.assert(owner_block == 0);
        var freed_total: u64 = 0;
        for (self.extra_blocks, 0..) |*blk_opt, ei| {
            if (blk_opt.* == null) continue;
            const freed = reg.trimExtraBlock(@intCast(ei));
            if (freed > 0) {
                blk_opt.*.?.deinit();
                blk_opt.* = null;
                freed_total += freed;
            }
        }
        self.returnCapturesOfFreedBlocks();
        return .{ .freed_bytes = freed_total, .ready_places = reg.ready_places };
    }

    pub fn acquireReadyPlace(self: *MetalExecutor, avoid_slot: ?u32) ?u32 {
        const reg = &(self.pool_registry orelse return null);
        const h = reg.pickFreeReadyPlace(avoid_slot) orelse return null;
        if (!reg.acquirePlace(h)) return null;
        return h;
    }

    pub fn releaseReadyPlace(self: *MetalExecutor, gpu_slot: u32) void {
        if (self.pool_registry) |*reg| reg.releasePlace(gpu_slot);
    }

    pub fn resetPoolPlace(self: *MetalExecutor, block_idx: u32, place_idx: u32, force: bool) void {
        if (block_idx == 0) {
            if (place_idx == 0) self.resetSlotStateImpl(0, force);
            return;
        }
        const ei = block_idx - 1;
        if (ei >= self.extra_blocks.len) return;
        if (self.extra_blocks[ei]) |*blk| blk.resetPoolPlace(place_idx, force);
    }

    fn adjustBlocksInFlight(self: *MetalExecutor, slots: []const u32, delta: i32) void {
        const reg = &(self.pool_registry orelse return);
        for (slots) |s| {
            const c = reg.coordForHandle(s) orelse continue;
            if (c.block_idx == 0) continue;
            const eb = &reg.extra_blocks[c.block_idx - 1];
            if (delta > 0) eb.in_flight += 1 else eb.in_flight -|= 1;
        }
    }

    /// Transfers ownership of the single process-wide drafter (`dflash2_slots[0]`, `verify_capture`,
    /// `mtp`, `mtp_lazy`) to place 0, or to nobody (`null`), and empties it. It never leaves place 0, so
    /// `trimEmptyExtraBlocks` cannot free it. Another place is refused, and then nothing changes.
    pub fn setDrafterOwner(self: *MetalExecutor, new_owner: ?u32) DrafterOwnerError!void {
        if (new_owner) |o| if (o != 0) return error.DrafterStaysInPlace0;
        if (self.dflash2_slots.len > 1) return;
        if (self.inGroupStep(0)) return error.GroupStepRunning;
        self.discardPendingMtpLazyAll();
        if (self.dflash2_slots.len == 1) self.dflash2_slots[0].reset();
        if (self.slotStatePtr(0)) |sl| {
            if (sl.verify_capture) |*vc| vc.clearActive();
            if (sl.mtp) |*ms| ms.reset();
        }
        self.df2_owner_slot = new_owner;
    }

    pub const DrafterOwnerError = error{ GroupStepRunning, DrafterStaysInPlace0 };

    /// `handle` is the one of `TurnSnapshot`. The copy has it once the step is done.
    const TurnPlan = struct { slot: u32, at: u32, prompt_len: u32, handle: u64 };

    /// Where a prompt that `slot` reads from `start` on can copy its state for the next turn. `history`: the
    /// tokens that the next turn repeats. Null: nowhere after `start`.
    pub fn turnCopyPoint(self: *const MetalExecutor, start: u32, prompt_len: u32, history: u32) ?u32 {
        const p = turn_state.copyPoint(start, prompt_len, history, @max(self.prefill_chunk, 1)) orelse return null;
        if (p.at == p.start or forward_dataflow.canTapInside(&self.weights, self.cfg, p.start, p.end - p.start, p.at - p.start)) return p.at;
        return if (p.start > start) p.start else null;
    }

    /// The prompt step of `slot` that contains token `at` will copy the state there. The previous copy is gone,
    /// also after an error.
    pub fn planTurn(self: *MetalExecutor, slot: u32, at: u32, prompt_len: u32, handle: u64) ExecutorError!void {
        self.turn_plan = null;
        if (self.slotStateConstPtr(slot) == null) return error.InvalidSlot;
        if (self.turn == null) {
            const spec = self.state_spec orelse return error.InvalidSlot;
            self.turn = try TurnStateArena.init(self.allocator, &self.ctx, spec, self.memory.bytes(.kept_turn), null);
        }
        self.turn.?.state.handle = 0;
        self.turn.?.state.df2 = null;
        self.turn_plan = .{ .slot = slot, .at = at, .prompt_len = prompt_len, .handle = handle };
    }

    /// Whether the copy `handle` is made. Its DFlash2 rings can follow later.
    pub fn turnCopied(self: *const MetalExecutor, handle: u64) bool {
        return if (self.turn) |*t| t.state.handle == handle else false;
    }

    /// Sets the tap of the step that reads `rows` rows of `slot`, if the copy is due there. Returns its row.
    /// A caller that cuts the prompt into other steps than planned can get no copy.
    fn openTurnTap(self: *MetalExecutor, slot: u32, rows: usize) ?u32 {
        const plan = self.turn_plan orelse return null;
        const sl = self.slotStatePtr(slot) orelse return null;
        if (plan.slot != slot or plan.at < sl.kv_pos or plan.at - sl.kv_pos >= rows) return null;
        const row = plan.at - sl.kv_pos;
        const turn = &self.turn.?.state;
        if (row == 0) {
            turn.copyBefore(sl) catch |err| {
                std.log.warn("qwen4: no copy for the next turn: {s}", .{@errorName(err)});
                self.turn_plan = null;
                return null;
            };
        } else if (!forward_dataflow.canTapInside(&self.weights, self.cfg, sl.kv_pos, @intCast(rows), row)) {
            return null;
        }
        sl.state_tap = turn.tap(row);
        return row;
    }

    /// Copies the DFlash2 rings after the first token. The request does not need them: after an error its waiting
    /// rows are appended as without a copy, and the next turn starts with an empty drafter, which only makes it
    /// slower.
    fn finishTurnRings(self: *MetalExecutor, slot: u32) void {
        self.copyTurnRings(slot) catch |err| {
            std.log.warn("qwen4: no drafter state for the next turn: {s}", .{@errorName(err)});
        };
    }

    /// Appends the DFlash2 rows before the copy, copies the rings, and appends the rows after it. After an error
    /// the plan is gone and the slot is as before.
    fn copyTurnRings(self: *MetalExecutor, slot: u32) ExecutorError!void {
        const plan = self.turn_plan orelse return;
        if (plan.slot != slot) return;
        try self.refuseInGroupStep();
        const turn = if (self.turn) |*t| &t.state else return;
        const dw = if (self.dflash2) |*d| d else return;
        const ds = self.dflash2Slot(slot) orelse return;
        // The rows of the copy are still to come.
        if (ds.effectiveAbsLen() < plan.at) return;
        self.turn_plan = null;
        const rows = plan.at -| ds.pending_append_first_pos;
        if (rows == 0 or ds.pending_append_rows == 0) return;

        try self.scratch_arena.reset();
        var before = ds.*;
        before.pending_append_rows = rows;
        const kept = (try self.prepareDFlash2Append(&before)) orelse return;
        var after = kept.ds_after;
        after.pending_append_rows = ds.pending_append_rows - rows;
        after.pending_append_first_pos = plan.at;
        const rest_opt = try self.prepareDFlash2Append(&after);

        var sc_cur = drafter_dflash2.ScratchCursor.fromArena(&self.scratch_arena);
        var cb = try self.ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        errdefer enc.end();
        const sc_start = sc_cur.save();
        _ = try drafter_dflash2.encodeAppendContext(self.ctx.dev, self.fcCache(), &enc, &sc_cur, kept.pos_arr, dw, &kept.ds_before, self.promptTaps(), kept.n_rows);
        enc.memoryBarrierBuffers();
        try turn.encodeRings(self.ctx.dev, &self.ctx.pipelines, &enc, ds);
        if (rest_opt) |rest| {
            var taps: [spec_decode.MAX_DFLASH2_TAPS]qs.Tensor = undefined;
            const skip: usize = @as(usize, rows) * @as(usize, dw.config.hidden_size) * 2;
            for (self.promptTaps(), 0..) |t, ti| taps[ti] = try t.advanceBytes(skip);
            enc.memoryBarrierBuffers();
            // The plan has scratch for one append of a full window.
            sc_cur.rewind(sc_start);
            _ = try drafter_dflash2.encodeAppendContext(self.ctx.dev, self.fcCache(), &enc, &sc_cur, rest.pos_arr, dw, &rest.ds_before, taps[0..self.promptTaps().len], rest.n_rows);
        }
        enc.end();
        _ = try cb.commitAndWait();
        ds.* = if (rest_opt) |rest| rest.ds_after else kept.ds_after;
        ds.pending_append_rows = 0;
        ds.pending_append_first_pos = 0;
        turn.setRings(&kept.ds_after);
    }

    /// Ends the copy when the request ends. `keep`: the next turn may use it.
    pub fn completeTurn(self: *MetalExecutor, slot: u32, keep: bool) void {
        if (keep) self.finishTurnRings(slot);
        self.dropTurnPlan(slot);
    }

    fn dropTurnPlan(self: *MetalExecutor, slot: u32) void {
        if (self.turn_plan) |plan| if (plan.slot == slot) {
            self.turn_plan = null;
        };
    }

    /// DFlash2 rows of the end of the prompt of `slot` that the prompt steps keep: the window before the first
    /// token, and the one before the copy of the turn if both fit. If not, the copy gets what is left of the first.
    pub fn dflash2KeepRows(self: *const MetalExecutor, slot: u32) u32 {
        const window = if (self.dflash2) |dw| dw.config.maxWaitingRows() else return 0;
        const plan = self.turn_plan orelse return window;
        const tail = plan.prompt_len - plan.at;
        return if (plan.slot == slot and tail <= TURN_TAP_ROWS) window + tail else window;
    }

    /// Puts `slot` back to the copy `handle`. Returns the number of tokens before it. After an error
    /// the slot must be reset.
    pub fn restoreTurn(self: *MetalExecutor, slot: u32, handle: u64) ExecutorError!u32 {
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        if (self.pending_plain_len > 0) return error.PlainPipeInFlight;
        const turn = if (self.turn) |*t| t else return error.InvalidSlot;
        if (handle == 0 or turn.state.handle != handle) return error.InvalidSlot;
        try turn.state.restore(sl, self.dflash2Slot(slot));
        return turn.state.kv_pos;
    }

    /// Frees the copy. Returns its bytes.
    pub fn trimTurnState(self: *MetalExecutor) u64 {
        self.turn_plan = null;
        const turn = if (self.turn) |*t| t else return 0;
        const bytes = turn.arena.capacity();
        turn.deinit(self.allocator);
        self.turn = null;
        return bytes;
    }

    /// Host memory of cached mode: the row cache and the read-ahead buffer. 0 in resident mode.
    pub fn pleHostBytes(self: *const MetalExecutor) u64 {
        return self.pleCacheBytes() + self.ple_prefetch_buf.len * @sizeOf(u16);
    }

    /// The GPU arenas and `pleHostBytes`, for tests that compare them with `load_bytes`.
    pub fn allocatedLoadBytes(self: *const MetalExecutor) u64 {
        return self.allocatedGpuArenaBytes() + self.pleHostBytes();
    }

    pub fn deinit(self: *MetalExecutor) void {
        if (self.pool_worker) |w| {
            w.stopAndDestroy();
            self.pool_worker = null;
            self.takeBuiltCaptures();
        }
        // All requests end here, so nobody needs the result of a step that still runs.
        if (self.pending_batched) |*pb| _ = (pb.waited orelse pb.step.waitSubmitted()) catch {};
        self.pending_batched = null;
        self.discardPendingMtpLazyAll();
        self.discardPendingPlainGreedyAll();
        self.discardPendingChunkPlePrefetch();
        _ = self.trimTurnState();
        if (self.ple_disk) |pd| {
            pd.destroy();
            self.ple_disk = null;
        }
        if (self.ple_prefetch_buf.len > 0) {
            self.allocator.free(self.ple_prefetch_buf);
            self.ple_prefetch_buf = &.{};
        }
        if (self.dflash2_path) |p| self.allocator.free(p);
        if (self.dflash2_missing_path) |p| self.allocator.free(p);
        if (self.dflash2_unsupported_reason) |r| self.allocator.free(r);
        if (self.mtp_unsupported_reason) |r| self.allocator.free(r);
        for (self.dflash2_slots) |*ds| ds.deinitSlices(self.allocator);
        if (self.dflash2_slots.len > 0) self.allocator.free(self.dflash2_slots);
        if (self.dflash2) |*dw| dw.deinit();
        if (self.form_table) |*ft| {
            ft.deinit();
            self.form_table = null;
        }
        for (self.slot_states) |*sl| freeSlotStateSlices(self.allocator, sl);
        self.allocator.free(self.slot_states);
        self.weights.deinit();
        for (&self.mtp_draft_arenas) |*ma_opt| {
            if (ma_opt.*) |*ma| {
                ma.deinit();
                ma_opt.* = null;
            }
        }
        for (&self.plain_scratch_arenas) |*pa_opt| {
            if (pa_opt.*) |*pa| {
                pa.deinit();
                pa_opt.* = null;
            }
        }
        self.scratch_arena.deinit();
        if (self.group_captures) |gc| {
            gc.deinit(self.allocator);
            self.allocator.destroy(gc);
        }
        for (self.extra_blocks) |*blk_opt| {
            if (blk_opt.*) |*blk| {
                blk.deinit();
                blk_opt.* = null;
            }
        }
        if (self.extra_blocks.len > 0) {
            self.allocator.free(self.extra_blocks);
            self.extra_blocks = &.{};
        }
        if (self.pool_registry) |*reg| {
            reg.deinit();
            self.pool_registry = null;
        }
        if (self.group_memory) |memory| memory.destroy(self.allocator);
        self.state_arena.deinit();
        if (self.ple_arena) |*pa| pa.deinit();
        self.weights_arena.deinit();
        self.ctx.deinit();
    }

    pub fn resetSlotState(self: *MetalExecutor, slot: u32) void {
        self.resetSlotStateImpl(slot, false);
    }

    /// Unconditionally resets every persistent buffer on `slot`, even if `kv_pos == 0` and
    /// `dirty == false` (used when recovering an unusable/poisoned slot via `rewind_slot(0)`).
    pub fn resetSlotStateForce(self: *MetalExecutor, slot: u32) void {
        self.resetSlotStateImpl(slot, true);
    }

    fn resetSlotStateImpl(self: *MetalExecutor, slot: u32, force: bool) void {
        self.leaveGroupStep(slot);
        self.discardPendingMtpLazyForSlot(slot);
        self.discardPendingPlainGreedyForSlot(slot);
        if (self.pending_chunk_ple_prefetch) |pf| {
            if (pf.slot == slot) self.discardPendingChunkPlePrefetch();
        }
        if (slot > 0) {
            if (self.pool_registry) |*reg| {
                if (reg.coordForHandle(slot)) |c| {
                    if (c.block_idx > 0) {
                        self.dropTurnPlan(slot);
                        self.returnVerifyCapture(slot);
                        self.releaseGdnRound(slot);
                        self.resetPoolPlace(c.block_idx, c.place_idx, force);
                        return;
                    }
                }
            }
        }
        self.releaseGdnRound(slot);
        const sl = self.slotStatePtr(slot) orelse return;
        if (force or sl.dirty or sl.kv_pos != 0 or sl.plain_pipe_discarded) {
        self.dropTurnPlan(slot);
        }
        // Single shared reset function for Block 0 and extra Pool Block places (M3).
        pool_blocks.resetSlotDataflowState(sl, self.dflash2Slot(slot), force);
    }

    /// Gates per-request DFlash2 target-layer tap capture & append work on `slot`.
    /// Set to `false` on non-speculative requests (`no_drafts`, `temperature > 0`, `logprobs > 0`)
    /// or leading prefill chunks completely evicted by later chunks.
    pub fn setSlotDFlash2TapEnabled(self: *MetalExecutor, slot: u32, enabled: bool) void {
        if (self.slotStatePtr(slot)) |sl| {
            sl.dflash2_tap_enabled = enabled;
        }
    }

    /// Enables/disables per-slot MTP trunk observation (`encodeObserveTrunk`).
    /// Set to `false` on non-speculative requests so plain decode pays zero observe overhead.
    pub fn setSlotMtpObserveEnabled(self: *MetalExecutor, slot: u32, enabled: bool) void {
        if (self.slotStatePtr(slot)) |sl| {
            sl.mtp_observe_enabled = enabled;
        }
    }

    pub fn dflash2SlidingWindow(self: *const MetalExecutor) u32 {
        return if (self.dflash2) |dw| dw.config.sliding_window else 0;
    }

    /// Fail-closed slot rewind (qwen4#14):
    /// - `new_len == 0`: unconditional full reset of all recurrent, KV, QSA, PLE, and drafter state.
    /// - `new_len == sl.kv_pos`: no-op.
    /// - `0 < new_len < sl.kv_pos`: refused (`error.UnsupportedPartialRewind`) with zero mutation.
    /// - `new_len > sl.kv_pos`: refused (`error.InvalidRewindLength`) with zero mutation.
    pub fn rewindSlotState(self: *MetalExecutor, slot: u32, new_len: u32) ExecutorError!void {
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        if (new_len == 0) {
            self.resetSlotStateForce(slot);
            return;
        }
        self.discardPendingMtpLazyForSlot(slot);
        if (self.pending_plain_len > 0) return error.PlainPipeInFlight;
        if (sl.plain_pipe_discarded) return error.SlotDiscardedPlainPipe;
        if (new_len == sl.kv_pos) return;
        if (new_len < sl.kv_pos) return error.UnsupportedPartialRewind;
        return error.InvalidRewindLength;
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

    /// Single owner for translating a caller-supplied plain next-chunk lookahead into the exact
    /// token slice that the next prefill call will consume at `pos == 0`:
    /// - Interior next chunk (`next_emit_logits == false`): `next_tokens[0..@min(len, exec_chunk)]`.
    /// - Multi-token final next chunk (`next_emit_logits == true, len > 1`): Phase 1A's first
    ///   sub-chunk `next_tokens[0..@min(len - 1, exec_chunk)]`.
    /// - 1-token final next chunk (`next_emit_logits == true, len == 1`): `prefix_len == 0` -> `&.{}`
    ///   (skips async prefetch since Phase 1B runs `m = 1` with `prefix_len == 0` and would never
    ///   consume a cross-chunk prefix prefetch).
    pub fn planLookaheadPrefetchSlice(
        lookahead: ?ChunkPleLookahead,
        exec_chunk: usize,
    ) []const u32 {
        const la = lookahead orelse return &.{};
        if (la.next_tokens.len == 0) return &.{};
        const next_split = planPrefillSplit(.prefill, la.next_emit_logits, la.next_tokens.len);
        const take = @min(next_split.prefix_len, @max(exec_chunk, 1));
        return la.next_tokens[0..take];
    }

    fn willLogStepTiming(self: *const MetalExecutor, m: usize) bool {
        return self.step_log_count < 16 or m >= 512;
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
        // Rows read ahead for the next chunk count in the step that they overlap, except the wait.
        const ple: ple_storage.PleDiskTable.Timing = if (self.ple_disk) |pd| pd.takeTiming() else .{};
        if (call_idx < 16 or m >= 512 or rt_delta > 0) {
            const commit_wait_ms = rcpt.wall_elapsed_ms - rcpt.encode_elapsed_ms;
            const host_overhead_ms = commit_wait_ms - rcpt.gpu_elapsed_ms;
            const lazy_kept_pct: f64 = if (self.mtp_lazy_built > 0)
                100.0 * @as(f64, @floatFromInt(self.mtp_lazy_kept)) / @as(f64, @floatFromInt(self.mtp_lazy_built))
            else
                0.0;
            std.debug.print(
                "qwen4[step_timing]: call={d} phase={s} m={d} kv_pos={d} emit={} cbs={d} max_inflight={d} cap_waits={d} encode_ms={d:.2} gpu_ms={d:.2} wall_ms={d:.2} commit_wait_ms={d:.2} host_overhead_ms={d:.2} rt_jit_delta={d} ple_wait_ms={d:.2} ple_copy_ms={d:.2} ple_threads_ms={d:.2} ple_read_threads_ms={d:.2} ple_rows={d} ple_reads={d} lazy_built={d} lazy_kept={d} lazy_kept_pct={d:.1} lazy_refused={d}\n",
                .{
                    call_idx,
                    phase,
                    m,
                    kv_pos_before,
                    emit_logits,
                    rcpt.command_buffers,
                    rcpt.max_inflight,
                    rcpt.cap_waits,
                    rcpt.encode_elapsed_ms,
                    rcpt.gpu_elapsed_ms,
                    rcpt.wall_elapsed_ms,
                    commit_wait_ms,
                    host_overhead_ms,
                    rt_delta,
                    gpu_step.elapsedMs(0, ple.wait_ns),
                    gpu_step.elapsedMs(0, ple.copy_ns),
                    gpu_step.elapsedMs(0, ple.busy_ns),
                    gpu_step.elapsedMs(0, ple.read_ns),
                    ple.rows,
                    ple.reads,
                    self.mtp_lazy_built,
                    self.mtp_lazy_kept,
                    lazy_kept_pct,
                    self.mtp_lazy_boundary_refused,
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
        if (self.dflash2 == null) return null;
        const ds = self.dflash2Slot(slot) orelse return null;
        return self.prepareDFlash2Append(ds);
    }

    /// Same, for the pending rows of `ds`, which can be a part of those of the slot.
    fn prepareDFlash2Append(self: *MetalExecutor, ds: *const drafter_dflash2.DFlash2SlotState) ExecutorError!?PreparedPendingDFlash2Append {
        const dw = &self.dflash2.?;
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
        if (self.dflash2 == null) return;
        const ds = self.dflash2Slot(slot) orelse return;
        self.finishTurnRings(slot);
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
            self.fcCache(),
            &enc,
            &sc_cur,
            prep.pos_arr,
            dw,
            &prep.ds_before,
            self.promptTaps(),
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
        return self.executeForwardAndUpdateDFlash2WithTopKAndPrefetch(
            slot,
            tokens,
            regime,
            emit_logits,
            null,
            null,
            null,
            ple_ngram,
            telemetry,
            tap_policy,
        );
    }

    fn executeForwardAndUpdateDFlash2WithPrefetch(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        regime: forward_plan.ExecRegime,
        emit_logits: bool,
        pregathered_ple: ?forward_dataflow.PreGatheredPle,
        post_commit_prefetch: ?forward_dataflow.PostCommitPlePrefetch,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
        tap_policy: DFlash2TapPolicy,
    ) ExecutorError!gpu_step.StepReceipt {
        return self.executeForwardAndUpdateDFlash2WithTopKAndPrefetch(
            slot,
            tokens,
            regime,
            emit_logits,
            null,
            pregathered_ple,
            post_commit_prefetch,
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
        return self.executeForwardAndUpdateDFlash2WithTopKAndPrefetch(
            slot,
            tokens,
            regime,
            emit_logits,
            topk_out_opt,
            null,
            null,
            ple_ngram,
            telemetry,
            tap_policy,
        );
    }

    fn executeForwardAndUpdateDFlash2WithTopKAndPrefetch(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        regime: forward_plan.ExecRegime,
        emit_logits: bool,
        topk_out_opt: ?forward_dataflow.TopKOutSpec,
        pregathered_ple: ?forward_dataflow.PreGatheredPle,
        post_commit_prefetch: ?forward_dataflow.PostCommitPlePrefetch,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
        tap_policy: DFlash2TapPolicy,
    ) ExecutorError!gpu_step.StepReceipt {
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        const kv0 = sl.kv_pos;
        const do_df2_tap = (regime != .tree_verify and
            sl.dflash2_tap_enabled and
            tap_policy.allow_tap and
            self.dflash2 != null and
            self.dflash2Slot(slot) != null);
        var tap_views: [spec_decode.MAX_DFLASH2_TAPS]qs.Tensor = undefined;
        if (do_df2_tap) {
            const dw = &self.dflash2.?;
            try self.takePromptTaps(slot);
            const ds = self.dflash2Slot(slot).?;
            const prompt_taps = self.promptTaps();
            if (!tap_policy.defer_append and ds.pending_append_rows > 0) {
                try self.flushPendingDFlash2AppendSync(slot);
            }
            const win = dw.config.sliding_window;
            const avail_rows: u32 = self.dflash2_slots[0].tapRows() -| tap_policy.tap_row_offset;
            const max_rows: u32 = @min(tap_policy.max_rows_override orelse win, avail_rows);
            if (max_rows > 0) {
                const row_off_b: usize = @as(usize, tap_policy.tap_row_offset) * @as(usize, dw.config.hidden_size) * 2;
                for (0..dw.config.num_target_layers) |ti| {
                    tap_views[ti] = if (row_off_b > 0)
                        try prompt_taps[ti].advanceBytes(row_off_b)
                    else
                        prompt_taps[ti];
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

        const cached_ple_opt: ?forward_dataflow.PleCachedStepInput = if (self.ple_disk) |pd| .{
            .ple_disk = pd,
            .pregathered = pregathered_ple,
        } else null;

        const rcpt = try forward_dataflow.executeForwardStepTreeWithTopKAndCachedPle(
            self.fcCtx(),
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
            cached_ple_opt,
            post_commit_prefetch,
            ple_ngram,
            telemetry,
            self.willLogStepTiming(tokens.len),
            self.hint4l_thresholds,
            if (self.form_table) |*ft| ft else null,
            self.speedBorders(),
        );

        if (do_df2_tap and sl.dflash2_tap_captured_rows > 0) {
            const dw = &self.dflash2.?;
            const ds = self.dflash2Slot(slot).?;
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
                self.fcCache(),
                &enc,
                &sc_cur,
                pos_arr,
                dw,
                ds,
                self.promptTaps(),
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

    pub fn hasPendingBatchedDecode(self: *const MetalExecutor) bool {
        return self.pending_batched != null;
    }

    fn bf16RowAllFinite(row: []const u16) bool {
        for (row) |bits| {
            if ((bits & 0x7F80) == 0x7F80) return false;
        }
        return true;
    }

    fn f32RowAllFinite(row: []const f32) bool {
        for (row) |v| {
            if (!std.math.isFinite(v)) return false;
        }
        return true;
    }

    /// What `submitBatchedDecode` and `submitBatchedDecodeTopK` need for a step in which every request has one row.
    const PlainRequests = struct {
        group: forward_dataflow.GroupRows,
        slots: []const *forward_dataflow.SlotDataflowState,
        lists: forward_dataflow.GroupStepLists,
        batched_meta: []forward_dataflow.BatchedRequestMeta,
    };

    /// Refuses the step or takes its memory. It changes nothing in a request.
    fn takePlainRequests(self: *MetalExecutor, slots: []const u32, tokens: []const u32) ExecutorError!PlainRequests {
        try self.requireGroupPlan(.{ .plain = .{ .slots = slots, .tokens = tokens } });
        const memory = self.group_memory.?;
        const work = memory.startWork();
        const states = try work.alloc(*forward_dataflow.SlotDataflowState, slots.len);
        for (slots, states) |slot, *state| state.* = self.slotStatePtr(slot).?;
        return .{
            .group = try memory.takeRequests(slots, memory.requests.ones[0..slots.len]),
            .slots = states,
            .lists = try .init(work, slots.len),
            .batched_meta = memory.requests.batched_meta[0..slots.len],
        };
    }

    /// The outcome of the step `pb` before its rows are read.
    fn startOutcome(self: *MetalExecutor, pb: *const PendingBatchedDecode, receipt: gpu_step.StepReceipt) BatchedDecodeOutcome {
        const memory = self.group_memory.?;
        const gone = memory.requests.out_gone[0..pb.count];
        @memcpy(gone, pb.gone);
        const row_finite = memory.requests.row_finite[0..pb.count];
        @memset(row_finite, true);
        const out_tokens = memory.rows.out_tokens[0..pb.group.total];
        @memset(out_tokens, 0);
        const draft_tokens = memory.rows.draft_tokens[0..pb.group.total];
        @memset(draft_tokens, 0);
        return .{
            .receipt = receipt,
            .count = pb.count,
            .row_finite = row_finite,
            .gone = gone,
            .out_tokens = out_tokens,
            .draft_tokens = draft_tokens,
        };
    }

    /// Submits a batched Metal decode step for 2 or more requests asynchronously (`step.commitAsync()`)
    /// so the host can stream the previous step's tokens to the HTTP server while the GPU runs.
    pub fn submitBatchedDecode(
        self: *MetalExecutor,
        slots: []const u32,
        tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        const taken = try self.takePlainRequests(slots, tokens);
        self.discardPendingChunkPlePrefetch();
        self.discardPendingMtpLazyAll();
        self.discardPendingPlainGreedyAll();

        const t_start_ns = gpu_step.monotonicNowNs();
        const rt0 = self.last_runtime_compile_count;
        try self.scratch_arena.reset();
        var prep = try forward_dataflow.prepareGroupStep(
            self.ctx.dev,
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            tokens,
            taken.group,
            taken.slots,
            taken.batched_meta,
            taken.lists,
            self.ple_disk,
            ple_ngram,
            self.hint4l_thresholds,
            self.groupDense(),
            self.groupGdnQuant(),
            self.groupExpertsRegdirect(),
            self.groupQ2Head(),
            self.speedBorders(),
        );
        prep.form_table = if (self.form_table) |*ft| ft else null;

        var step = try gpu_step.StepScope.begin(&self.ctx, &self.scratch_arena);
        step.track_inflight = self.willLogStepTiming(slots.len);
        errdefer step.abort();
        // It has a row for every row of a step (`perSlotStateParams`).
        const dst_logits = self.slot_states[0].logits_f32;
        const meta = try forward_dataflow.encodeBatchedDecodeStepIntoEncoder(
            self.ctx.dev,
            self.fcCache(),
            &step.enc,
            &self.ctx,
            &step,
            &self.scratch_arena,
            &prep,
            &self.weights,
            self.cfg,
            self.active_route,
            taken.slots,
            .{ .f32_host = dst_logits },
            telemetry,
        );
        const t_before_commit_ns = gpu_step.monotonicNowNs();
        try self.sendGroupCall(.{ .plain = .{ .slots = slots, .tokens = tokens } });
        try step.commitAsyncFinal();
        self.adjustBlocksInFlight(slots, 1);
        self.pending_batched = .{
            .mode = .f32_host,
            .slots = self.group_memory.?.requests.slots[0..slots.len],
            .count = slots.len,
            .group = taken.group,
            .gone = self.group_memory.?.requests.gone[0..slots.len],
            .step = step,
            .meta = meta,
            .t_start_ns = t_start_ns,
            .t_before_commit_ns = t_before_commit_ns,
            .rt0 = rt0,
        };
    }

    /// Awaits an in-flight `.f32_host` batched decode step, checks finiteness **per request**
    /// (healthy requests advance cursors and populate `out_logits_opt`; non-finite row(s) are
    /// flagged `row_finite[bi] = false` without advancing cursors), and fails closed on CB error.
    pub fn finishBatchedDecode(
        self: *MetalExecutor,
        telemetry: *const telemetry_mod.CallTelemetry,
        out_logits_opt: ?[]f32,
    ) ExecutorError!BatchedDecodeOutcome {
        var pb = self.pending_batched orelse return error.InvalidShape;
        if (pb.mode != .f32_host) return error.InvalidShape;
        self.pending_batched = null;
        defer self.adjustBlocksInFlight(pb.slots[0..pb.count], -1);

        const vocab: usize = @intCast(self.cfg.vocab_size);
        if (out_logits_opt) |out| {
            if (out.len < pb.count * vocab) {
                _ = pb.step.waitSubmitted() catch {};
                return error.InvalidShape;
            }
        }
        const tm = try (pb.waited orelse pb.step.waitSubmitted());
        const t_after_commit_ns = gpu_step.monotonicNowNs();

        const dst_logits = self.slot_states[0].logits_f32;
        const out_res = self.startOutcome(&pb, .{
            .active_route = self.active_route,
            .command_buffers = pb.step.total_cbs,
            .host_sync_drains = 0,
            .gpu_elapsed_ms = tm.elapsedMs(),
            .encode_elapsed_ms = gpu_step.elapsedMs(pb.t_start_ns, pb.t_before_commit_ns),
            .wall_elapsed_ms = gpu_step.elapsedMs(pb.t_start_ns, t_after_commit_ns),
            .total_kernel_calls = telemetry.total(),
            .max_inflight = pb.step.max_inflight,
            .cap_waits = pb.step.cap_waits,
        });

        for (0..pb.count) |bi| {
            if (pb.gone[bi]) {
                out_res.row_finite[bi] = false;
                continue;
            }
            const row = sliceRowF32(dst_logits, bi, vocab) orelse {
                out_res.row_finite[bi] = false;
                continue;
            };
            var ok = true;
            for (row) |v| {
                if (!std.math.isFinite(v)) {
                    ok = false;
                    break;
                }
            }
            out_res.row_finite[bi] = ok;
        }

        // Advance cursors ONLY for healthy rows; leave non-finite rows unadvanced for isolation+reset.
        for (0..pb.count) |bi| {
            if (!out_res.row_finite[bi]) continue;
            if (self.slotStatePtr(pb.slots[bi])) |sl| {
                forward_dataflow.advanceBatchedSlotCursorOne(sl, &pb.meta, bi);
            }
        }

        if (out_logits_opt) |out| {
            for (0..pb.count) |bi| {
                if (!out_res.row_finite[bi]) continue;
                const row = sliceRowF32(dst_logits, bi, vocab).?;
                @memcpy(out[bi * vocab .. (bi + 1) * vocab], row);
            }
        }
        var slot0_bi: ?usize = null;
        for (pb.slots[0..pb.count], 0..) |sl_idx, bi| {
            if (!out_res.row_finite[bi]) continue;
            if (sl_idx == 0) {
                slot0_bi = bi;
                continue;
            }
            const src_row = sliceRowF32(dst_logits, bi, vocab).?;
            if (self.slotStatePtr(sl_idx)) |sl| {
                if (sliceRowF32(sl.logits_f32, 0, vocab)) |dst_row| {
                    @memcpy(dst_row, src_row);
                }
            }
        }
        if (slot0_bi) |bi| {
            if (bi != 0) {
                const src_row = sliceRowF32(dst_logits, bi, vocab).?;
                const dst_row = sliceRowF32(dst_logits, 0, vocab).?;
                @memcpy(dst_row, src_row);
            }
        }

        self.last_receipt = out_res.receipt;
        self.last_qsa_commit_requests_launches = pb.meta.qsa_commit_requests_launches;
        self.last_qsa_score_select_requests_launches = pb.meta.qsa_score_select_requests_launches;
        self.last_qsa_attention_requests_launches = pb.meta.qsa_attention_requests_launches;
        self.last_qsa_prep_chunks_max = pb.meta.qsa_prep_chunks_max;
        self.last_gdn_decode_pool_launches = pb.meta.gdn_decode_pool_launches;
        self.last_regdirect_moe_launches = pb.meta.regdirect_moe_launches;
        const kv0 = if (self.slotStateConstPtr(pb.slots[0])) |s0| s0.kv_pos -| 1 else 0;
        self.logStepTiming("batch_decode", pb.count, kv0, true, out_res.receipt, pb.rt0);
        return out_res;
    }

    /// Executes a batched Metal decode step synchronously (wraps `submitBatchedDecode`
    /// + `finishBatchedDecode`; returns `error.NonFiniteLogits` if any row is non-finite).
    pub fn runBatchedDecodeStep(
        self: *MetalExecutor,
        slots: []const u32,
        tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
        out_logits_opt: ?[]f32,
    ) ExecutorError!gpu_step.StepReceipt {
        const vocab: usize = @intCast(self.cfg.vocab_size);
        if (out_logits_opt) |out| {
            if (out.len < slots.len * vocab) return error.InvalidShape;
        }
        try self.submitBatchedDecode(slots, tokens, ple_ngram, telemetry);
        const res = try self.finishBatchedDecode(telemetry, out_logits_opt);
        for (0..res.count) |bi| {
            if (!res.row_finite[bi]) return error.NonFiniteLogits;
        }
        return res.receipt;
    }

    /// Submits a batched Metal greedy decode step asynchronously (`step.commitAsync()`),
    /// using the exact solo plain-greedy final step (`encodeServedLmHead(.bf16_only)` +
    /// `encodeTopKFiniteBf16(k_req = 1, suppress_mask)`).
    pub fn submitBatchedDecodeGreedy(
        self: *MetalExecutor,
        slots: []const u32,
        tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        if (tokens.len != slots.len) return error.InvalidShape;
        return self.submitGroupGreedy(slots, tokens, self.oneRowEach(slots.len) orelse return error.InvalidShape, ple_ngram, telemetry);
    }

    /// One step for several requests. `tokens` holds `rows[i]` tokens for `slots[i]`, one request after the other. With
    /// one row the request decodes. With more, the first is its next token and the others are drafts in a line: the
    /// step checks them and changes nothing in the request until `commitSpeculativeRound`. Such a request needs a verify
    /// capture (`lendVerifyCapture`). `finishBatchedDecodeGreedy` gives the tokens.
    pub fn submitGroupGreedy(
        self: *MetalExecutor,
        slots: []const u32,
        tokens: []const u32,
        rows: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        return self.submitGroup(slots, tokens, rows, 1, ple_ngram, telemetry);
    }

    /// The same, with the best `k_req` tokens of each row for the host (`GroupSampleOut` of `finishGroupStep`).
    pub fn submitGroup(
        self: *MetalExecutor,
        slots: []const u32,
        tokens: []const u32,
        rows: []const u32,
        k_req: u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        if (k_req == 0 or k_req > qwen4_model.dispatch.MAX_GPU_TOPK or k_req > self.cfg.vocab_size) return error.InvalidShape;
        try self.requireGroupPlan(.{ .step = .{ .slots = slots, .tokens = tokens, .rows = rows } });
        const memory = self.group_memory.?;
        const group = try memory.takeRequests(slots, rows);

        const work = memory.startWork();
        const active_slots = try work.alloc(*forward_dataflow.SlotDataflowState, slots.len);
        const rings = try work.alloc(?*drafter_dflash2.DFlash2SlotState, slots.len);
        @memset(rings, null);
        const lists: forward_dataflow.GroupStepLists = try .init(work, slots.len);
        for (slots, active_slots) |slot, *active| active.* = self.slotStatePtr(slot).?;
        const gdn_rounds = forward_dataflow.inGdnRounds(active_slots[0]);

        // From here on, state changes.
        self.discardPendingChunkPlePrefetch();
        self.discardPendingMtpLazyAll();
        self.discardPendingPlainGreedyAll();
        const b_i32: i32 = @intCast(group.total);

        // Only a step with a request that drafts feeds the drafter. Without one it is the plain step.
        var feeds = group.anyChecks();
        for (active_slots) |sl| feeds = feeds or sl.dflash2_tap_enabled;
        if (group.anyChecks() and self.dflash2 != null) _ = try self.groupCaptures();
        const taps: ?[]const qs.Tensor = if (self.group_captures) |gc| (if (self.dflash2) |*dw| (if (feeds) gc.taps[0..dw.config.num_target_layers] else null) else null) else null;
        if (taps != null) {
            for (slots, active_slots, rings) |sl_idx, sl, *ring| {
                if (!sl.dflash2_tap_enabled) continue;
                const ds = self.dflash2Slot(sl_idx) orelse continue;
                try self.flushPendingDFlash2AppendSync(sl_idx);
                // Rings that miss tokens stay as they are. So `mayDraft` stays false until the request ends.
                if (ds.completeAt(sl.kv_pos)) ring.* = ds;
            }
        }

        const t_start_ns = gpu_step.monotonicNowNs();
        const rt0 = self.last_runtime_compile_count;
        try self.scratch_arena.reset();
        const ring_pos = try self.scratch_arena.allocTensor(&.{ @intCast(slots.len), 2 }, .int32);

        const k_i32: i32 = @intCast(k_req);
        const out_idx_gpu = try self.scratch_arena.allocTensor(&.{ b_i32, k_i32 }, .int32);
        const out_val_gpu = try self.scratch_arena.allocTensor(&.{ b_i32, k_i32 }, .float32);
        const part_val_gpu = try self.scratch_arena.allocTensor(&.{ b_i32, 64 * k_i32 }, .float32);
        const part_idx_gpu = try self.scratch_arena.allocTensor(&.{ b_i32, 64 * k_i32 }, .int32);
        const nonfinite_flag = try self.scratch_arena.allocTensor(&.{1}, .uint32);
        nonfinite_flag.hostSlice(u32).?[0] = 0;

        var prep = try forward_dataflow.prepareGroupStep(
            self.ctx.dev,
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            tokens,
            group,
            active_slots,
            memory.requests.batched_meta[0..slots.len],
            lists,
            self.ple_disk,
            ple_ngram,
            self.hint4l_thresholds,
            self.groupDense(),
            self.groupGdnQuant(),
            self.groupExpertsRegdirect(),
            self.groupQ2Head(),
            self.speedBorders(),
        );
        prep.form_table = if (self.form_table) |*ft| ft else null;
        if (taps) |t| prep.dflash2_tap = self.dflash2.?.config.toTapSpec(self.dflash2_tap_mode, self.dflash2_layer_shift, self.groupRows(), t);
        if (self.group_captures) |gc| if (forward_dataflow.sharesQsaRows(&self.cfg, &group, active_slots)) {
            if (group.total > @as(u32, @intCast(gc.qsa_rows.max_rows))) return error.InvalidShape;
            prep.qsa_rows = gc.qsa_rows;
        };
        prep.gdn_rounds = gdn_rounds;
        for (active_slots, rings, 0..) |sl, ring, bi| {
            if (ring == null) continue;
            const pos = ring_pos.hostSlice(i32).?[2 * bi ..][0..2];
            pos.* = .{ @intCast(sl.kv_pos), 1 };
        }

        var step = try gpu_step.StepScope.begin(&self.ctx, &self.scratch_arena);
        step.track_inflight = self.willLogStepTiming(group.total);
        errdefer step.abort();
        const meta = try forward_dataflow.encodeBatchedDecodeStepIntoEncoder(
            self.ctx.dev,
            self.fcCache(),
            &step.enc,
            &self.ctx,
            &step,
            &self.scratch_arena,
            &prep,
            &self.weights,
            self.cfg,
            self.active_route,
            active_slots,
            .{ .topk = .{
                .k_req = k_req,
                .out_idx = out_idx_gpu,
                .out_val = out_val_gpu,
                .part_val = part_val_gpu,
                .part_idx = part_idx_gpu,
                .nonfinite_flag = nonfinite_flag,
                .scratch_logits_f32 = self.slot_states[0].logits_f32,
            } },
            telemetry,
        );
        // A request with one row is done after this step, so its row goes into its rings now. The others append what is
        // accepted when they commit.
        const ring_plans = memory.requests.ring_plans[0..slots.len];
        var ring_sc = drafter_dflash2.ScratchCursor.fromArena(&self.scratch_arena);
        const ring_sc_start = ring_sc.save();
        for (rings, 0..) |ring, bi| {
            const ds = ring orelse continue;
            if (group.checks(bi)) continue;
            var row_taps: [spec_decode.MAX_DFLASH2_TAPS]qs.Tensor = undefined;
            for (taps.?, 0..) |t, ti| row_taps[ti] = try tapRow(t, group.first[bi], 1);
            step.enc.memoryBarrierBuffers();
            ring_sc.rewind(ring_sc_start);
            const pos = try forward_dataflow.viewAs(try ring_pos.advanceBytes(bi * 2 * @sizeOf(i32)), &.{2}, .int32);
            ring_plans[bi] = try drafter_dflash2.encodeAppendContext(self.ctx.dev, self.fcCache(), &step.enc, &ring_sc, pos, &self.dflash2.?, ds, row_taps[0..taps.?.len], 1);
        }
        const t_before_commit_ns = gpu_step.monotonicNowNs();
        try self.sendGroupCall(.{ .step = .{ .slots = slots, .tokens = tokens, .rows = rows } });
        try step.commitAsyncFinal();
        self.adjustBlocksInFlight(slots, 1);
        @memcpy(memory.rows.tokens[0..tokens.len], tokens);
        self.pending_batched = .{
            .mode = .bf16_greedy,
            .slots = memory.requests.slots[0..slots.len],
            .count = slots.len,
            .group = group,
            .tokens = memory.rows.tokens[0..tokens.len],
            .ring_plans = ring_plans,
            .gone = memory.requests.gone[0..slots.len],
            .has_taps = taps != null,
            .k_req = k_req,
            .lm_out_mode = forward_dataflow.selectLmHeadOutputMode(self.weights.lm_head, group.total, false, k_req),
            .step = step,
            .meta = meta,
            .out_idx_gpu = out_idx_gpu,
            .out_val_gpu = out_val_gpu,
            .nonfinite_flag = nonfinite_flag,
            .logits_bf16 = if (meta.q2_lm_head_used) null else if (prep.sc.logits_bf16) |lb| lb.hostSlice(u16) else null,
            .logits_f32 = if (meta.q2_lm_head_used) null else self.slot_states[0].logits_f32.hostSlice(f32),
            .q2_out_v = if (meta.q2_lm_head_used) (if (prep.sc.q2_lm_out_v) |ov| ov.hostSlice(f32) else null) else null,
            .t_start_ns = t_start_ns,
            .t_before_commit_ns = t_before_commit_ns,
            .rt0 = rt0,
        };
    }

    fn tapRow(t: qs.Tensor, first: u32, rows: u32) qs.Error!qs.Tensor {
        const width: usize = @intCast(t.shape[1]);
        return forward_dataflow.viewAs(try t.advanceBytes(@as(usize, first) * width * @sizeOf(u16)), &.{ @intCast(rows), t.shape[1] }, .bfloat16);
    }

    /// Awaits an in-flight `.bf16_greedy` batched decode step. On healthy steps (`nonfinite_flag == 0`),
    /// pays zero per-row scan cost; if `nonfinite_flag != 0`, isolates exact non-finite row(s) so
    /// healthy requests commit normally while only bad row(s) fail+reset. On CB error, returns error.
    pub fn finishBatchedDecodeGreedy(
        self: *MetalExecutor,
        telemetry: *const telemetry_mod.CallTelemetry,
    ) ExecutorError!BatchedDecodeOutcome {
        return self.finishGroupStep(telemetry, null);
    }

    /// What the host samples from: for each row of the step its best `k_req` tokens, and for each request what its
    /// drafts were drawn from, if this step made them.
    pub const GroupSampleOut = struct {
        vals: []f32,
        ids: []i32,
        probs: []DraftProbs,
    };

    /// `finishBatchedDecodeGreedy` for a step with any `k_req`.
    pub fn finishGroupStep(
        self: *MetalExecutor,
        telemetry: *const telemetry_mod.CallTelemetry,
        sample_out: ?GroupSampleOut,
    ) ExecutorError!BatchedDecodeOutcome {
        var pb = self.pending_batched orelse return error.InvalidShape;
        if (pb.mode != .bf16_greedy) return error.InvalidShape;
        const k_us: usize = @max(pb.k_req, 1);
        self.pending_batched = null;
        defer self.adjustBlocksInFlight(pb.slots[0..pb.count], -1);

        const tm = try (pb.waited orelse pb.step.waitSubmitted());
        // As after a fault of the GPU: the step is over, and its requests end.
        const fits = if (sample_out) |so|
            so.vals.len >= pb.group.total * k_us and so.ids.len >= pb.group.total * k_us and (pb.sampled_drafts == null or so.probs.len >= pb.count)
        else
            k_us == 1 and pb.sampled_drafts == null;
        if (!fits) return error.InvalidShape;
        const t_after_commit_ns = gpu_step.monotonicNowNs();
        self.last_bf16_logits_for_test = pb.logits_bf16;

        var out_res = self.startOutcome(&pb, .{
            .active_route = self.active_route,
            .command_buffers = pb.step.total_cbs,
            .host_sync_drains = 0,
            .gpu_elapsed_ms = tm.elapsedMs(),
            .encode_elapsed_ms = gpu_step.elapsedMs(pb.t_start_ns, pb.t_before_commit_ns),
            .wall_elapsed_ms = gpu_step.elapsedMs(pb.t_start_ns, t_after_commit_ns),
            .total_kernel_calls = telemetry.total(),
            .max_inflight = pb.step.max_inflight,
            .cap_waits = pb.step.cap_waits,
        });

        out_res.logits = .ofNewestStep(
            if (pb.lm_out_mode == .f32_host) .{ .f32 = pb.logits_f32 orelse &.{} } else .{ .bf16 = pb.logits_bf16 orelse &.{} },
            pb.group.total,
            self.cfg.vocab_size,
        );

        // Finalize any Round N-1 commits fused into this CB BEFORE `gdn_round.checked()` flips
        // the bank and resets `prev_acc` to 0 for Round N.
        if (pb.fused_commits.len > 0) {
            for (pb.fused_commits) |*fc| {
                // `planGroupStep` takes only commits of requests in the step. One that has left has a new state.
                const bi = std.mem.indexOfScalar(u32, pb.slots[0..pb.count], fc.slot) orelse unreachable;
                if (pb.gone[bi]) continue;
                const sl = self.slotStatePtr(fc.slot) orelse continue;
                const vc = if (sl.verify_capture) |*v| v else continue;
                try finalizeCommitSlotCursors(
                    sl,
                    vc,
                    null,
                    self.dflash2Slot(fc.slot),
                    fc.df2_plan_opt,
                    fc.base_pos,
                    fc.k_commit,
                    fc.n_full,
                    fc.pending_nb[0..fc.n_full],
                    fc.pending_tl[0..fc.n_full],
                    fc.ple_conv_committed,
                    pb.fused_ple_ngram,
                    fc.verified_tokens[0..fc.k_commit],
                    false,
                );
            }
            self.fused_commit_draft_rounds += 1;
        }

        const in_rounds = pb.meta.gdn_round_launches > 0;
        if (in_rounds) for (pb.slots[0..pb.count], pb.gone[0..pb.count]) |slot, gone| {
            if (!gone) if (self.slotStatePtr(slot)) |sl| sl.gdn_round.?.checked();
        };

        // `#237 B1` draft non-finiteness isolation when Draft + Verify are fused into one CB:
        // Round N-1 commits above already succeeded cleanly; discard Round N verify without failing slots.
        if (pb.draft_ids_gpu) |dids_t| {
            const draft_nf = if (pb.draft_nonfinite_flag) |dnf| dnf.hostSlice(u32).?[0] else 0;
            var draft_ok = draft_nf == 0;
            if (draft_ok) {
                if (dids_t.hostSlice(i32)) |dids_s| {
                    gpu_token_ids.read(dids_s[0..pb.group.total], self.cfg.vocab_size, out_res.draft_tokens[0..pb.group.total]) catch {
                        draft_ok = false;
                    };
                } else {
                    draft_ok = false;
                }
            }
            if (draft_ok) if (pb.sampled_drafts) |*s| for (0..pb.count) |bi| {
                const drafts = out_res.draft_tokens[pb.group.first[bi]..][1..pb.group.rows[bi]];
                s.read(bi, drafts, &sample_out.?.probs[bi]) catch {
                    draft_ok = false;
                    break;
                };
            };
            if (!draft_ok) {
                for (pb.slots[0..pb.count], pb.gone[0..pb.count]) |slot, gone| {
                    if (gone) continue;
                    if (self.slotStatePtr(slot)) |sl| {
                        if (sl.verify_capture) |*vc| vc.clearActive();
                    }
                    self.returnVerifyCapture(slot);
                }
                out_res.draft_aborted = true;
                self.last_receipt = out_res.receipt;
                self.last_qsa_commit_requests_launches = pb.fused_qsa_commit_launches + pb.meta.qsa_commit_requests_launches;
                self.last_qsa_score_select_requests_launches = pb.meta.qsa_score_select_requests_launches;
                self.last_qsa_attention_requests_launches = pb.meta.qsa_attention_requests_launches;
                self.last_qsa_prep_chunks_max = pb.meta.qsa_prep_chunks_max;
                self.last_gdn_decode_pool_launches = pb.meta.gdn_decode_pool_launches;
                self.last_gdn_decode_pool_quant_launches = pb.meta.gdn_decode_pool_quant_launches;
                self.last_gdn_round_launches = pb.meta.gdn_round_launches;
                self.last_gdn_round_quant_launches = pb.meta.gdn_round_quant_launches;
                self.last_group_hc_reads = pb.meta.group_hc_reads;
                self.last_regdirect_moe_launches = pb.meta.regdirect_moe_launches;
                self.last_group_q2_head_used = pb.meta.q2_lm_head_used;
                return out_res;
            }
            @memcpy(pb.tokens[0..pb.group.total], out_res.draft_tokens[0..pb.group.total]);
        }

        const vocab: usize = @intCast(self.cfg.vocab_size);
        const nf_val = pb.nonfinite_flag.?.hostSlice(u32).?[0];
        if (nf_val != 0) {
            if (pb.meta.q2_lm_head_used) {
                if (pb.q2_out_v) |ov| {
                    const num_tgs: usize = pb.meta.q2_lm_head_num_tgs;
                    const per_row: usize = num_tgs * 4;
                    const bn: usize = pb.meta.q2_lm_head_bn;
                    const ov_mask: ?[]const u8 = if (self.weights.lm_head_q2) |q2| blk_om: {
                        if (!q2.has_suppress_mask) break :blk_om null;
                        const m_t = if (bn == 128) q2.out_v_mask_gemv else q2.out_v_mask_nax;
                        break :blk_om if (m_t) |mt| mt.hostSlice(u8) else null;
                    } else null;
                    const rem = vocab % bn;
                    const valid_per_row: usize = if (ov_mask != null or rem == 0 or rem >= 4) per_row else (num_tgs - 1) * 4 + rem;
                    var any_row_bad = false;
                    for (0..pb.count) |bi| {
                        const first_r: usize = pb.group.first[bi];
                        const n_r: usize = pb.group.rows[bi];
                        var ok = (first_r + n_r) * per_row <= ov.len;
                        if (ok) {
                            row_loop: for (first_r .. first_r + n_r) |r| {
                                const row_s = ov[r * per_row ..][0..valid_per_row];
                                for (row_s, 0..) |v, j| {
                                    if (ov_mask) |om| {
                                        if (j < om.len and om[j] != 0) continue;
                                    }
                                    if (!std.math.isFinite(v)) {
                                        ok = false;
                                        break :row_loop;
                                    }
                                }
                            }
                        }
                        if (!ok) any_row_bad = true;
                        out_res.row_finite[bi] = ok;
                    }
                    // Fail closed if `nonfinite_flag != 0` fired without any row showing non-finite `out_v`.
                    if (!any_row_bad) {
                        for (0..pb.count) |bi| out_res.row_finite[bi] = false;
                    }
                } else {
                    for (0..pb.count) |bi| out_res.row_finite[bi] = false;
                }
            } else if (pb.lm_out_mode == .f32_host) {
                for (0..pb.count) |bi| {
                    const start = pb.group.first[bi] * vocab;
                    const end = start + pb.group.rows[bi] * vocab;
                    out_res.row_finite[bi] = if (pb.logits_f32) |lf| end <= lf.len and f32RowAllFinite(lf[start..end]) else false;
                }
            } else if (pb.logits_bf16) |lb| {
                for (0..pb.count) |bi| {
                    const start = pb.group.first[bi] * vocab;
                    const end = start + pb.group.rows[bi] * vocab;
                    out_res.row_finite[bi] = if (end <= lb.len) bf16RowAllFinite(lb[start..end]) else false;
                }
            } else {
                for (0..pb.count) |bi| out_res.row_finite[bi] = false;
            }
        }

        const ids_s = pb.out_idx_gpu.?.hostSlice(i32) orelse return error.InvalidShape;
        for (0..pb.count) |bi| {
            if (pb.gone[bi]) out_res.row_finite[bi] = false;
            if (!out_res.row_finite[bi]) continue;
            const first = pb.group.first[bi];
            const n = pb.group.rows[bi];
            const own_ids = ids_s[first * k_us ..][0 .. n * k_us];
            gpu_token_ids.check(own_ids, self.cfg.vocab_size) catch {
                out_res.row_finite[bi] = false;
                continue;
            };
            for (out_res.out_tokens[first..][0..n], 0..) |*t, r| t.* = @intCast(own_ids[r * k_us]);
            if (sample_out) |so| {
                const vals_s = pb.out_val_gpu.?.hostSlice(f32) orelse return error.InvalidShape;
                @memcpy(so.ids[first * k_us ..][0 .. n * k_us], own_ids);
                @memcpy(so.vals[first * k_us ..][0 .. n * k_us], vals_s[first * k_us ..][0 .. n * k_us]);
            }
            const sl = self.slotStatePtr(pb.slots[bi]) orelse continue;
            if (!pb.group.checks(bi)) {
                forward_dataflow.advanceBatchedSlotCursorOne(sl, &pb.meta, bi);
                if (in_rounds) sl.gdn_round.?.owe(1);
                if (pb.ring_plans[bi]) |plan| self.dflash2Slot(pb.slots[bi]).?.commitAppendPlan(plan);
                continue;
            }
            const vc = if (sl.verify_capture) |*v| v else {
                out_res.row_finite[bi] = false;
                continue;
            };
            vc.clearActive();
            vc.active_len = n;
            vc.active_kv_pos = sl.kv_pos;
            @memcpy(vc.active_tokens[0..n], pb.tokens[first..][0..n]);
            // As in a check of one request with drafts in a line.
            vc.gdn_full_accept_valid = true;
            vc.gdn_replay_valid = true;
            vc.gdn_in_rounds = in_rounds;
            sl.dirty = true;
            if (pb.meta.qsa_attention_requests_launches > 0) vc.qsa_group_rows = .{ .first = first, .step_rows = pb.group.total };
            if (pb.has_taps) {
                var own: [spec_decode.MAX_DFLASH2_TAPS]qs.Tensor = undefined;
                const all = for (self.group_captures.?.taps[0..vc.dflash2_num_taps], 0..) |t, ti| {
                    own[ti] = tapRow(t, first, n) catch break false;
                } else true;
                // Only this request has no result.
                if (!all) {
                    out_res.row_finite[bi] = false;
                    continue;
                }
                vc.dflash2_group_taps = own;
                vc.dflash2_captured_rows = n;
            }
        }

        self.last_receipt = out_res.receipt;
        self.last_qsa_commit_requests_launches = pb.fused_qsa_commit_launches + pb.meta.qsa_commit_requests_launches;
        self.last_qsa_score_select_requests_launches = pb.meta.qsa_score_select_requests_launches;
        self.last_qsa_attention_requests_launches = pb.meta.qsa_attention_requests_launches;
        self.last_qsa_prep_chunks_max = pb.meta.qsa_prep_chunks_max;
        self.last_gdn_decode_pool_launches = pb.meta.gdn_decode_pool_launches;
        self.last_gdn_decode_pool_quant_launches = pb.meta.gdn_decode_pool_quant_launches;
        self.last_gdn_round_launches = pb.meta.gdn_round_launches;
        self.last_gdn_round_quant_launches = pb.meta.gdn_round_quant_launches;
        self.last_group_hc_reads = pb.meta.group_hc_reads;
        self.last_regdirect_moe_launches = pb.meta.regdirect_moe_launches;
        self.last_group_q2_head_used = pb.meta.q2_lm_head_used;
        const kv0 = if (self.slotStateConstPtr(pb.slots[0])) |s0| s0.kv_pos -| 1 else 0;
        self.logStepTiming(if (pb.draft_ids_gpu != null) "group_1wait" else if (pb.group.anyChecks()) "group_check" else "batch_greedy", pb.group.total, kv0, true, out_res.receipt, pb.rt0);
        return out_res;
    }

    /// Executes a batched Metal greedy decode step synchronously (wraps
    /// `submitBatchedDecodeGreedy` + `finishBatchedDecodeGreedy`).
    pub fn runBatchedDecodeGreedyStep(
        self: *MetalExecutor,
        slots: []const u32,
        tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
        out_tokens: []u32,
    ) ExecutorError!gpu_step.StepReceipt {
        if (out_tokens.len < slots.len) return error.InvalidShape;
        try self.submitBatchedDecodeGreedy(slots, tokens, ple_ngram, telemetry);
        const res = try self.finishBatchedDecodeGreedy(telemetry);
        for (0..res.count) |bi| {
            if (!res.row_finite[bi]) return error.NonFiniteLogits;
            out_tokens[bi] = res.out_tokens[bi];
        }
        return res.receipt;
    }

    /// Submits a batched Metal GPU Top-K decode step (`k_req in 1..64`) asynchronously
    /// (`step.commitAsyncFinal()`), eliminating `[B, vocab]` F32 host copies and O(V) CPU sampling
    /// for card-sampling batches while supporting pool blocks and per-row NaN isolation.
    pub fn submitBatchedDecodeTopK(
        self: *MetalExecutor,
        slots: []const u32,
        tokens: []const u32,
        k_req: u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        if (k_req == 0 or k_req > qwen4_model.dispatch.MAX_GPU_TOPK or k_req > self.cfg.vocab_size) return error.InvalidShape;
        const taken = try self.takePlainRequests(slots, tokens);
        self.discardPendingChunkPlePrefetch();
        self.discardPendingMtpLazyAll();
        self.discardPendingPlainGreedyAll();
        const b_i32: i32 = @intCast(slots.len);
        const k_i32: i32 = @intCast(k_req);

        const t_start_ns = gpu_step.monotonicNowNs();
        const rt0 = self.last_runtime_compile_count;
        try self.scratch_arena.reset();

        const out_idx_gpu = try self.scratch_arena.allocTensor(&.{ b_i32, k_i32 }, .int32);
        const out_val_gpu = try self.scratch_arena.allocTensor(&.{ b_i32, k_i32 }, .float32);
        const part_cols: i32 = @intCast(64 * @as(usize, k_req));
        const part_val_gpu = try self.scratch_arena.allocTensor(&.{ b_i32, part_cols }, .float32);
        const part_idx_gpu = try self.scratch_arena.allocTensor(&.{ b_i32, part_cols }, .int32);
        const nonfinite_flag = try self.scratch_arena.allocTensor(&.{1}, .uint32);
        nonfinite_flag.hostSlice(u32).?[0] = 0;

        var prep = try forward_dataflow.prepareGroupStep(
            self.ctx.dev,
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            tokens,
            taken.group,
            taken.slots,
            taken.batched_meta,
            taken.lists,
            self.ple_disk,
            ple_ngram,
            self.hint4l_thresholds,
            self.groupDense(),
            self.groupGdnQuant(),
            self.groupExpertsRegdirect(),
            self.groupQ2Head(),
            self.speedBorders(),
        );
        prep.form_table = if (self.form_table) |*ft| ft else null;

        const lm_out_mode = forward_dataflow.selectLmHeadOutputMode(
            self.weights.lm_head,
            @intCast(slots.len),
            false,
            k_req,
        );

        var step = try gpu_step.StepScope.begin(&self.ctx, &self.scratch_arena);
        step.track_inflight = self.willLogStepTiming(slots.len);
        errdefer step.abort();
        const meta = try forward_dataflow.encodeBatchedDecodeStepIntoEncoder(
            self.ctx.dev,
            self.fcCache(),
            &step.enc,
            &self.ctx,
            &step,
            &self.scratch_arena,
            &prep,
            &self.weights,
            self.cfg,
            self.active_route,
            taken.slots,
            .{ .topk = .{
                .k_req = k_req,
                .out_idx = out_idx_gpu,
                .out_val = out_val_gpu,
                .part_val = part_val_gpu,
                .part_idx = part_idx_gpu,
                .nonfinite_flag = nonfinite_flag,
                .scratch_logits_f32 = self.slot_states[0].logits_f32,
            } },
            telemetry,
        );
        const t_before_commit_ns = gpu_step.monotonicNowNs();
        try self.sendGroupCall(.{ .plain = .{ .slots = slots, .tokens = tokens } });
        try step.commitAsyncFinal();
        self.adjustBlocksInFlight(slots, 1);
        self.pending_batched = .{
            .mode = .bf16_topk,
            .slots = self.group_memory.?.requests.slots[0..slots.len],
            .count = slots.len,
            .group = taken.group,
            .gone = self.group_memory.?.requests.gone[0..slots.len],
            .k_req = k_req,
            .lm_out_mode = lm_out_mode,
            .step = step,
            .meta = meta,
            .out_idx_gpu = out_idx_gpu,
            .out_val_gpu = out_val_gpu,
            .nonfinite_flag = nonfinite_flag,
            .logits_bf16 = if (prep.sc.logits_bf16) |lb| lb.hostSlice(u16) else null,
            .logits_f32 = self.slot_states[0].logits_f32.hostSlice(f32),
            .t_start_ns = t_start_ns,
            .t_before_commit_ns = t_before_commit_ns,
            .rt0 = rt0,
        };
    }

    /// Awaits an in-flight `.bf16_topk` batched decode step. On healthy steps (`nonfinite_flag == 0`),
    /// pays zero per-row scan cost; if `nonfinite_flag != 0`, isolates exact non-finite row(s) so
    /// healthy requests copy their Top-K values/IDs and advance cursors while only bad row(s)
    /// return `row_finite[bi] == false`. On CB error, returns error.
    pub fn finishBatchedDecodeTopK(
        self: *MetalExecutor,
        telemetry: *const telemetry_mod.CallTelemetry,
        out_vals: []f32,
        out_ids: []i32,
    ) ExecutorError!BatchedDecodeOutcome {
        var pb = self.pending_batched orelse return error.InvalidShape;
        if (pb.mode != .bf16_topk) return error.InvalidShape;
        self.pending_batched = null;
        defer self.adjustBlocksInFlight(pb.slots[0..pb.count], -1);

        const k_us: usize = @intCast(pb.k_req);
        const need = pb.count * k_us;
        if (out_vals.len < need or out_ids.len < need) {
            _ = (pb.waited orelse pb.step.waitSubmitted()) catch {};
            return error.InvalidShape;
        }
        const tm = try (pb.waited orelse pb.step.waitSubmitted());
        const t_after_commit_ns = gpu_step.monotonicNowNs();
        self.last_bf16_logits_for_test = pb.logits_bf16;

        const out_res = self.startOutcome(&pb, .{
            .active_route = self.active_route,
            .command_buffers = pb.step.total_cbs,
            .host_sync_drains = 0,
            .gpu_elapsed_ms = tm.elapsedMs(),
            .encode_elapsed_ms = gpu_step.elapsedMs(pb.t_start_ns, pb.t_before_commit_ns),
            .wall_elapsed_ms = gpu_step.elapsedMs(pb.t_start_ns, t_after_commit_ns),
            .total_kernel_calls = telemetry.total(),
            .max_inflight = pb.step.max_inflight,
            .cap_waits = pb.step.cap_waits,
        });

        const vocab: usize = @intCast(self.cfg.vocab_size);
        const nf_val = pb.nonfinite_flag.?.hostSlice(u32).?[0];
        if (nf_val != 0) {
            if (pb.lm_out_mode == .bf16_only) {
                if (pb.logits_bf16) |lb| {
                    for (0..pb.count) |bi| {
                        if (pb.gone[bi]) {
                            out_res.row_finite[bi] = false;
                            continue;
                        }
                        const start = bi * vocab;
                        out_res.row_finite[bi] = if (start + vocab <= lb.len) bf16RowAllFinite(lb[start .. start + vocab]) else false;
                    }
                } else {
                    for (0..pb.count) |bi| out_res.row_finite[bi] = false;
                }
            } else {
                if (pb.logits_f32) |lf| {
                    for (0..pb.count) |bi| {
                        if (pb.gone[bi]) {
                            out_res.row_finite[bi] = false;
                            continue;
                        }
                        const start = bi * vocab;
                        out_res.row_finite[bi] = if (start + vocab <= lf.len) f32RowAllFinite(lf[start .. start + vocab]) else false;
                    }
                } else {
                    for (0..pb.count) |bi| out_res.row_finite[bi] = false;
                }
            }
        }

        const vals_s = pb.out_val_gpu.?.hostSlice(f32) orelse return error.InvalidShape;
        const ids_s = pb.out_idx_gpu.?.hostSlice(i32) orelse return error.InvalidShape;
        const vocab_i32: i32 = @intCast(self.cfg.vocab_size);
        for (0..pb.count) |bi| {
            if (pb.gone[bi]) {
                out_res.row_finite[bi] = false;
                continue;
            }
            if (!out_res.row_finite[bi]) continue;
            const base = bi * k_us;
            var row_ok = true;
            for (ids_s[base .. base + k_us]) |tid| {
                if (tid < 0 or tid >= vocab_i32) {
                    row_ok = false;
                    break;
                }
            }
            if (!row_ok) {
                out_res.row_finite[bi] = false;
                continue;
            }
            @memcpy(out_vals[base .. base + k_us], vals_s[base .. base + k_us]);
            @memcpy(out_ids[base .. base + k_us], ids_s[base .. base + k_us]);
            if (self.slotStatePtr(pb.slots[bi])) |sl| {
                forward_dataflow.advanceBatchedSlotCursorOne(sl, &pb.meta, bi);
            }
        }

        self.last_receipt = out_res.receipt;
        self.last_qsa_commit_requests_launches = pb.meta.qsa_commit_requests_launches;
        self.last_qsa_score_select_requests_launches = pb.meta.qsa_score_select_requests_launches;
        self.last_qsa_attention_requests_launches = pb.meta.qsa_attention_requests_launches;
        self.last_qsa_prep_chunks_max = pb.meta.qsa_prep_chunks_max;
        self.last_gdn_decode_pool_launches = pb.meta.gdn_decode_pool_launches;
        self.last_regdirect_moe_launches = pb.meta.regdirect_moe_launches;
        const kv0 = if (self.slotStateConstPtr(pb.slots[0])) |s0| s0.kv_pos -| 1 else 0;
        self.logStepTiming("batch_topk", pb.count, kv0, true, out_res.receipt, pb.rt0);
        return out_res;
    }

    /// Executes a batched Metal GPU Top-K decode step synchronously (wraps
    /// `submitBatchedDecodeTopK` + `finishBatchedDecodeTopK`).
    pub fn runBatchedDecodeTopKStep(
        self: *MetalExecutor,
        slots: []const u32,
        tokens: []const u32,
        k_req: u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
        out_vals: []f32,
        out_ids: []i32,
    ) ExecutorError!gpu_step.StepReceipt {
        try self.submitBatchedDecodeTopK(slots, tokens, k_req, ple_ngram, telemetry);
        const res = try self.finishBatchedDecodeTopK(telemetry, out_vals, out_ids);
        for (0..res.count) |bi| {
            if (!res.row_finite[bi]) return error.NonFiniteLogits;
        }
        return res.receipt;
    }

    /// Executes a single-CommandBuffer (`cmd_bufs == 1`, `drains == 0`) real mathematical
    /// forward pass for `tokens` on `slot`, updating persistent GDN/conv/KV/QSA state,
    /// recording `telemetry`, verifying fail-closed hot-path call floors, and populating
    /// `slot_states[slot].logits_f32`.
    fn buildNextChunkPlePrefetch(
        self: *MetalExecutor,
        nh_opt: ?*const ple_hash.NgramHash,
        next_prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32,
        next_tokens: []const u32,
    ) ?forward_dataflow.PostCommitPlePrefetch {
        const pd = self.ple_disk orelse return null;
        const nh = nh_opt orelse return null;
        if (next_tokens.len == 0 or nh.n_heads == 0 or self.ple_emb_dim == 0) return null;
        const head_dim: usize = @max(self.ple_emb_dim / nh.n_heads, 1);
        const need_u16: usize = next_tokens.len * @as(usize, nh.n_heads) * head_dim;
        if (need_u16 > self.ple_prefetch_buf.len) return null;
        return .{
            .ple_disk = pd,
            .nh = nh,
            .prev_ctx = next_prev_ctx,
            .next_tokens = next_tokens,
            .head_dim = head_dim,
            .out_bf16 = self.ple_prefetch_buf[0..need_u16],
        };
    }

    /// Drains and discards any in-flight `.cached` PLE lookahead gather started by a prior
    /// `runForwardStepWithLookahead` call so `ple_prefetch_buf` and caller prompt slices are
    /// always quiescent before returning, cancelling, resetting, or destroying `MetalExecutor`.
    pub fn discardPendingChunkPlePrefetch(self: *MetalExecutor) void {
        if (self.ple_disk) |pd| pd.waitGatherAsync() catch {};
        self.pending_chunk_ple_prefetch = null;
    }

    fn takeMatchingChunkPlePrefetch(
        self: *MetalExecutor,
        slot: u32,
        kv_pos: u32,
        tokens: []const u32,
        cur_prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32,
        ple_ctx_len: usize,
    ) ExecutorError!?forward_dataflow.PreGatheredPle {
        const pf = self.pending_chunk_ple_prefetch orelse return null;
        self.pending_chunk_ple_prefetch = null;
        const pd = self.ple_disk orelse return null;
        try pd.waitGatherAsync();
        if (pf.slot != slot or pf.expected_kv_pos != kv_pos) return null;
        if (pf.pregathered.tokens.len != tokens.len or !std.mem.eql(u32, pf.pregathered.tokens, tokens)) return null;
        if (ple_ctx_len > 0 and !std.mem.eql(u32, pf.pregathered.prev_ctx[0..ple_ctx_len], cur_prev_ctx[0..ple_ctx_len])) return null;
        return pf.pregathered;
    }

    fn deferredChunkDFlash2Policy(
        self: *const MetalExecutor,
        slot: u32,
        chunk_len: usize,
        rem_after_chunk: usize,
    ) DFlash2TapPolicy {
        const df2_win = self.dflash2KeepRows(slot);
        if (df2_win == 0) return .{};
        if (rem_after_chunk >= df2_win) return .{ .allow_tap = false };
        const ds = self.dflash2SlotConst(slot) orelse return .{};
        const sl_c = self.slotStateConstPtr(slot) orelse return .{};
        const kv0 = sl_c.kv_pos;
        const win_u: u32 = df2_win;
        const rem_u: u32 = @intCast(rem_after_chunk);
        const keep_budget: u32 = win_u -| rem_u;
        if (keep_budget == 0) return .{ .allow_tap = false };
        const contiguous_pending = ds.pending_append_rows > 0 and
            ds.pending_append_first_pos + ds.pending_append_rows == kv0 and
            ds.pending_append_rows < keep_budget and
            @as(usize, ds.pending_append_rows) + chunk_len <= @as(usize, keep_budget);
        if (contiguous_pending) {
            return .{
                .allow_tap = true,
                .defer_append = true,
                .max_rows_override = keep_budget - ds.pending_append_rows,
                .tap_row_offset = ds.pending_append_rows,
            };
        }
        // When prior deferred rows exist and the new chunk alone does not cover `keep_budget`,
        // overwriting `prefill_taps[0..]` with `defer_append = true` would drop live rows still
        // inside the sliding window. Flush pending rows into the KV ring first (`defer_append = false`).
        if (ds.pending_append_rows > 0 and chunk_len < keep_budget) {
            return .{
                .allow_tap = true,
                .defer_append = false,
                .max_rows_override = keep_budget,
                .tap_row_offset = 0,
            };
        }
        return .{
            .allow_tap = true,
            .defer_append = true,
            .max_rows_override = keep_budget,
            .tap_row_offset = 0,
        };
    }

    pub fn runForwardStep(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        regime: forward_plan.ExecRegime,
        emit_logits: bool,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        return self.runForwardStepWithLookahead(slot, tokens, regime, emit_logits, null, ple_ngram, telemetry);
    }

    /// Single-owner forward-step executor for `.prefill`, `.decode_batch`, and `.tree_verify`.
    /// For `.prefill`, optional `lookahead` carries the caller's plain (unsplit) next chunk plus
    /// `rem_after_chunk` so `.cached` PLE async disk prefetch overlaps chunk `i + 1` with chunk `i`
    /// and DFlash2 context taps defer across chunks within `sliding_window` (zero sync drains).
    ///
    /// When `lookahead != null`, caller MUST call `discardPendingChunkPlePrefetch()` before freeing
    /// the backing prompt buffer (e.g. via `defer` around the prefill loop).
    pub fn runForwardStepWithLookahead(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        regime: forward_plan.ExecRegime,
        emit_logits: bool,
        lookahead: ?ChunkPleLookahead,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        try self.refuseInGroupStep();
        if (regime != .prefill or lookahead == null) {
            self.discardPendingChunkPlePrefetch();
        }
        const sl_ptr = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        self.discardPendingMtpLazyForSlot(slot);
        if (self.pending_plain_len > 0) return error.PlainPipeInFlight;
        if (sl_ptr.plain_pipe_discarded) return error.SlotDiscardedPlainPipe;
        if (tokens.len == 0) return error.InvalidTokenSpan;
        if (regime != .prefill and tokens.len > MAX_STEP_TOKENS) return error.BatchTooLarge;
        if (emit_logits and regime != .prefill and tokens.len > @as(usize, @intCast(sl_ptr.logits_f32.shape[0]))) {
            return error.BatchTooLarge;
        }
        if (@as(u64, sl_ptr.kv_pos) + @as(u64, tokens.len) > @as(u64, self.context_window)) {
            return error.ContextOverflow;
        }
        if (regime == .tree_verify) try self.checkVerifyAt(sl_ptr.kv_pos, @intCast(tokens.len));
        sl_ptr.dirty = true;
        errdefer self.discardPendingChunkPlePrefetch();

        if (regime != .prefill) {
            const kv0 = sl_ptr.kv_pos;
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

        const exec_chunk: usize = @max(@as(usize, self.prefill_chunk), 1);
        const split = planPrefillSplit(.prefill, emit_logits, tokens.len);
        const rem_after_call: usize = if (lookahead) |la| la.rem_after_chunk else 0;
        const next_chunk_prefetch: []const u32 = if (!emit_logits)
            planLookaheadPrefetchSlice(lookahead, exec_chunk)
        else
            &.{};

        var cur_prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32 = @splat(if (ple_ngram) |nh| nh.eos else 0);
        const ple_ctx_len: usize = if (ple_ngram) |nh| @intCast(nh.ngram_size -| 1) else 0;
        if (ple_ngram != null and sl_ptr.ple_prev_valid) {
            for (0..ple_ctx_len) |k| cur_prev_ctx[k] = sl_ptr.ple_prev_toks[k];
        }

        const prefix = tokens[0..split.prefix_len];
        const phase_label: []const u8 = if (split.tail_decode_one) "prefill_1a" else "prefill";
        var pending_pf: ?forward_dataflow.PreGatheredPle = null;
        var last_rcpt: gpu_step.StepReceipt = undefined;
        var pos: usize = 0;
        while (pos < prefix.len) {
            const end = @min(pos + route.rowsInChunk(sl_ptr.kv_pos, @intCast(exec_chunk)), prefix.len);
            const cur_chunk = prefix[pos..end];
            const is_last_sub = (end == prefix.len);
            const chunk_emit = emit_logits and !split.tail_decode_one and is_last_sub;
            const tail_extra: usize = if (split.tail_decode_one) 1 else 0;
            const rem_sub: usize = (prefix.len - end) + tail_extra + rem_after_call;
            const tap_policy = self.deferredChunkDFlash2Policy(slot, cur_chunk.len, rem_sub);

            var pregathered: ?forward_dataflow.PreGatheredPle = null;
            if (pos == 0 and self.pending_chunk_ple_prefetch != null) {
                pregathered = try self.takeMatchingChunkPlePrefetch(slot, sl_ptr.kv_pos, cur_chunk, cur_prev_ctx, ple_ctx_len);
            } else if (pending_pf) |pf| {
                try self.ple_disk.?.waitGatherAsync();
                pregathered = pf;
                pending_pf = null;
            }

            var next_prev_ctx = cur_prev_ctx;
            if (ple_ctx_len > 0) ple_hash.advancePrevCtx(cur_prev_ctx[0..ple_ctx_len], cur_chunk, next_prev_ctx[0..ple_ctx_len]);
            const next_slice: []const u32 = if (!is_last_sub)
                prefix[end..@min(end + exec_chunk, prefix.len)]
            else if (split.tail_decode_one)
                tokens[tokens.len - 1 .. tokens.len]
            else
                next_chunk_prefetch;
            const next_pf = if (next_slice.len > 0)
                self.buildNextChunkPlePrefetch(ple_ngram, next_prev_ctx, next_slice)
            else
                null;
            const kv0 = sl_ptr.kv_pos;
            const kv_after: u32 = kv0 + @as(u32, @intCast(cur_chunk.len));
            if (next_pf) |np| {
                const pre: forward_dataflow.PreGatheredPle = .{
                    .bf16 = np.out_bf16,
                    .prev_ctx = np.prev_ctx,
                    .tokens = np.next_tokens,
                };
                if (!is_last_sub or split.tail_decode_one) {
                    pending_pf = pre;
                } else {
                    self.pending_chunk_ple_prefetch = .{
                        .slot = slot,
                        .expected_kv_pos = kv_after,
                        .pregathered = pre,
                    };
                }
            }

            const rt0 = self.last_runtime_compile_count;
            const tap_row = self.openTurnTap(slot, cur_chunk.len);
            defer sl_ptr.state_tap = null;
            last_rcpt = try self.executeForwardAndUpdateDFlash2WithPrefetch(
                slot,
                cur_chunk,
                .prefill,
                chunk_emit,
                pregathered,
                next_pf,
                ple_ngram,
                telemetry,
                tap_policy,
            );
            if (tap_row) |row| {
                const plan = self.turn_plan.?;
                const turn = &self.turn.?.state;
                if (row > 0) {
                    var prev_toks: [8]u32 = @splat(0);
                    if (ple_ctx_len > 0) ple_hash.advancePrevCtx(cur_prev_ctx[0..ple_ctx_len], cur_chunk[0..row], prev_toks[0..ple_ctx_len]);
                    turn.setLengthsInside(sl_ptr, plan.at, @max(self.cfg.qsa.compress_ratio, 1), prev_toks, sl_ptr.state_tap.?.mtp_cursor);
                }
                turn.handle = plan.handle;
            }
            if (pregathered != null) self.ple_prefetch_hits += 1;
            self.logStepTiming(phase_label, cur_chunk.len, kv0, chunk_emit, last_rcpt, rt0);
            cur_prev_ctx = next_prev_ctx;
            pos = end;
        }

        if (split.tail_decode_one) {
            // Phase 1B: forward final prompt token alone (`m = 1`, `.decode_batch`, `emit_logits = true`).
            // If `prefix.len == 0` (1-token final chunk), drain any stale cross-chunk prefetch.
            if (prefix.len == 0) {
                self.discardPendingChunkPlePrefetch();
            }
            var tail_pregathered: ?forward_dataflow.PreGatheredPle = null;
            if (pending_pf) |pf| {
                try self.ple_disk.?.waitGatherAsync();
                tail_pregathered = pf;
                pending_pf = null;
            }
            const tail_policy = self.deferredChunkDFlash2Policy(slot, 1, rem_after_call);
            const kv1 = sl_ptr.kv_pos;
            const rt1 = self.last_runtime_compile_count;
            const rcpt = try self.executeForwardAndUpdateDFlash2WithPrefetch(
                slot,
                tokens[tokens.len - 1 .. tokens.len],
                .decode_batch,
                true,
                tail_pregathered,
                null,
                ple_ngram,
                telemetry,
                tail_policy,
            );
            if (tail_pregathered != null) self.ple_prefetch_hits += 1;
            self.last_receipt = rcpt;
            self.logStepTiming("prefill_1b", 1, kv1, true, rcpt, rt1);
            return rcpt;
        }

        self.last_receipt = last_rcpt;
        return last_rcpt;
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
        if (self.prompt_logits_group > 0) return self.runGroupAllLogits(slot, tokens, ple_ngram, telemetry, row_sink);
        return self.runPromptAllLogits(slot, tokens, ple_ngram, telemetry, row_sink);
    }

    /// From now on `runPrefillAllLogits` takes its rows from steps for `requests` requests.
    pub fn setPromptLogitsGroup(self: *MetalExecutor, requests: u32) error{VerifyUnsupported}!void {
        const registry = &(self.pool_registry orelse return error.VerifyUnsupported);
        if (self.active_route != .hint8) return error.VerifyUnsupported;
        if (requests < 2 or requests > self.groupRequests() or requests > registry.contract.num_pages) return error.VerifyUnsupported;
        self.prompt_logits_group = requests;
    }

    /// The rows of `runPrefillAllLogits`, for a test of the group step. The prompt is cut into `prompt_logits_group`
    /// equal pieces. Each piece has its own place, which first reads all text before the piece as any prompt. Then all
    /// places go forward together, each with the true next token. The rows that remain at the start come from the prompt
    /// step. `slot` has the last piece, so it ends as after the whole prompt. No other request may run.
    fn runGroupAllLogits(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
        row_sink: forward_dataflow.PromptLogitsSink,
    ) ExecutorError!gpu_step.StepReceipt {
        try self.refuseInGroupStep();
        const own = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        const pieces: usize = self.prompt_logits_group;
        // The whole prompt must come in one call, and each piece needs a token.
        if (own.kv_pos != 0 or tokens.len <= pieces) return error.InvalidTokenSpan;
        const piece_len = (tokens.len - 1) / pieces;
        const head_len = tokens.len - pieces * piece_len;
        const vocab: usize = @intCast(self.cfg.vocab_size);

        const registry = &(self.pool_registry orelse return error.InvalidSlot);
        if (registry.ready_places < pieces) {
            // No block may be in the making while this function makes them all.
            _ = self.trimEmptyExtraBlocks();
            try self.materializeExtraBlocksSync();
        }
        const places = try self.allocator.alloc(u32, pieces);
        defer self.allocator.free(places);
        places[pieces - 1] = slot;
        var taken: usize = 0;
        defer for (places[0..taken]) |place| {
            self.resetSlotStateForce(place);
            self.releaseReadyPlace(place);
        };
        for (places[0 .. pieces - 1]) |*place| {
            place.* = self.acquireReadyPlace(slot) orelse return error.InvalidSlot;
            if (place.* == slot) {
                self.releaseReadyPlace(slot);
                return error.InvalidSlot;
            }
            taken += 1;
            self.resetSlotStateForce(place.*);
        }

        // The steps give the rows out of order, and the sink wants them in order.
        const rows = try std.heap.page_allocator.alloc(f32, tokens.len * vocab);
        defer std.heap.page_allocator.free(rows);
        const Keep = struct {
            rows: []f32,
            vocab: usize,
            fn onRows(raw: *anyopaque, first: usize, n: usize, logits: []const f32) anyerror!void {
                const keep: *@This() = @ptrCast(@alignCast(raw));
                @memcpy(keep.rows[first * keep.vocab ..][0 .. n * keep.vocab], logits);
            }
        };
        var keep: Keep = .{ .rows = rows, .vocab = vocab };
        _ = try self.runPromptAllLogits(places[0], tokens[0..head_len], ple_ngram, telemetry, .{ .ctx = &keep, .on_rows = Keep.onRows });
        for (places[1..], 1..) |place, i| {
            _ = try self.runForwardStep(place, tokens[0 .. head_len + i * piece_len], .prefill, false, ple_ngram, telemetry);
        }

        const next = try self.allocator.alloc(u32, pieces);
        defer self.allocator.free(next);
        const step_rows = try self.allocator.alloc(f32, pieces * vocab);
        defer self.allocator.free(step_rows);
        var receipt: gpu_step.StepReceipt = undefined;
        for (0..piece_len) |at| {
            for (next, 0..) |*token, i| token.* = tokens[head_len + i * piece_len + at];
            receipt = try self.runBatchedDecodeStep(places, next, ple_ngram, telemetry, step_rows);
            for (0..pieces) |i| {
                @memcpy(rows[(head_len + i * piece_len + at) * vocab ..][0..vocab], step_rows[i * vocab ..][0..vocab]);
            }
        }
        for (0..tokens.len) |row| {
            row_sink.on_rows(row_sink.ctx, row, 1, rows[row * vocab ..][0..vocab]) catch return error.PromptLogitsSinkFailed;
        }
        std.debug.print("qwen4[prompt_logits_group]: {d} rows, {d} of them from {d} steps of {d} requests\n", .{ tokens.len, pieces * piece_len, piece_len, pieces });
        return receipt;
    }

    fn runPromptAllLogits(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
        row_sink: forward_dataflow.PromptLogitsSink,
    ) ExecutorError!gpu_step.StepReceipt {
        try self.refuseInGroupStep();
        self.discardPendingChunkPlePrefetch();
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        self.discardPendingMtpLazyForSlot(slot);
        if (self.pending_plain_len > 0) return error.PlainPipeInFlight;
        if (sl.plain_pipe_discarded) return error.SlotDiscardedPlainPipe;
        if (tokens.len == 0) return error.InvalidTokenSpan;
        if (tokens.len > self.prefill_chunk) return error.BatchTooLarge;
        if (@as(u64, sl.kv_pos) + @as(u64, tokens.len) > @as(u64, self.context_window)) {
            return error.ContextOverflow;
        }
        sl.dirty = true;
        const kv0 = sl.kv_pos;
        const rt0 = self.last_runtime_compile_count;
        const rcpt = try forward_dataflow.executePrefillAllLogits(
            self.fcCtx(),
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            tokens,
            sl,
            null,
            if (self.ple_disk) |pd| .{ .ple_disk = pd } else null,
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
        try self.refuseInGroupStep();
        self.discardPendingChunkPlePrefetch();
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        self.discardPendingMtpLazyForSlot(slot);
        if (self.pending_plain_len > 0) return error.PlainPipeInFlight;
        if (sl.plain_pipe_discarded) return error.SlotDiscardedPlainPipe;
        if (k_req == 0 or k_req > qwen4_model.dispatch.MAX_GPU_TOPK) return error.InvalidShape;
        if (out_vals.len < k_req or out_ids.len < k_req) return error.InvalidShape;
        if (@as(u64, sl.kv_pos) + 1 > @as(u64, self.context_window)) {
            return error.ContextOverflow;
        }
        sl.dirty = true;
        const one = [_]u32{token};
        const kv0 = sl.kv_pos;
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

    /// Single-owner eligibility predicate for 1-token-ahead plain greedy decode (`qwen4#3`, R1/R3/R4/R6/R7).
    pub fn canPipelinePlainGreedy(self: *const MetalExecutor, slot: u32, host_has_model_mask: bool) bool {
        const sl = self.slotStateConstPtr(slot) orelse return false;
        if (self.plain_scratch_arenas[0] == null or self.plain_scratch_arenas[1] == null) return false;
        if (sl.plain_pipe == null or sl.plain_pipe_discarded) return false;
        if (sl.dflash2_tap_enabled or sl.dflash2_tap != null) return false;
        if (self.dflash2SlotConst(slot)) |ds| {
            if (ds.pending_append_rows > 0) return false;
        }
        if (sl.mtp_observe_enabled) return false;
        if (sl.verify_capture) |vc| {
            if (vc.active_len > 0) return false;
        }
        if (self.cfg.has_ple and self.weights.ple_table == null) return false;
        if (self.cfg.has_ple and !sl.ple_conv_valid) return false;
        if (host_has_model_mask and !(self.weights.has_suppress_mask and self.weights.suppress_mask_gpu != null)) return false;
        if (sl.kv_pos >= self.context_window) return false;
        return true;
    }

    fn stagePlainPlePrevHist(
        pp: *forward_dataflow.PlainPipeBuffers,
        buf_idx: u1,
        prev_toks: [8]u32,
        prev_valid: bool,
        ple_ngram: ?*const ple_hash.NgramHash,
    ) qs.Error!?qs.Tensor {
        const nh = ple_ngram orelse return null;
        if (nh.n_heads == 0 or nh.ngram_size < 2 or nh.ngram_size > ple_hash.MAX_NGRAM_SIZE) return null;
        const ctx_len: usize = @intCast(nh.ngram_size - 1);
        const dst = pp.ple_prev_hist[buf_idx].hostSlice(u32).?;
        for (0..ctx_len) |k| dst[k] = if (prev_valid) prev_toks[k] else nh.eos;
        return try forward_dataflow.viewAs(pp.ple_prev_hist[buf_idx], &.{ 1, @intCast(ctx_len) }, .uint32);
    }

    fn encodeAndCommitPlainGreedy(
        self: *MetalExecutor,
        slot: u32,
        sl_view: *SlotGpuState,
        buf_idx: u1,
        in_tok_id: qs.Tensor,
        ple_prev_hist_opt: ?qs.Tensor,
        fed_token: ?u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!PendingPlainStep {
        const sl_pp = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        const pp = &sl_pp.plain_pipe.?;
        const plain_scratch = &(self.plain_scratch_arenas[buf_idx] orelse return error.InvalidSlot);
        const t_start_ns = gpu_step.monotonicNowNs();
        const rt0 = self.last_runtime_compile_count;

        try plain_scratch.reset();
        const tk_part_val = try plain_scratch.allocTensor(&.{ 1, 64 }, .float32);
        const tk_part_idx = try plain_scratch.allocTensor(&.{ 1, 64 }, .int32);
        pp.nonfinite[buf_idx].hostSlice(u32).?[0] = 0;

        const dev_in: forward_dataflow.DeviceVerifyInput = .{
            .ids_i32 = in_tok_id,
            .ple_prev_hist = ple_prev_hist_opt,
        };
        var prep = try forward_dataflow.preparePlainPipelinedStep(
            self.ctx.dev,
            plain_scratch,
            &self.weights,
            self.cfg,
            self.active_route,
            dev_in,
            sl_view,
            pp,
            ple_ngram,
            self.hint4l_thresholds,
        );
        prep.form_table = if (self.form_table) |*ft| ft else null;

        var step = try gpu_step.StepScope.begin(&self.ctx, plain_scratch);
        step.track_inflight = self.willLogStepTiming(1);
        step.disable_async_flush = true;
        errdefer step.abort();
        const plain_lm_mode = try forward_dataflow.requireBf16LmHeadOutputMode(self.weights.lm_head, 1, 1);
        const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
            self.ctx.dev,
            self.fcCache(),
            &step.enc,
            &self.ctx,
            &step,
            false,
            plain_scratch,
            &prep,
            &self.weights,
            self.cfg,
            self.active_route,
            .decode_batch,
            null,
            sl_view,
            plain_lm_mode,
            telemetry,
        );

        step.enc.memoryBarrierBuffers();
        const logits_bf16 = meta.logits_bf16 orelse return error.InvalidShape;
        const out_idx_2d = try forward_dataflow.viewAs(pp.tok_id[buf_idx], &.{ 1, 1 }, .int32);
        _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(self.ctx.dev, &self.ctx.pipelines, &step.enc, .{
            .logits = logits_bf16,
            .part_val = tk_part_val,
            .part_idx = tk_part_idx,
            .out_val = pp.tok_val[buf_idx],
            .out_idx = out_idx_2d,
            .nonfinite_flag = pp.nonfinite[buf_idx],
            .k_req = 1,
            .suppress_mask = self.weights.suppressMaskGpuOpt(),
        });

        try prep.plan.expected_calls.verify(telemetry);
        const encode_ms = gpu_step.elapsedMs(t_start_ns, gpu_step.monotonicNowNs());
        try step.commitAsyncFinal();
        return .{
            .slot = slot,
            .buf_idx = buf_idx,
            .step = step,
            .meta = meta,
            .fed_token = fed_token,
            .kv_pos_at_submit = sl_view.kv_pos,
            .t_submit_ns = t_start_ns,
            .encode_ms = encode_ms,
            .rt_compiles_at_submit = rt0,
            .logits_bf16 = logits_bf16.hostSlice(u16),
        };
    }

    /// Submits the first plain-greedy step asynchronously when no plain step is in flight.
    /// Does NOT advance `slot_states[slot]` cursors (cursors advance only in `finishPlainGreedyStep`).
    pub fn submitPlainGreedyFirst(
        self: *MetalExecutor,
        slot: u32,
        host_token: u32,
        host_has_model_mask: bool,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        try self.refuseInGroupStep();
        self.discardPendingChunkPlePrefetch();
        self.discardPendingMtpLazyAll();
        if (self.pending_plain_len != 0) return error.PlainPipeInFlight;
        if (!self.canPipelinePlainGreedy(slot, host_has_model_mask)) return error.InvalidSlot;
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        const pp = &sl.plain_pipe.?;
        forward_dataflow.populatePlainPipePleParams(pp, &self.weights, self.cfg, ple_ngram);
        sl.dirty = true;

        const buf_idx: u1 = 0;
        const in_idx: u1 = buf_idx ^ 1;
        pp.tok_id[in_idx].hostSlice(i32).?[0] = @intCast(host_token % self.cfg.vocab_size);
        const hist_opt = try stagePlainPlePrevHist(pp, buf_idx, sl.ple_prev_toks, sl.ple_prev_valid, ple_ngram);
        const pending = try self.encodeAndCommitPlainGreedy(
            slot,
            sl,
            buf_idx,
            pp.tok_id[in_idx],
            hist_opt,
            host_token,
            ple_ngram,
            telemetry,
        );
        self.pending_plain[0] = pending;
        self.pending_plain_len = 1;
    }

    /// Submits token `t + 1` asynchronously into the same Metal FIFO queue while step `t` is in flight,
    /// reading token `t`'s GPU-resident argmax ID and predicting post-step-`t` cursors through the
    /// single-owner `SlotDataflowState.applyForwardStepMeta` (R1). Zero CPU writes to `scratch_arena`.
    pub fn submitPlainGreedyNext(
        self: *MetalExecutor,
        slot: u32,
        host_has_model_mask: bool,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        if (self.pending_plain_len != 1) return error.PlainPipeInFlight;
        if (!self.canPipelinePlainGreedy(slot, host_has_model_mask)) return error.InvalidSlot;
        const prev = &self.pending_plain[0].?;
        if (prev.slot != slot) return error.InvalidSlot;
        const prev_fed = prev.fed_token orelse return error.InvalidShape;
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        if (@as(u64, sl.kv_pos) + 2 > @as(u64, self.context_window)) return error.ContextOverflow;

        // Predict post-step-`t` cursors on a stack-local copy via the single-owner `applyForwardStepMeta`
        // without mutating `sl.*` (live cursors advance only in `finishPlainGreedyStep`).
        var preview_nb: [128]u32 = @splat(0);
        var preview_rem: [128]u32 = @splat(0);
        var preview_q_len: [128]u32 = @splat(0);
        const n_full = @min(sl.qsa_nb_cached.len, preview_nb.len);
        @memcpy(preview_nb[0..n_full], sl.qsa_nb_cached[0..n_full]);
        @memcpy(preview_rem[0..n_full], sl.qsa_k_tail_lens[0..n_full]);
        @memcpy(preview_q_len[0..n_full], sl.qsa_k_pool_q_len[0..n_full]);
        var preview_sl = sl.*;
        preview_sl.qsa_nb_cached = preview_nb[0..n_full];
        preview_sl.qsa_k_tail_lens = preview_rem[0..n_full];
        preview_sl.qsa_k_pool_q_len = preview_q_len[0..n_full];
        preview_sl.mtp = null;
        preview_sl.applyForwardStepMeta(&prev.meta, 1);
        if (ple_ngram) |nh| {
            const one_tok = [_]u32{prev_fed};
            preview_sl.ple_prev_toks = advancePlePrevToks(preview_sl.ple_prev_toks, preview_sl.ple_prev_valid, nh, &one_tok);
            preview_sl.ple_prev_valid = true;
        }

        const pp = &sl.plain_pipe.?;
        const next_buf: u1 = prev.buf_idx ^ 1;
        const hist_opt = try stagePlainPlePrevHist(pp, next_buf, preview_sl.ple_prev_toks, preview_sl.ple_prev_valid, ple_ngram);
        const pending = try self.encodeAndCommitPlainGreedy(
            slot,
            &preview_sl,
            next_buf,
            pp.tok_id[prev.buf_idx],
            hist_opt,
            null,
            ple_ngram,
            telemetry,
        );
        self.pending_plain[1] = pending;
        self.pending_plain_len = 2;
    }

    /// Awaits the oldest in-flight plain-greedy step, checks GPU finiteness across the full vocab
    /// (including suppressed tokens, R7), advances live slot cursors ONLY on success (R1), and
    /// returns the greedy token ID. On error or non-finite logits, drains and discards any queued
    /// `t + 1` step before returning without advancing slot cursors.
    pub fn finishPlainGreedyStep(
        self: *MetalExecutor,
        slot: u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *const telemetry_mod.CallTelemetry,
    ) ExecutorError!u32 {
        if (self.pending_plain_len == 0) return error.InvalidShape;
        var cur = self.pending_plain[0].?;
        if (cur.slot != slot) return error.InvalidSlot;
        self.pending_plain[0] = self.pending_plain[1];
        self.pending_plain[1] = null;
        self.pending_plain_len -= 1;

        const tm = cur.step.waitSubmitted() catch |err| {
            self.discardPendingPlainGreedyForSlot(slot);
            return err;
        };
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        const pp = &sl.plain_pipe.?;
        if (pp.nonfinite[cur.buf_idx].hostSlice(u32).?[0] != 0) {
            self.discardPendingPlainGreedyForSlot(slot);
            return error.NonFiniteLogits;
        }
        var id_out: [1]i32 = undefined;
        gpu_token_ids.readTopK(pp.tok_id[cur.buf_idx].hostSlice(i32).?[0..1], self.cfg.vocab_size, &id_out) catch |err| {
            self.discardPendingPlainGreedyForSlot(slot);
            return err;
        };
        const tok_u32: u32 = @intCast(id_out[0]);
        self.last_bf16_logits_for_test = cur.logits_bf16;
        const fed = cur.fed_token orelse {
            self.discardPendingPlainGreedyForSlot(slot);
            return error.InvalidShape;
        };

        sl.applyForwardStepMeta(&cur.meta, 1);
        if (ple_ngram) |nh| {
            const one_tok = [_]u32{fed};
            sl.ple_prev_toks = advancePlePrevToks(sl.ple_prev_toks, sl.ple_prev_valid, nh, &one_tok);
            sl.ple_prev_valid = true;
        }
        if (self.pending_plain_len == 1) {
            self.pending_plain[0].?.fed_token = tok_u32;
        }

        const rcpt: gpu_step.StepReceipt = .{
            .active_route = self.active_route,
            .command_buffers = cur.step.total_cbs,
            .host_sync_drains = 0,
            .gpu_elapsed_ms = tm.elapsedMs(),
            .encode_elapsed_ms = cur.encode_ms,
            .wall_elapsed_ms = gpu_step.elapsedMs(cur.t_submit_ns, gpu_step.monotonicNowNs()),
            .total_kernel_calls = telemetry.total(),
            .max_inflight = cur.step.max_inflight,
            .cap_waits = cur.step.cap_waits,
        };
        self.last_receipt = rcpt;
        self.logStepTiming("decode_pipe", 1, cur.kv_pos_at_submit, true, rcpt, cur.rt_compiles_at_submit);
        return tok_u32;
    }

    /// Drains and discards any in-flight plain-greedy step(s) on `slot` (mandatory before every exit
    /// so no GPU work outlives the request). Marks `slot` discarded so no further decode/verify/noop
    /// rewind can observe in-place mutations until `resetSlotState` resets the slot.
    pub fn discardPendingPlainGreedyForSlot(self: *MetalExecutor, slot: u32) void {
        if (self.pending_plain_len == 0) return;
        var discarded = false;
        for (0..self.pending_plain_len) |i| {
            if (self.pending_plain[i]) |*p| {
                if (p.slot == slot) {
                    _ = p.step.waitSubmitted() catch {};
                    discarded = true;
                }
            }
        }
        if (discarded) {
            // Drain all entries (single active slot) and mark slot discarded.
            for (0..self.pending_plain_len) |i| {
                if (self.pending_plain[i]) |*p| {
                    if (p.slot != slot) _ = p.step.waitSubmitted() catch {};
                }
                self.pending_plain[i] = null;
            }
            self.pending_plain_len = 0;
            if (self.slotStatePtr(slot)) |sl| {
                sl.plain_pipe_discarded = true;
                sl.dirty = true;
            }
        }
    }

    pub fn discardPendingPlainGreedyAll(self: *MetalExecutor) void {
        if (self.pending_plain_len == 0) return;
        for (0..self.pending_plain_len) |i| {
            if (self.pending_plain[i]) |*p| {
                _ = p.step.waitSubmitted() catch {};
                if (self.slotStatePtr(p.slot)) |sl| {
                    sl.plain_pipe_discarded = true;
                    sl.dirty = true;
                }
            }
            self.pending_plain[i] = null;
        }
        self.pending_plain_len = 0;
    }

    /// Drains and discards any in-flight lazy MTP pre-draft (`D_N`) on `slot`.
    /// Because `D_N` is strictly read-only on live slot state, draining its command buffer leaves
    /// live KV/QSA/GDN/PLE/MTP state 100% untouched (zero rollback required).
    pub fn discardPendingMtpLazyForSlot(self: *MetalExecutor, slot: u32) void {
        if (self.pending_mtp_lazy) |*p| {
            if (p.slot == slot) {
                _ = p.draft_step.waitSubmitted() catch {};
                self.pending_mtp_lazy = null;
            }
        }
    }

    pub fn discardPendingMtpLazyAll(self: *MetalExecutor) void {
        if (self.pending_mtp_lazy) |*p| {
            _ = p.draft_step.waitSubmitted() catch {};
            self.pending_mtp_lazy = null;
        }
    }

    pub const MtpLazyStats = struct {
        built: u64 = 0,
        kept: u64 = 0,
        boundary_refused: u64 = 0,
    };

    pub fn mtpLazyStats(self: *const MetalExecutor) MtpLazyStats {
        return .{
            .built = self.mtp_lazy_built,
            .kept = self.mtp_lazy_kept,
            .boundary_refused = self.mtp_lazy_boundary_refused,
        };
    }

    pub fn logitsRowPtr(self: *const MetalExecutor, slot: u32, row: usize) ?*const anyopaque {
        const st = self.slotStateConstPtr(slot) orelse return null;
        const sl = sliceRowF32(st.logits_f32, row, self.cfg.vocab_size) orelse return null;
        return @ptrCast(sl.ptr);
    }

    /// Runs a single-CB READ-ONLY speculative verification pass over `SpecTree.fromLinearChain(root_token, draft_tokens)`
    /// (`2..MAX_VERIFY_TOKENS` rows, drafter-agnostic). Live slot state is NOT mutated.
    /// Pre-GPU validation for `verifyLinearChain` (zero GPU or slot state mutation).
    /// Shared with `vtable.verifyLinearSlice` so clean `.unsupported` refusals happen BEFORE `beginStep`.
    pub fn validateVerifyLinear(self: *const MetalExecutor, slot: u32, draft_len: usize) ExecutorError!void {
        if (!self.verify_ready) return error.VerifyUnsupported;
        const sl = self.slotStateConstPtr(slot) orelse return error.InvalidSlot;
        if (draft_len == 0 or draft_len > spec_decode.MAX_DRAFT_TOKENS) return error.VerifyUnsupported;
        if (sl.verify_capture == null) return error.VerifyUnsupported;
        try self.checkVerifyAt(sl.kv_pos, @intCast(1 + draft_len));
    }

    /// Captures no DFlash2 taps: DFlash2 drafts are checked by `verifySpeculativeTree` or inside `runGreedySpeculativeRound`.
    pub fn verifyLinearChain(
        self: *MetalExecutor,
        slot: u32,
        root_token: u32,
        draft_tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        try self.validateVerifyLinear(slot, draft_tokens.len);
        const tree = spec_tree.SpecTree.fromLinearChain(root_token, draft_tokens) catch return error.BatchTooLarge;
        return self.runForwardStep(slot, tree.tokens[0..tree.len], .tree_verify, true, ple_ngram, telemetry);
    }

    /// Reads `MLX_SERVE_QWEN4_MTP_DEPTH` (`0` = OFF; `1..7` = max MTP draft depth) via single-owner
    /// `draft_options.resolveDraftLoadOptions`.
    pub fn configuredMtpDepth() u32 {
        return (draft_options.resolveDraftLoadOptions(.hint8, .{}, null) catch return 0).mtp_depth;
    }

    pub const OQ4E_MAX_DRAFTS: u32 = draft_options.OQ4E_MAX_DRAFTS;

    /// Configured speculative draft depth (`0` = OFF by default on non-oQ4e routes; opt-in via
    /// `serve.engine_options.draft_model` or `MLX_SERVE_QWEN4_MTP_DEPTH`; on `routes/oq4e` with
    /// MTP weights loaded, defaults to `OQ4E_MAX_DRAFTS` unless overridden by `MLX_SERVE_QWEN4_MTP_DEPTH`).
    fn dflash2SelectorConfig(self: *const MetalExecutor) drafter_dflash2.SelectorConfig {
        return self.dflash2_selector_cfg orelse drafter_dflash2.configuredSelector();
    }

    pub fn maxDraftTokens(self: *const MetalExecutor) u32 {
        if (!self.verify_ready) return 0;
        if (self.dflash2) |dw| return self.dflash2_max_draft orelse drafter_dflash2.configuredMaxDraft(dw.config.draftCount());
        if (self.weights.mtp == null) return 0;
        return self.mtp_depth;
    }

    /// Maximum copied drafts supported by verify for `.copy` prompt-lookup rounds
    /// (decoupled from MTP's `OQ4E_MAX_DRAFTS = 4` so `k = 5..7` / `M = 6..8` rows are
    /// timed at startup and served via the row-exact 5..8 kernels).
    pub fn maxCopyDraftTokens(self: *const MetalExecutor) u32 {
        if (!self.verify_ready) return 0;
        if (self.activeDrafterKind() != .mtp) return 0;
        return @min(
            spec_decode.MAX_DRAFT_TOKENS,
            @min(spec_decode.quickdraft.rounds.MAX_DRAFTS, spec_decode.quickdraft.lookup.MAX_DRAFT_STRONG),
        );
    }

    /// The drafted tokens that a check step at `kv_pos` may hold (`step_kernels.maxDraft`).
    pub fn maxDraftAt(self: *const MetalExecutor, kv_pos: u32) u32 {
        return step_kernels.maxDraft(forward_dataflow.denseTokens(self.cfg.qsa.budget, self.cfg.qsa.compress_ratio), kv_pos);
    }

    /// Refuses a check step of `m_verify` rows before any GPU work.
    fn checkVerifyAt(self: *const MetalExecutor, kv_pos: u32, m_verify: u32) ExecutorError!void {
        if (m_verify -| 1 > self.maxDraftAt(kv_pos)) return error.VerifyUnsupported;
    }

    fn attentionAt(self: *const MetalExecutor, kv_pos: u32) round_costs.Attention {
        return if (kv_pos >= forward_dataflow.denseTokens(self.cfg.qsa.budget, self.cfg.qsa.compress_ratio)) .sparse else .dense;
    }

    /// The round times that hold for a round at `kv_pos`; null before `calibrateMtpRounds` (never times here).
    pub fn mtpRoundLadderAt(self: *const MetalExecutor, kv_pos: u32) ?spec_decode.quickdraft.RoundLadder {
        return if (self.mtp_round_costs) |*costs| costs.ladder(self.attentionAt(kv_pos)) else null;
    }

    /// Records the time of a served round at `kv_pos` with `drafts` drafts (0: a plain step).
    pub fn observeMtpRound(self: *MetalExecutor, kv_pos: u32, drafts: u32, ms: f32) void {
        if (self.mtp_round_costs) |*costs| costs.observe(self.attentionAt(kv_pos), drafts, ms);
    }

    /// Records the time of a served `.copy` round at `kv_pos` (`1..maxCopyDraftTokens()` copied drafts).
    pub fn observeMtpCopyRound(self: *MetalExecutor, kv_pos: u32, drafts: u32, ms: f32) void {
        if (self.mtp_round_costs) |*costs| costs.observeCopy(self.attentionAt(kv_pos), drafts, ms);
    }

    /// Times the MTP rounds once (or takes the ladder of the environment) on slot 0 before real traffic.
    /// Slot 0 is reset cleanly afterward.
    pub fn calibrateMtpRounds(self: *MetalExecutor, slot: u32, ple_ngram: ?*const ple_hash.NgramHash) void {
        if (self.mtp_round_costs != null) return;
        if (!self.verify_ready or self.activeDrafterKind() != .mtp) return;
        if (std.c.getenv("MLX_SERVE_QWEN4_ROUND_LADDER")) |raw| {
            const s = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
            if (s.len > 0) {
                if (spec_decode.quickdraft.RoundLadder.parseFixed(s)) |parsed| {
                    self.mtp_round_costs = .{ .startup = parsed, .pinned = true };
                    return;
                } else |_| {}
            }
        }
        // Only an idle slot: the timing runs before the first prefill, so no request state is touched.
        const sl0 = self.slotStateConstPtr(slot) orelse return;
        if (sl0.kv_pos != 0) return;
        const lad = self.timeMtpRounds(slot, ple_ngram) catch |err| {
            std.debug.print("qwen4[round_ladder]: timing failed ({s}), requests run without drafts\n", .{@errorName(err)});
            return;
        };
        const copy_block = @max(lad.block, self.maxCopyDraftTokens());
        self.mtp_round_costs = round_costs.RoundCosts.init(lad, copy_block);
        const c = &lad.copies;
        const d = &lad.drafts;
        std.debug.print(
            "qwen4[round_ladder]: route={s} plain_ms={d:.2} copy_ms=[{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2}] draft_ms=[{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2}] block={d} copy_block={d}\n",
            .{ @tagName(self.active_route), lad.plain, c[1], c[2], c[3], c[4], c[5], c[6], c[7], d[1], d[2], d[3], d[4], d[5], d[6], d[7], lad.block, copy_block },
        );
    }

    /// The fastest of `REPS` steady rounds for each number of drafts, after one that is not counted.
    fn timeMtpRounds(self: *MetalExecutor, slot: u32, ple_ngram: ?*const ple_hash.NgramHash) ExecutorError!spec_decode.quickdraft.RoundLadder {
        const REPS = spec_decode.quickdraft.rounds.Timing.REPS;
        const inf = std.math.inf(f32);
        const seed_toks = [_]u32{ 1, 2, 3, 4 };
        var tel: telemetry_mod.CallTelemetry = .{};
        const max_d: u32 = @min(self.maxDraftTokens(), spec_decode.MAX_DRAFT_TOKENS);
        if (max_d == 0) return error.VerifyUnsupported;
        const max_copy_d: u32 = @max(max_d, self.maxCopyDraftTokens());
        var plain: f32 = inf;
        var copies: [spec_decode.quickdraft.rounds.MAX_ROWS]f32 = @splat(inf);
        var drafts: [spec_decode.quickdraft.rounds.MAX_ROWS]f32 = @splat(inf);
        const vocab_mod: u32 = @max(self.cfg.vocab_size, 1);
        defer self.resetSlotState(slot);

        // 1) Plain M=1 decode latency: fastest of `REPS` steady steps after 1 warmup.
        self.resetSlotState(slot);
        _ = try self.runForwardStep(slot, &seed_toks, .prefill, true, ple_ngram, &tel);
        for (0..REPS + 1) |rep| {
            const one = [_]u32{@intCast((5 + rep) % vocab_mod)};
            const t0 = gpu_step.monotonicNowNs();
            _ = try self.runForwardStep(slot, &one, .decode_batch, true, ple_ngram, &tel);
            const ms: f32 = @floatCast(gpu_step.elapsedMs(t0, gpu_step.monotonicNowNs()));
            if (rep > 0 and std.math.isFinite(ms) and ms > 0) plain = @min(plain, ms);
        }
        copies[0] = plain;

        var d_buf: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0);
        var a_buf: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);

        // 2) Prompt-lookup `.copy` round latency (`verifySpeculativeTree` on `k+1` rows + atomic
        //    commit, zero MTP draft): fastest of `REPS` steady rounds after 1 warmup, `k = 1..max_copy_d`
        //    (covering `M = 2..8` verify rows decoupled from MTP's `OQ4E_MAX_DRAFTS = 4`).
        for (1..max_copy_d + 1) |k| {
            self.resetSlotState(slot);
            _ = try self.runForwardStep(slot, &seed_toks, .prefill, true, ple_ngram, &tel);
            var copy_drafts: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0);
            for (0..k) |di| copy_drafts[di] = (@as(u32, @intCast(11 + di))) % vocab_mod;
            var root: u32 = 10 % vocab_mod;
            for (0..REPS + 1) |rep| {
                const tree = spec_tree.SpecTree.fromLinearChain(root, copy_drafts[0..k]) catch return error.VerifyUnsupported;
                const t0 = gpu_step.monotonicNowNs();
                _ = try self.verifySpeculativeTree(slot, &tree, a_buf[0 .. k + 1], ple_ngram, &tel);
                const committed = [_]u32{root};
                try self.commitSpeculativeRound(slot, 0, &committed, ple_ngram, &tel);
                const ms: f32 = @floatCast(gpu_step.elapsedMs(t0, gpu_step.monotonicNowNs()));
                if (rep > 0 and std.math.isFinite(ms) and ms > 0) copies[k] = @min(copies[k], ms);
                root = a_buf[0] % vocab_mod;
            }
        }

        // 3) Full MTP round latency (chained commit + draft + verify): fastest of `REPS` steady
        //    rounds after 1 warmup, `k = 1..max_d`.
        for (1..max_d + 1) |k| {
            self.resetSlotState(slot);
            _ = try self.runForwardStep(slot, &seed_toks, .prefill, true, ple_ngram, &tel);
            var root: u32 = 10 % vocab_mod;
            if (self.usesCachedPle()) {
                // The host reads the PLE rows of the drafts, so the server checks them in a second command buffer.
                if (try self.draftStep(slot, root, @intCast(k), d_buf[0..k]) != k) return error.VerifyUnsupported;
                var tree = spec_tree.SpecTree.fromLinearChain(root, d_buf[0..k]) catch return error.VerifyUnsupported;
                _ = try self.verifySpeculativeTree(slot, &tree, a_buf[0 .. k + 1], ple_ngram, &tel);
                for (0..REPS + 1) |rep| {
                    const committed = [_]u32{root};
                    root = a_buf[0] % vocab_mod;
                    const t0 = gpu_step.monotonicNowNs();
                    const n = try self.commitAndDraftNextMtp(slot, 0, &committed, null, root, @intCast(k), d_buf[0..k], ple_ngram, &tel);
                    if (n != k) return error.VerifyUnsupported;
                    tree = spec_tree.SpecTree.fromLinearChain(root, d_buf[0..k]) catch return error.VerifyUnsupported;
                    _ = try self.verifySpeculativeTree(slot, &tree, a_buf[0 .. k + 1], ple_ngram, &tel);
                    const ms: f32 = @floatCast(gpu_step.elapsedMs(t0, gpu_step.monotonicNowNs()));
                    if (rep > 0 and std.math.isFinite(ms) and ms > 0) drafts[k] = @min(drafts[k], ms);
                }
                continue;
            }
            const first = try self.runGreedySpeculativeRound(slot, root, @intCast(k), d_buf[0..k], a_buf[0 .. k + 1], ple_ngram, &tel);
            if (first.n_draft != k) return error.VerifyUnsupported;
            for (0..REPS + 1) |rep| {
                const committed = [_]u32{root};
                root = a_buf[0] % vocab_mod;
                const t0 = gpu_step.monotonicNowNs();
                const next = try self.commitAndDraftVerifyNextMtp(slot, 0, &committed, null, root, @intCast(k), d_buf[0..k], a_buf[0 .. k + 1], ple_ngram, &tel);
                const ms: f32 = @floatCast(gpu_step.elapsedMs(t0, gpu_step.monotonicNowNs()));
                if (next.n_draft != k) return error.VerifyUnsupported;
                if (rep > 0 and std.math.isFinite(ms) and ms > 0) drafts[k] = @min(drafts[k], ms);
            }
        }

        return round_costs.buildLadderWithCopy(plain, copies, drafts, max_d, max_copy_d) orelse error.VerifyUnsupported;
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
            (self.weights.lm_head == .hint8 or self.weights.lm_head == .hint_v2) and
            self.weights.lm_head_q2 != null;
    }

    /// Drafts up to `max_draft` (`1..MAX_DRAFT_TOKENS`) candidate tokens greedily behind the
    /// active drafter interface (MTP first, DFlash2 next); target trunk KV/GDN/QSA/PLE state stays
    /// read-only (Round-0 DFlash2 flushes any deferred prefill append into its own context ring first).
    /// Generates up to `max_draft` MTP draft tokens for `slot`.
    /// Under the shared 1x drafter layout (`max_concurrent > 1`), calling this on a slot that does
    /// not own the drafter intentionally returns `0` (plain slot beside a drafting slot) and
    /// increments `drafts_skipped_not_owner` so lost ownership is visible in telemetry.
    pub fn draftStep(
        self: *MetalExecutor,
        slot: u32,
        last_token: u32,
        max_draft: u32,
        out_draft_tokens: []u32,
    ) ExecutorError!u32 {
        try self.refuseInGroupStep();
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        self.discardPendingMtpLazyForSlot(slot);
        if (self.weights.mtp == null) return 0;
        if (sl.mtp == null) {
            self.drafts_skipped_not_owner += 1;
            return 0;
        }
        const cap = @min(max_draft, @min(spec_decode.MAX_DRAFT_TOKENS, self.maxDraftAt(sl.kv_pos)));
        if (cap == 0 or out_draft_tokens.len == 0) return 0;
        if (@as(u64, sl.kv_pos) + 1 + @as(u64, cap) > @as(u64, self.context_window)) {
            const avail = self.context_window -| (sl.kv_pos + 1);
            if (avail == 0) return 0;
            return drafter_mtp.runMtpDraftStepWithFormTable(
                self.fcCtx(),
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
                self.formTablePtr(),
            );
        }
        return drafter_mtp.runMtpDraftStepWithFormTable(
            self.fcCtx(),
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
            self.formTablePtr(),
        );
    }

    fn formTablePtr(self: *const MetalExecutor) ?*const step_forms.FormTable {
        return if (self.form_table) |*ft| ft else null;
    }

    /// Runs ONE 1-CommandBuffer chained speculative round (`draft_chain -> tree_verify -> GPU argmax+finite`)
    /// with ZERO host readbacks between draft steps or between draft and verify, and ZERO CPU 248K-float scans.
    /// Drafter-agnostic (dispatches via `activeDrafterKind()` so MTP and DFlash2 share the exact same
    /// `draft_ids_gpu -> encodeForwardStepIntoEncoder(DeviceVerifyInput) -> encodeArgmaxFiniteF32` chain).
    /// Strictly READ-ONLY on live slot state; caller commits via `commitSpeculativeRound`.
    /// Pre-GPU validation for `runGreedySpeculativeRound` (zero GPU or slot state mutation).
    /// Shared with `vtable.runGreedySpeculativeRound` so clean refusals happen BEFORE `beginStep`.
    pub fn validateGreedySpeculativeRound(
        self: *const MetalExecutor,
        slot: u32,
        max_draft: u32,
        out_draft_len: usize,
        out_verify_argmax_len: usize,
    ) ExecutorError!void {
        try self.refuseInGroupStep();
        if (!self.verify_ready) return error.VerifyUnsupported;
        if (self.weights.ple_table == null and self.ple_disk != null) {
            // Chained GPU-only draft->verify requires resident GPU PLE; cached PLE uses host-token
            // verify (`verifySpeculativeTree*`) so draft tokens are already on host.
            return error.VerifyUnsupported;
        }
        const sl = self.slotStateConstPtr(slot) orelse return error.InvalidSlot;
        // Check per-slot drafter ownership: under shared 1x drafter (`max_concurrent > 1`),
        // non-owner slots have no drafter and return `n_draft = 0` cleanly in `runGreedySpeculativeRound`.
        const slot_has_drafter = (self.dflash2 != null and self.dflash2SlotConst(slot) != null) or
            (self.weights.mtp != null and sl.mtp != null);
        if (!slot_has_drafter) return;
        if (sl.verify_capture == null) return error.NoActiveVerifyCapture;
        const avail_draft: u32 = self.context_window -| (sl.kv_pos + 1);
        const cap: u32 = @min(
            max_draft,
            @min(spec_decode.MAX_DRAFT_TOKENS, @min(@as(u32, @intCast(out_draft_len)), @min(avail_draft, self.maxDraftAt(sl.kv_pos)))),
        );
        if (cap == 0) return;
        const m_verify: u32 = 1 + cap;
        try self.checkVerifyAt(sl.kv_pos, m_verify);
        if (out_verify_argmax_len < m_verify) return error.BatchTooLarge;
    }

    /// Runs one greedy draft+verify round on `slot`.
    /// Under the shared 1x drafter layout (`max_concurrent > 1`), calling this on a slot that does
    /// not own the drafter intentionally returns `n_draft = 0` (plain slot beside a drafting slot)
    /// and increments `drafts_skipped_not_owner` so lost ownership is visible in telemetry.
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
        try self.validateGreedySpeculativeRound(slot, max_draft, out_draft_tokens.len, out_verify_argmax.len);
        self.discardPendingMtpLazyForSlot(slot);
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        const drafter_kind: spec_decode.DrafterKind = self.activeDrafterKind() orelse blk_dk: {
            if (self.dflash2 != null and self.dflash2Slot(slot) != null) break :blk_dk .dflash2;
            if (self.weights.mtp != null and sl.mtp != null) break :blk_dk .mtp;
            if (self.dflash2 != null or self.weights.mtp != null) {
                self.drafts_skipped_not_owner += 1;
            }
            return .{ .n_draft = 0, .receipt = null };
        };
        if (drafter_kind == .mtp) {
            if (self.weights.mtp == null) return .{ .n_draft = 0, .receipt = null };
            if (sl.mtp == null) {
                self.drafts_skipped_not_owner += 1;
                return .{ .n_draft = 0, .receipt = null };
            }
            if (!sl.mtp.?.has_last_stream) return .{ .n_draft = 0, .receipt = null };
        }
        if (drafter_kind == .dflash2) {
            if (self.dflash2 == null) return .{ .n_draft = 0, .receipt = null };
            if (self.dflash2Slot(slot) == null) {
                self.drafts_skipped_not_owner += 1;
                return .{ .n_draft = 0, .receipt = null };
            }
        }
        const avail_draft: u32 = self.context_window -| (sl.kv_pos + 1);
        const cap: u32 = @min(
            max_draft,
            @min(spec_decode.MAX_DRAFT_TOKENS, @min(@as(u32, @intCast(out_draft_tokens.len)), @min(avail_draft, self.maxDraftAt(sl.kv_pos)))),
        );
        if (cap == 0) return .{ .n_draft = 0, .receipt = null };
        const m_verify: u32 = 1 + cap;

        sl.dirty = true;
        const t_start_ns = gpu_step.monotonicNowNs();
        const kv0 = sl.kv_pos;
        const rt0 = self.last_runtime_compile_count;

        if (drafter_kind == .dflash2) self.finishTurnRings(slot);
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
                const ds = self.dflash2Slot(slot).?;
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
        if (self.weights.ple_table != null) {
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
                vc_ptr.ownTaps(dw.config.num_target_layers),
            );
            sl.dflash2_tap_captured_rows = 0;
        }
        defer if (drafter_kind == .dflash2) {
            sl.dflash2_tap = null;
        };

        // 2. Prepare verify `StepScratchPlan` at `post_stage_off` (all verify `PHASE_PERSISTENT`
        //    buffers allocated & host-staged BEFORE `beginCommandBuffer` -> 0 `Error.Busy`, 0 CPU races!).
        const stage_prefix_bytes: u64 = @intCast(self.scratch_arena.offset);
        const dev_in: forward_dataflow.DeviceVerifyInput = .{
            .ids_i32 = draft_ids_gpu, // exact [1 + cap] i32
            .ple_prev_hist = ple_prev_hist_opt,
        };
        var prep = try forward_dataflow.prepareForwardStepTreeWithCachedPle(
            self.ctx.dev,
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            .tree_verify,
            null,
            dev_in,
            null,
            sl,
            true,
            null,
            null,
            ple_ngram,
            self.hint4l_thresholds,
        );
        prep.form_table = if (self.form_table) |*ft| ft else null;
        prep.speed_borders = self.speedBorders();

        // 3. Encode ENTIRE draft -> verify -> GPU argmax+finite chain into ONE CommandBuffer!
        var step = try gpu_step.StepScope.begin(&self.ctx, &self.scratch_arena);
        step.track_inflight = self.willLogStepTiming(m_verify);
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
                var draft_sc = drafter_mtp.ScratchCursor.fromArenaAt(&self.scratch_arena, prep.sc.persistent_end).withFormTable(self.formTablePtr());
                try drafter_mtp.encodeMtpDraftChain(
                    self.ctx.dev,
                    self.fcCache(),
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
                    self.speedBorders(),
                );
                sl.mtp.?.recordChainedScratchHighWater(stage_prefix_bytes + @as(u64, @intCast(draft_sc.high_water -| prep.sc.persistent_end)));
                if (draft_sc.high_water > self.scratch_arena.offset) {
                    self.scratch_arena.offset = draft_sc.high_water;
                    if (self.scratch_arena.offset > self.scratch_arena.high_water) {
                        self.scratch_arena.high_water = self.scratch_arena.offset;
                    }
                }
            },
            .dflash2 => {
                var draft_sc = drafter_dflash2.ScratchCursor.fromArenaAt(&self.scratch_arena, prep.sc.persistent_end).withFormTable(self.formTablePtr());
                if (df2_pending_opt) |pp| {
                    _ = try drafter_dflash2.encodeAppendContext(
                        self.ctx.dev,
                        self.fcCache(),
                        enc,
                        &draft_sc,
                        pp.pos_arr,
                        &self.dflash2.?,
                        &pp.ds_before,
                        self.promptTaps(),
                        pp.n_rows,
                    );
                    enc.memoryBarrierBuffers();
                }
                try drafter_dflash2.encodeDraftBlock(
                    self.ctx.dev,
                    self.fcCache(),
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
        // kicks the GPU asynchronously after L0 and mid-trunk (L19 on 40L -> 3 CBs total,
        // strictly below `HoldContext.MAX_INFLIGHT_CBS = 10`, 0 drains, 0-ULP bit-exact).
        const chained_lm_mode = try forward_dataflow.requireBf16LmHeadOutputMode(self.weights.lm_head, m_verify, null);
        const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
            self.ctx.dev,
            self.fcCache(),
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
            chained_lm_mode,
            telemetry,
        );
        // 3c. GPU Argmax + NaN/Inf check directly over exact BF16 verify logit rows (`uint4` scan).
        enc.memoryBarrierBuffers();
        const logits_bf16 = meta.logits_bf16 orelse return error.InvalidShape;
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteBf16(self.ctx.dev, &self.ctx.pipelines, enc, .{
            .logits = logits_bf16,
            .part_val = part_val,
            .part_idx = part_idx,
            .out_ids = verify_argmax_gpu,
            .nonfinite_flag = nonfinite_flag,
            .dst_offset = 0,
            .suppress_mask = self.weights.suppressMaskGpuOpt(),
        });

        // 4. ONE `commitAndWait()` for the entire draft + verify + argmax chain!
        const t_before_commit_ns = gpu_step.monotonicNowNs();
        const tm = try step.commitAndWait();
        const t_after_commit_ns = gpu_step.monotonicNowNs();

        // 5. GPU finite check (zero 248K-float CPU scans!)
        if (nonfinite_flag.hostSlice(u32).?[0] != 0) return error.NonFiniteLogits;

        // 6. Read ONLY tiny token ID arrays (`cap` draft tokens + `1 + cap` verify argmaxes)
        const dids_s = draft_ids_gpu.hostSlice(i32) orelse return error.InvalidShape;
        try gpu_token_ids.read(dids_s[1..][0..cap], self.cfg.vocab_size, out_draft_tokens);
        const vam_s = verify_argmax_gpu.hostSlice(i32) orelse return error.InvalidShape;
        try gpu_token_ids.read(vam_s[0..m_verify], self.cfg.vocab_size, out_verify_argmax);

        if (df2_pending_opt) |pp| {
            const ds = self.dflash2Slot(slot).?;
            ds.* = pp.ds_after;
            ds.pending_append_rows = 0;
            ds.pending_append_first_pos = 0;
        }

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
            .max_inflight = step.max_inflight,
            .cap_waits = step.cap_waits,
        };
        self.last_receipt = rcpt;
        self.logStepTiming("spec_chain", m_verify, kv0, true, rcpt, rt0);
        return .{ .n_draft = cap, .receipt = rcpt };
    }

    /// Runs ONE standalone Metal CommandBuffer for Round-0 DFlash2 `encodeDraftSelector`
    /// (`[root_token, mask x (q_len-1)]` -> top-K candidates + pairwise selector probabilities)
    /// and expands the best-first branching `SpecTree` on CPU in unified memory.
    /// Strictly READ-ONLY on live slot state.
    /// Pre-GPU validation for `draftSpeculativeTree` (zero GPU or slot state mutation).
    pub fn validateDraftSpeculativeTree(self: *const MetalExecutor, slot: u32) ExecutorError!void {
        if (self.slotStateConstPtr(slot) == null) return error.InvalidSlot;
        try self.refuseInGroupStep();
        if (!self.usesDFlash2SelectorTree() or self.dflash2 == null or self.dflash2SlotConst(slot) == null) {
            return error.UnsupportedDFlash2Geometry;
        }
    }

    pub fn draftSpeculativeTree(
        self: *MetalExecutor,
        slot: u32,
        root_token: u32,
        max_draft: u32,
        end_tokens: []const i32,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!spec_tree.SpecTree {
        self.discardPendingMtpLazyForSlot(slot);
        try self.validateDraftSpeculativeTree(slot);
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        const dw = &self.dflash2.?;
        const ds = self.dflash2Slot(slot).?;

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

        self.finishTurnRings(slot);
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

        var draft_sc = drafter_dflash2.ScratchCursor.fromArena(&self.scratch_arena).withFormTable(self.formTablePtr());

        var step = try gpu_step.StepScope.begin(&self.ctx, &self.scratch_arena);
        errdefer step.abort();

        if (pending_opt) |pp| {
            _ = try drafter_dflash2.encodeAppendContext(
                self.ctx.dev,
                self.fcCache(),
                &step.enc,
                &draft_sc,
                pp.pos_arr,
                dw,
                &pp.ds_before,
                self.promptTaps(),
                pp.n_rows,
            );
            step.enc.memoryBarrierBuffers();
        }

        const sel_cfg = self.dflash2SelectorConfig();
        try drafter_dflash2.encodeDraftSelectorWithConfig(
            self.ctx.dev,
            self.fcCache(),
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
            sel_cfg,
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
        const cands_s = out_cands_i32.hostSlice(i32).?;
        try gpu_token_ids.check(cands_s, self.cfg.vocab_size);

        if (pending_opt) |pp| {
            ds.* = pp.ds_after;
            ds.pending_append_rows = 0;
            ds.pending_append_first_pos = 0;
        }

        var eff_budget = sel_cfg.budget;
        eff_budget.max_nodes = @min(sel_cfg.budget.max_nodes, @as(u16, @intCast(max_draft_clamped + 1)));
        eff_budget.min_nodes = @min(sel_cfg.budget.min_nodes, eff_budget.max_nodes);
        const tree = spec_tree.expandBestFirstTree(
            root_token,
            cands_s,
            out_probs_f32.hostSlice(f32).?,
            @intCast(q_len - 1),
            @intCast(k_sel),
            eff_budget,
            sel_cfg.calib,
            end_tokens,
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

    /// Pre-GPU validation for `verifySpeculativeTree*` (zero GPU or slot state mutation).
    /// Shared with `vtable.verifySpeculativeTree*` so clean refusals happen BEFORE `beginStep`.
    pub fn validateVerifyTree(
        self: *const MetalExecutor,
        slot: u32,
        tree: *const spec_tree.SpecTree,
        argmax_len: ?usize,
        logits_len: ?usize,
        topk_k: ?u32,
        topk_len: ?usize,
    ) ExecutorError!void {
        try self.refuseInGroupStep();
        if (!self.verify_ready) return error.VerifyUnsupported;
        const sl = self.slotStateConstPtr(slot) orelse return error.InvalidSlot;
        const m_verify: u32 = tree.len;
        if (m_verify < 2 or m_verify > spec_decode.MAX_VERIFY_TOKENS) return error.InvalidShape;
        const shape: step_kernels.Shape = if (tree.isLinearChain()) .line else .tree;
        if (step_kernels.choose(forward_dataflow.kernelPack(self.active_route, &self.weights), shape, m_verify, self.speedBorders().hint8_unified_max_m) == null) return error.VerifyUnsupported;
        try self.checkVerifyAt(sl.kv_pos, m_verify);
        if (argmax_len) |l| if (l < m_verify) return error.InvalidShape;
        if (logits_len) |l| if (l < m_verify) return error.InvalidShape;
        if (topk_k) |k_req| {
            if (k_req == 0 or k_req > qwen4_model.dispatch.MAX_GPU_TOPK) return error.InvalidShape;
            const need = @as(usize, m_verify) * @as(usize, k_req);
            if ((topk_len orelse 0) < need) return error.InvalidShape;
        }
        if (sl.verify_capture == null) return error.NoActiveVerifyCapture;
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
        self.discardPendingMtpLazyForSlot(slot);
        self.discardPendingChunkPlePrefetch();
        const m_verify = tree.len;
        try self.validateVerifyTree(
            slot,
            tree,
            if (out_verify_argmax) |oa| oa.len else null,
            if (out_verify_logits) |ol| ol.len else null,
            if (out_verify_topk) |tk| tk.k_req else null,
            if (out_verify_topk) |tk| @min(tk.out_vals.len, tk.out_ids.len) else null,
        );
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;

        sl.dirty = true;
        const t_start_ns = gpu_step.monotonicNowNs();
        const kv0 = sl.kv_pos;
        const rt0 = self.last_runtime_compile_count;
        const vocab: i32 = @intCast(self.cfg.vocab_size);

        // Enable read-only target-layer DFlash2 tap capture into `vc.dflash2_taps` during verify.
        const do_df2_tap = self.dflash2 != null and self.dflash2Slot(slot) != null;
        if (do_df2_tap) {
            const dw = &self.dflash2.?;
            const vc_ptr = &sl.verify_capture.?;
            sl.dflash2_tap = dw.config.toTapSpec(
                self.dflash2_tap_mode,
                self.dflash2_layer_shift,
                spec_decode.MAX_VERIFY_TOKENS,
                vc_ptr.ownTaps(dw.config.num_target_layers),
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

        const cached_ple_opt: ?forward_dataflow.PleCachedStepInput = if (self.ple_disk) |pd| .{
            .ple_disk = pd,
            .pregathered = null,
        } else null;

        var prep = try forward_dataflow.prepareForwardStepTreeWithCachedPle(
            self.ctx.dev,
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            .tree_verify,
            tree.tokens[0..m_verify],
            null,
            tree,
            sl,
            true,
            null,
            cached_ple_opt,
            ple_ngram,
            self.hint4l_thresholds,
        );
        prep.form_table = if (self.form_table) |*ft| ft else null;
        prep.speed_borders = self.speedBorders();

        const do_verify_prof = blk_vp: {
            if (!self.verify_profile_enabled) break :blk_vp false;
            const c = self.verify_profile_calls;
            self.verify_profile_calls +%= 1;
            break :blk_vp (c >= 3 and c < 13);
        };

        var step = try gpu_step.StepScope.begin(&self.ctx, &self.scratch_arena);
        step.track_inflight = self.willLogStepTiming(m_verify);
        errdefer step.abort();
        var enc = &step.enc;

        const lm_mode = forward_dataflow.selectLmHeadOutputMode(
            self.weights.lm_head,
            m_verify,
            out_verify_logits != null,
            if (out_verify_topk) |tk| tk.k_req else null,
        );
        const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
            self.ctx.dev,
            self.fcCache(),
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
            lm_mode,
            telemetry,
        );
        if (meta.prof_split_active) enc = &step.enc;

        if (!meta.prof_split_active) enc.memoryBarrierBuffers();
        if (lm_mode == .bf16_only) {
            const logits_bf16 = meta.logits_bf16 orelse return error.InvalidShape;
            if (out_verify_topk) |tk| {
                _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(self.ctx.dev, &self.ctx.pipelines, enc, .{
                    .logits = logits_bf16,
                    .part_val = part_val.?,
                    .part_idx = part_idx.?,
                    .out_val = tk_out_val.?,
                    .out_idx = tk_out_idx.?,
                    .nonfinite_flag = nonfinite_flag,
                    .k_req = tk.k_req,
                    .suppress_mask = self.weights.suppressMaskGpuOpt(),
                });
            } else {
                _ = try qwen4_model.dispatch.encodeArgmaxFiniteBf16(self.ctx.dev, &self.ctx.pipelines, enc, .{
                    .logits = logits_bf16,
                    .part_val = part_val.?,
                    .part_idx = part_idx.?,
                    .out_ids = verify_argmax_gpu.?,
                    .nonfinite_flag = nonfinite_flag,
                    .dst_offset = 0,
                    .suppress_mask = self.weights.suppressMaskGpuOpt(),
                });
            }
        } else {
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
                    tm.elapsedMs(),
                    rb1_ms,
                    rbm_ms,
                    meta.prof_lm_direct_f32,
                },
            );
        }

        if (out_verify_argmax) |oa| {
            const vam_s = verify_argmax_gpu.?.hostSlice(i32) orelse return error.InvalidShape;
            try gpu_token_ids.read(vam_s[0..m_verify], self.cfg.vocab_size, oa);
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
            try gpu_token_ids.readTopK(gi[0..n_out], self.cfg.vocab_size, tk.out_ids);
            @memcpy(tk.out_vals[0..n_out], gv[0..n_out]);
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
            .max_inflight = step.max_inflight,
            .cap_waits = step.cap_waits,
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

    /// Pre-GPU validation for `commitSpeculative*` (zero GPU or slot state mutation).
    /// Shared with `vtable.commitSpeculative*` so clean refusals happen BEFORE `beginStep`.
    pub fn validateCommitSpeculative(
        self: *const MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        accepted_path_opt: ?[]const u32,
    ) ExecutorError!void {
        const sl = self.slotStateConstPtr(slot) orelse return error.InvalidSlot;
        try self.refuseInGroupStep();
        const vc = if (sl.verify_capture) |*v| v else return error.NoActiveVerifyCapture;
        const k_commit: u32 = accepted + 1;
        if (vc.active_len == 0 or k_commit > vc.active_len or verified_tokens.len != k_commit) {
            return error.InvalidAcceptedCount;
        }
        if (vc.active_kv_pos != sl.kv_pos) return error.NoActiveVerifyCapture;
        var is_seq_prefix = true;
        if (accepted_path_opt) |ap| {
            if (ap.len != k_commit) return error.InvalidAcceptedCount;
            for (ap, 0..) |node, pi| {
                if (node >= vc.active_len) return error.InvalidAcceptedCount;
                if (node != pi) is_seq_prefix = false;
            }
        }
        if (!vc.gdn_replay_valid) return error.NoActiveVerifyCapture;
        if (self.active_route == .oq4e and !is_seq_prefix) return error.VerifyUnsupported;
    }

    pub fn commitSpeculativeRoundPath(
        self: *MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        accepted_path_opt: ?[]const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        try self.validateCommitSpeculative(slot, accepted, verified_tokens, accepted_path_opt);
        const k_commit: u32 = accepted + 1;
        var default_path: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
        for (0..k_commit) |pi| default_path[pi] = @intCast(pi);
        const path: []const u32 = accepted_path_opt orelse default_path[0..k_commit];

        defer self.returnVerifyCapture(slot);
        _ = try self.executeCommitFastPath(slot, accepted, verified_tokens, path, null, ple_ngram, telemetry);
    }

    /// Result of single-sync greedy DFlash2 `verify + accept + commit + append (+ optional next draft)`.
    pub const VerifyCommitAndDraftTreeResult = struct {
        accepted: u32,
        k_commit: u32,
        bonus_token: u32,
        stopped_on_eos: bool,
        hit_think_end: u32,
        emitted_len: u32,
        terminal_node: u32,
        verify_argmax: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
        accepted_path: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
        committed_tokens: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
        emitted: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
        next_tree: ?spec_tree.SpecTree = null,
    };

    pub fn dflash2DraftCount(self: *const MetalExecutor) u32 {
        return if (self.dflash2) |dw| dw.config.draftCount() else 0;
    }

    /// Single-owner plan-mode calculation of `verifyCommitAndDraftNextTree` pre-staged scratch
    /// bytes (`post_stage_off`), mirroring its exact `allocTensor` sequence.
    pub fn planDf21SyncStageBytes(ple_state_len: u32, max_q_len: u32, max_k_sel: u32) u64 {
        var cur = drafter_dflash2.ScratchCursor.initPlan();
        const active_i: i32 = @intCast(spec_decode.MAX_VERIFY_TOKENS);
        _ = cur.allocTensor(&.{80}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{1}, .uint32) catch unreachable;
        _ = cur.allocTensor(&.{active_i}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{ active_i, 1 }, .float32) catch unreachable;
        _ = cur.allocTensor(&.{ active_i, 64 }, .float32) catch unreachable;
        _ = cur.allocTensor(&.{ active_i, 64 }, .int32) catch unreachable;
        _ = cur.allocTensor(&.{active_i}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{1}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{3}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{@intCast(@max(ple_state_len, 1))}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{2}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{@intCast(@max(max_q_len, 2))}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{1}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{5}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{16}, .uint32) catch unreachable;
        const q_eff: u32 = @max(max_q_len, 2);
        const k_eff: u32 = @min(@max(max_k_sel, 1), 16);
        _ = cur.allocTensor(&.{@intCast((q_eff - 1) * k_eff)}, .int32) catch unreachable;
        _ = cur.allocTensor(&.{@intCast((q_eff - 1) * k_eff * k_eff)}, .float32) catch unreachable;
        _ = cur.allocTensor(&.{1}, .uint32) catch unreachable;
        return cur.high_water;
    }

    /// Bytes held by `kraw_list` across a DFlash2 draft when QSA pool+tail is deferred into
    /// Selector Head's Pass-1 wave (`verifyCommitAndDraftNextTree` and `executeCommitFastPath`).
    pub fn planDFlash2CommitKrawBytes(cfg: config.Config, full_layers: u32) u64 {
        var cur = drafter_dflash2.ScratchCursor.initPlan();
        const rows: i32 = @intCast(spec_decode.MAX_VERIFY_TOKENS);
        const hd: i32 = @intCast(@max(cfg.qsa.head_dim, 128));
        for (0..full_layers) |_| {
            _ = cur.allocTensor(&.{ rows, hd }, .bfloat16) catch unreachable;
        }
        return cur.high_water;
    }

    /// Splits `n_gdn` deferred `gdn_decode_replay` dispatches across the 3 Selector Head waves:
    ///   - Wave 3b (`during_pass1`, Q2 LM-head Pass-1): `[0 .. s1)` (40%, e.g. 12 of 30)
    ///   - Wave 3c (`during_pass2`, 7-TG rerank):       `[s1 .. s2)` (40%, e.g. 12 of 30)
    ///   - Wave 3d (`during_edges`, 7-TG edges_probs):  `[s2 .. n_gdn)` (20%, e.g. 6 of 30)
    pub fn gdnReplayWaveSplits(n_gdn: usize) struct { s1: usize, s2: usize } {
        return .{
            .s1 = (n_gdn * 2) / 5,
            .s2 = (n_gdn * 4) / 5,
        };
    }

    fn encodeGdnDecodeReplayRange(
        dev: qs.Device,
        pcache: *qs.PipelineCache,
        enc: *qs.Encoder,
        sl: *const forward_dataflow.SlotDataflowState,
        vc: *const spec_decode.VerifyCaptureState,
        gdn_alt: []const quickweights.GdnStateDvDk,
        conv_alt: []const qs.Tensor,
        active_i: i32,
        path_t: qs.Tensor,
        n_path_t: qs.Tensor,
        conv_rows_t: qs.Tensor,
        start_gi: usize,
        end_gi: usize,
    ) forward_dataflow.DataflowError!void {
        for (start_gi..end_gi) |gi| {
            const gi_idx = sl.gdnBufIdx(gi);
            const st_in = if (gi_idx == 1) gdn_alt[gi].raw else sl.gdn_states[gi].raw;
            const st_out = if (gi_idx == 0) gdn_alt[gi].raw else sl.gdn_states[gi].raw;
            const co_raw = if (gi_idx == 0) conv_alt[gi] else sl.gdn_conv_states[gi];
            const pk_v = try forward_dataflow.viewAs(vc.gdn_pk[gi], &.{ active_i, 16, 128 }, .float32);
            const pv_v = try forward_dataflow.viewAs(vc.gdn_pv[gi], &.{ active_i, 32, 128 }, .float32);
            const pg_v = try forward_dataflow.viewAs(vc.gdn_pg[gi], &.{ active_i, 32, 2 }, .float32);
            const ci_v = try forward_dataflow.viewAs(vc.gdn_conv_in[gi], &.{ 1, active_i + 3, 8192 }, .bfloat16);
            const co_v = try forward_dataflow.viewAs(co_raw, &.{ 1, 3, 8192 }, .bfloat16);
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

    /// What a DFlash2 commit holds in the scratch arena when it appends the accepted rows, in `verifyCommitAndDraftNextTree`
    /// and in `executeCommitFastPath`: the replay on oQ4e, the gathered index keys and taps, and the pooling of the keys.
    pub fn planDFlash2CommitBytes(cfg: config.Config, active_route: route.ActiveRoute, gdn_layers: u32, full_layers: u32, df2_cfg: drafter_dflash2.DFlash2Config) u64 {
        var cur = drafter_dflash2.ScratchCursor.initPlan();
        const rows: i32 = @intCast(spec_decode.MAX_VERIFY_TOKENS);
        const hd: i32 = @intCast(@max(cfg.qsa.head_dim, 128));
        const ratio: i32 = @intCast(@max(cfg.qsa.compress_ratio, 1));
        if (active_route == .oq4e) for (0..gdn_layers) |_| {
            _ = cur.allocTensor(&.{ rows, 4096 }, .bfloat16) catch unreachable;
        };
        for (0..full_layers) |_| {
            _ = cur.allocTensor(&.{ rows, hd }, .bfloat16) catch unreachable; // gathered keys
            _ = cur.allocTensor(&.{ ratio - 1 + rows, hd }, .bfloat16) catch unreachable; // with the tail in front
        }
        for (0..df2_cfg.num_target_layers) |_| {
            _ = cur.allocTensor(&.{ rows, @intCast(df2_cfg.hidden_size) }, .bfloat16) catch unreachable;
        }
        return cur.high_water;
    }

    pub fn canVerifyCommitAndDraftNextTree(
        self: *const MetalExecutor,
        slot: u32,
        tree: *const spec_tree.SpecTree,
        eos_len: usize,
        host_has_model_mask: bool,
    ) bool {
        if (self.active_route == .oq4e) return false;
        if (self.pending_plain_len != 0 or self.inGroupStep(slot)) return false;
        if (host_has_model_mask and !self.weights.has_suppress_mask) return false;
        if (eos_len > 64) return false;
        const dw = if (self.dflash2) |*d| d else return false;
        if (dw.config.num_target_layers == 0 or dw.config.sliding_window < tree.len) return false;
        const sl = self.slotStateConstPtr(slot) orelse return false;
        if (self.dflash2SlotConst(slot) == null) return false;
        if (sl.plain_pipe_discarded or !sl.dflash2_tap_enabled) return false;
        if (sl.gdn_states_alt == null or sl.gdn_conv_states_alt == null) return false;
        if (sl.activePleConvState() != null and !sl.ple_conv_valid) return false;
        const vc = if (sl.verify_capture) |*v| v else return false;
        if (vc.dflash2_num_taps < dw.config.num_target_layers) return false;
        const ratio: u32 = @max(self.cfg.qsa.compress_ratio, 1);
        for (sl.qsa_k_tail_lens, sl.qsa_k_raw_tails) |tl, rt| {
            if (tl >= ratio or rt.shape[0] < @as(i32, @intCast(ratio))) return false;
        }
        self.validateVerifyTree(slot, tree, tree.len, null, null, null) catch return false;
        self.validateDraftSpeculativeTree(slot) catch return false;
        return true;
    }

    pub fn validateVerifyCommitAndDraftNextTree(
        self: *const MetalExecutor,
        slot: u32,
        tree: *const spec_tree.SpecTree,
        end_tokens: []const i32,
        rem_budget: u32,
        max_tokens_rem: u32,
        host_has_model_mask: bool,
    ) ExecutorError!void {
        if (rem_budget == 0 or max_tokens_rem == 0) return error.InvalidShape;
        if (!self.canVerifyCommitAndDraftNextTree(slot, tree, end_tokens.len, host_has_model_mask)) {
            return error.VerifyUnsupported;
        }
    }

    /// Single-sync greedy DFlash2 round (`qwen4#207` item 2 Part 2): executes target branching-tree
    /// verify + GPU full-vocab top-1/finite + `SpecVerifyGreedyCore` + 4-subsystem atomic commit
    /// (`GDN` replay, `KV+kraw` dynamic path gather, `PLE` rolling conv gather, `QSA` dynamic pool+tail,
    /// `DFlash2` circular ring append) + optional Round `N+1` DFlash2 selector draft inside ONE
    /// `StepScope` with ONE `commitAndWait()` per round.
    pub fn verifyCommitAndDraftNextTree(
        self: *MetalExecutor,
        slot: u32,
        tree: *const spec_tree.SpecTree,
        end_tokens: []const i32,
        rem_budget: u32,
        max_tokens_rem: u32,
        think_end_tok: u32,
        next_max_draft: u32,
        host_has_model_mask: bool,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!VerifyCommitAndDraftTreeResult {
        self.discardPendingChunkPlePrefetch();
        self.discardPendingMtpLazyAll();
        try self.validateVerifyCommitAndDraftNextTree(
            slot,
            tree,
            end_tokens,
            rem_budget,
            max_tokens_rem,
            host_has_model_mask,
        );
        const ds = self.dflash2Slot(slot) orelse return error.UnsupportedDFlash2Geometry;
        if (ds.pending_append_rows > 0) {
            try self.flushPendingDFlash2AppendSync(slot);
        }

        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        const vc = &sl.verify_capture.?;
        const dw = &self.dflash2.?;
        const gdn_alt = sl.gdn_states_alt orelse return error.NoActiveVerifyCapture;
        const conv_alt = sl.gdn_conv_states_alt orelse return error.NoActiveVerifyCapture;

        const m_verify: u32 = tree.len;
        const active_i: i32 = @intCast(m_verify);
        const base_pos: u32 = sl.kv_pos;
        const ratio: u32 = @max(self.cfg.qsa.compress_ratio, 1);
        const qsa_hd: u32 = @max(self.cfg.qsa.head_dim, 128);
        const qsa_rope_dim: u32 = @min(self.cfg.rotaryDims(), qsa_hd);
        const ple_state_len: u32 = if (sl.activePleConvState()) |pcs| @intCast(pcs.shape[1]) else 0;

        const max_draft_clamped: u32 = @min(next_max_draft, @min(spec_decode.MAX_DRAFT_TOKENS, dw.config.draftCount()));
        const fuse_next_draft = max_draft_clamped > 0 and
            (@as(u64, base_pos) + @as(u64, m_verify) + @as(u64, max_draft_clamped) + 1 <= @as(u64, self.context_window));
        const q_len: u32 = if (fuse_next_draft) (max_draft_clamped + 1) else @max(@as(u32, 2), dw.config.draftCount() + 1);
        const k_sel: u32 = @min(@max(dw.config.selector_top_k, 1), 16);

        var max_splits: u32 = 2;
        if (fuse_next_draft) {
            for (1..@as(usize, m_verify) + 1) |kc| {
                var ds_tmp = ds.*;
                const pl = try ds_tmp.planAppend(@intCast(kc));
                ds_tmp.commitAppendPlan(pl);
                const ap = try drafter_dflash2.planDraftAttn(&ds_tmp, ds_tmp.absLen(), q_len, dw.config.sliding_window);
                if (ap.splits > max_splits) max_splits = ap.splits;
            }
        }

        sl.dirty = true;
        const t_start_ns = gpu_step.monotonicNowNs();
        const rt0 = self.last_runtime_compile_count;

        sl.dflash2_tap = dw.config.toTapSpec(
            self.dflash2_tap_mode,
            self.dflash2_layer_shift,
            spec_decode.MAX_VERIFY_TOKENS,
            vc.ownTaps(dw.config.num_target_layers),
        );
        sl.dflash2_tap_captured_rows = 0;
        defer sl.dflash2_tap = null;

        const dev = self.ctx.dev;
        const pcache = &self.ctx.pipelines;
        const fc_cache = self.fcCache();
        const scratch = &self.scratch_arena;
        try scratch.reset();

        // Pre-stage ALL host-written inputs & host-readable outputs monotonically at offset 0 of
        // `scratch` BEFORE opening the Metal CommandBuffer.
        const verify_in_i32 = try scratch.allocTensor(&.{80}, .int32);
        const vis = verify_in_i32.hostSlice(i32).?;
        @memset(vis, 0);
        for (0..m_verify) |i| {
            vis[i] = @intCast(tree.tokens[i]);
            vis[8 + i] = @intCast(tree.parents[i]);
        }
        @memcpy(vis[16..][0..end_tokens.len], end_tokens);

        const verify_nonfinite = try scratch.allocTensor(&.{1}, .uint32);
        verify_nonfinite.hostSlice(u32).?[0] = 0;
        const verify_argmax_gpu = try scratch.allocTensor(&.{active_i}, .int32);
        const tk_out_val = try scratch.allocTensor(&.{ active_i, 1 }, .float32);
        const tk_part_val = try scratch.allocTensor(&.{ active_i, 64 }, .float32);
        const tk_part_idx = try scratch.allocTensor(&.{ active_i, 64 }, .int32);

        const out_path = try scratch.allocTensor(&.{active_i}, .int32);
        @memset(out_path.hostSlice(i32).?, 0);
        const out_n_path = try scratch.allocTensor(&.{1}, .int32);
        out_n_path.hostSlice(i32).?[0] = 0;
        const out_conv_rows = try scratch.allocTensor(&.{3}, .int32);
        @memset(out_conv_rows.hostSlice(i32).?, 0);
        const out_ple_rows = try scratch.allocTensor(&.{@intCast(@max(ple_state_len, 1))}, .int32);
        @memset(out_ple_rows.hostSlice(i32).?, 0);
        const out_df2_pos = try scratch.allocTensor(&.{2}, .int32);
        const out_df2_draft_ids = try scratch.allocTensor(&.{@intCast(q_len)}, .int32);
        {
            const dids = out_df2_draft_ids.hostSlice(i32).?;
            dids[0] = 0;
            for (1..q_len) |di| dids[di] = @intCast(dw.config.mask_token_id);
        }
        const out_df2_q_pos = try scratch.allocTensor(&.{1}, .int32);
        const out_df2_attn_meta = try scratch.allocTensor(&.{5}, .int32);
        const out_meta = try scratch.allocTensor(&.{16}, .uint32);
        @memset(out_meta.hostSlice(u32).?, 0);

        var out_cands_i32_opt: ?qs.Tensor = null;
        var out_probs_f32_opt: ?qs.Tensor = null;
        var draft_nonfinite_opt: ?qs.Tensor = null;
        if (fuse_next_draft) {
            out_cands_i32_opt = try scratch.allocTensor(&.{@intCast((q_len - 1) * k_sel)}, .int32);
            out_probs_f32_opt = try scratch.allocTensor(&.{@intCast((q_len - 1) * k_sel * k_sel)}, .float32);
            const dnf = try scratch.allocTensor(&.{1}, .uint32);
            dnf.hostSlice(u32).?[0] = 0;
            draft_nonfinite_opt = dnf;
        }
        const post_stage_off = scratch.offset;

        const cached_ple_opt: ?forward_dataflow.PleCachedStepInput = if (self.ple_disk) |pd| .{
            .ple_disk = pd,
            .pregathered = null,
        } else null;

        var prep = try forward_dataflow.prepareForwardStepTreeWithCachedPle(
            dev,
            scratch,
            &self.weights,
            self.cfg,
            self.active_route,
            .tree_verify,
            tree.tokens[0..m_verify],
            null,
            tree,
            sl,
            true,
            null,
            cached_ple_opt,
            ple_ngram,
            self.hint4l_thresholds,
        );
        prep.form_table = if (self.form_table) |*ft| ft else null;
        prep.speed_borders = self.speedBorders();

        var step = try gpu_step.StepScope.begin(&self.ctx, scratch);
        step.track_inflight = self.willLogStepTiming(m_verify);
        errdefer step.abort();
        const enc = &step.enc;

        // ── Wave 0: Read-only target tree verify + full-vocab TopK(k=1) + SpecVerifyGreedyCore ──
        const df2_lm_mode = try forward_dataflow.requireBf16LmHeadOutputMode(self.weights.lm_head, m_verify, 1);
        const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
            dev,
            fc_cache,
            enc,
            &self.ctx,
            &step,
            false,
            scratch,
            &prep,
            &self.weights,
            self.cfg,
            self.active_route,
            .tree_verify,
            tree.tokens[0..m_verify],
            sl,
            df2_lm_mode,
            telemetry,
        );
        if (!meta.vc_gdn_replay_valid) return error.NoActiveVerifyCapture;
        try prep.plan.expected_calls.verify(telemetry);

        enc.memoryBarrierBuffers();
        const logits_bf16 = meta.logits_bf16 orelse return error.InvalidShape;
        const verify_argmax_2d = try forward_dataflow.viewAs(verify_argmax_gpu, &.{ active_i, 1 }, .int32);
        _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(dev, pcache, enc, .{
            .logits = logits_bf16,
            .part_val = tk_part_val,
            .part_idx = tk_part_idx,
            .out_val = tk_out_val,
            .out_idx = verify_argmax_2d,
            .nonfinite_flag = verify_nonfinite,
            .k_req = 1,
            .suppress_mask = self.weights.suppressMaskGpuOpt(),
        });

        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeSpecVerifyGreedy(dev, pcache, enc, .{
            .verify_in_i32 = verify_in_i32,
            .verify_argmax = verify_argmax_gpu,
            .verify_nonfinite = verify_nonfinite,
            .out_path = out_path,
            .out_n_path = out_n_path,
            .out_conv_rows = out_conv_rows,
            .out_ple_rows = out_ple_rows,
            .out_df2_pos = out_df2_pos,
            .out_df2_draft_ids = out_df2_draft_ids,
            .out_df2_q_pos = out_df2_q_pos,
            .out_df2_attn_meta = out_df2_attn_meta,
            .out_meta = out_meta,
            .active_len = m_verify,
            .vocab_size = self.cfg.vocab_size,
            .n_eos = @intCast(end_tokens.len),
            .rem_budget = rem_budget,
            .max_tokens_rem = max_tokens_rem,
            .think_end_tok = think_end_tok,
            .base_pos = base_pos,
            .ple_state_len = ple_state_len,
            .df2_head = ds.head,
            .df2_ctx_len = ds.ctx_len,
            .df2_base_pos = ds.base_pos,
            .df2_ring_cap = ds.ring_cap,
            .df2_sliding_window = dw.config.sliding_window,
            .df2_q_len = q_len,
            .df2_attn_want = drafter_dflash2.defaultAttnSplitWant(),
        });

        // Wave 0 already flushed CB 0 (after L0) and CB 1 (after L19) inside `encodeForwardStepIntoEncoder`,
        // so the GPU is already busy running CB 0/1 while CPU finishes encoding Wave 0's tail + Wave 1..3.
        // A single buffer barrier orders Wave 0 reads of `prep` before `sc_cur` reuses `[post_stage_off, ...)`
        // without creating an extra CB boundary drain (`3` CBs total vs `4` in 2-wait).
        enc.memoryBarrierBuffers();
        var sc_cur = drafter_dflash2.ScratchCursor.fromArenaAt(scratch, post_stage_off).withFormTable(self.formTablePtr());

        // ── Wave 1: Commit gathers (plus inline GDN replay only when no Round N+1 draft follows) ──
        // When `fuse_next_draft == true`, DFlash2 only depends on `5x df2_taps_gathered` (not on
        // GDN state or QSA pools). Deferring `30x gdn_decode_replay` and `10x qsa_pool_k_prep_with_tail_dyn`
        // into Selector Head's 3 waves overlaps them with Q2 LM-head / 7-TG rerank / 7-TG edges_probs
        // with zero kernel changes and 0-ULP bit-exact outputs.
        if (!fuse_next_draft) {
            try encodeGdnDecodeReplayRange(
                dev,
                pcache,
                enc,
                sl,
                vc,
                gdn_alt,
                conv_alt,
                active_i,
                out_path,
                out_n_path,
                out_conv_rows,
                0,
                sl.gdn_states.len,
            );
        }

        // 2. Full-Attention KV + kraw dynamic path gather (10 layers).
        //    Allocated FIRST at `post_stage_off` so `post_kraw_off` keeps `kraw_list` live across
        //    Wave 3's `sc_cur.rewind(post_kraw_off)` when QSA pool+tail is deferred into Wave 3b.
        var full_layers: [128]*const model_weights.FullAttnTensorBlock = undefined;
        var kraw_list: [128]qs.Tensor = undefined;
        const hkv: i32 = @intCast(self.cfg.num_key_value_heads);
        const hd: i32 = @intCast(self.cfg.head_dim);
        var n_full: usize = 0;
        for (self.weights.layers) |*lw| {
            if (lw.attn != .full) continue;
            full_layers[n_full] = &lw.attn.full;
            const ck = try forward_dataflow.viewAs(vc.attn_cand_k[n_full], &.{ 1, hkv, active_i, hd }, .bfloat16);
            const cv = try forward_dataflow.viewAs(vc.attn_cand_v[n_full], &.{ 1, hkv, active_i, hd }, .bfloat16);
            const kraw_all = try forward_dataflow.viewAs(vc.attn_cand_kraw[n_full], &.{ active_i, @intCast(qsa_hd) }, .bfloat16);
            const kraw_contig = try sc_cur.allocTensor(&.{ active_i, @intCast(qsa_hd) }, .bfloat16);
            _ = try qwen4_model.dispatch.encodeKvPathGatherAppendDyn(dev, pcache, enc, .{
                .cand_k = ck,
                .cand_v = cv,
                .cand_kraw = kraw_all,
                .path = out_path,
                .n_path = out_n_path,
                .kv_k_dst = sl.kv_k_caches[n_full],
                .kv_v_dst = sl.kv_v_caches[n_full],
                .kraw_dst = kraw_contig,
                .max_k_commit = m_verify,
                .hkv = @intCast(hkv),
                .hd = @intCast(hd),
                .qsa_hd = qsa_hd,
                .active_len = m_verify,
                .ctx_win = @intCast(sl.kv_k_caches[n_full].shape[2]),
                .base_pos = base_pos,
            });
            kraw_list[n_full] = kraw_contig;
            n_full += 1;
        }
        const post_kraw_off = sc_cur.offset;

        // 3. PLE rolling conv state gather (Layer 1).
        var ple_conv_committed = false;
        if (sl.activePleConvState()) |pcs| {
            if (vc.ple_conv_cat) |pcat| {
                const state_len: usize = @intCast(pcs.shape[1]);
                const c_tot: usize = @intCast(pcs.shape[2]);
                const pcat_2d = try forward_dataflow.viewAs(pcat, &.{ @intCast(state_len + m_verify), @intCast(c_tot) }, .bfloat16);
                const pcs_2d = try forward_dataflow.viewAs(pcs, &.{ @intCast(state_len), @intCast(c_tot) }, .bfloat16);
                _ = try qwen4_model.dispatch.encodeRowGatherBf16(dev, pcache, enc, .{
                    .src = pcat_2d,
                    .row_idx = out_ple_rows,
                    .dst = pcs_2d,
                    .src_rows = @intCast(state_len + m_verify),
                    .n_rows = @intCast(state_len),
                    .width = @intCast(c_tot),
                    .device_written_idx = true,
                });
                ple_conv_committed = true;
            }
        }

        // 4. DFlash2 target-layer taps gather (5 target layers, padded to `active_len` valid rows).
        var df2_taps_gathered: [spec_decode.MAX_DFLASH2_TAPS]qs.Tensor = undefined;
        const h_dim: i32 = @intCast(dw.config.hidden_size);
        for (0..dw.config.num_target_layers) |ti| {
            const g_tap = try sc_cur.allocTensor(&.{ active_i, h_dim }, .bfloat16);
            const src_2d = try forward_dataflow.viewAs(vc.dflash2_taps[ti], &.{ active_i, h_dim }, .bfloat16);
            _ = try qwen4_model.dispatch.encodeRowGatherBf16(dev, pcache, enc, .{
                .src = src_2d,
                .row_idx = out_path,
                .dst = g_tap,
                .src_rows = m_verify,
                .n_rows = m_verify,
                .width = @intCast(h_dim),
                .device_written_idx = true,
            });
            df2_taps_gathered[ti] = g_tap;
        }

        enc.memoryBarrierBuffers();

        // ── Wave 2: DFlash2 circular ring append (+ inline QSA pool+tail only when !fuse_next_draft) ──
        if (!fuse_next_draft) {
            for (0..n_full) |idx_f| {
                _ = try fc_dispatch.encodeQsaPoolKPrepWithTailDyn(dev, fc_cache, enc, .{
                    .raw_tail = sl.qsa_k_raw_tails[idx_f],
                    .k_raw = kraw_list[idx_f],
                    .norm_w = full_layers[idx_f].idx_k_norm,
                    .n_path = out_n_path,
                    .k_pool = sl.qsa_k_pools[idx_f],
                    .t_len = sl.qsa_k_tail_lens[idx_f],
                    .active_len = m_verify,
                    .ratio = ratio,
                    .nb_cached = sl.qsa_nb_cached[idx_f],
                    .pool_cap = @intCast(sl.qsa_k_pools[idx_f].shape[0]),
                    .rope_dims = qsa_rope_dim,
                    .pos_base = 0,
                    .eps = self.cfg.rms_norm_eps,
                    .rope_theta = self.cfg.rope_theta,
                });
            }
        }
        const df2_append_plan = try drafter_dflash2.encodeAppendContext(
            dev,
            fc_cache,
            enc,
            &sc_cur,
            out_df2_pos,
            dw,
            ds,
            df2_taps_gathered[0..dw.config.num_target_layers],
            m_verify,
        );

        // ── Wave 3: Optional fused Round `N+1` DFlash2 selector draft (100% read-only on slot) ──
        const sel_cfg = self.dflash2SelectorConfig();
        if (fuse_next_draft) {
            // `encodeAppendContext` already ends with `enc.memoryBarrierBuffers()` whenever it
            // appends >= 1 row; avoid emitting a duplicate back-to-back barrier.
            if (df2_append_plan.first_len + df2_append_plan.wrap_len == 0) {
                enc.memoryBarrierBuffers();
            }
            sc_cur.rewind(post_kraw_off);
            const draft_attn_plan: drafter_dflash2.DraftAttnPlan = .{
                .meta = .{ 0, 0, @intCast(@max(ds.ring_cap, 1)), 32, @intCast(dw.config.sliding_window) },
                .splits = max_splits,
                .eff_ctx_len = 1,
            };
            const gdn_splits = gdnReplayWaveSplits(sl.gdn_states.len);
            const Deferred1SyncCommitCtx = struct {
                dev: qs.Device,
                pcache: *qs.PipelineCache,
                fc_cache: fc_dispatch.FcCache,
                sl: *const forward_dataflow.SlotDataflowState,
                vc: *const spec_decode.VerifyCaptureState,
                gdn_alt: []const quickweights.GdnStateDvDk,
                conv_alt: []const qs.Tensor,
                full_layers: []const *const model_weights.FullAttnTensorBlock,
                kraw_list: []const qs.Tensor,
                active_i: i32,
                m_verify: u32,
                ratio: u32,
                qsa_rope_dim: u32,
                eps: f32,
                rope_theta: f32,
                out_path: qs.Tensor,
                out_n_path: qs.Tensor,
                out_conv_rows: qs.Tensor,
                s1: usize,
                s2: usize,

                fn onPass1(raw_ctx: *anyopaque, e: *qs.Encoder) forward_dataflow.DataflowError!void {
                    const c: *@This() = @ptrCast(@alignCast(raw_ctx));
                    for (0..c.full_layers.len) |idx_f| {
                        _ = try fc_dispatch.encodeQsaPoolKPrepWithTailDyn(c.dev, c.fc_cache, e, .{
                            .raw_tail = c.sl.qsa_k_raw_tails[idx_f],
                            .k_raw = c.kraw_list[idx_f],
                            .norm_w = c.full_layers[idx_f].idx_k_norm,
                            .n_path = c.out_n_path,
                            .k_pool = c.sl.qsa_k_pools[idx_f],
                            .t_len = c.sl.qsa_k_tail_lens[idx_f],
                            .active_len = c.m_verify,
                            .ratio = c.ratio,
                            .nb_cached = c.sl.qsa_nb_cached[idx_f],
                            .pool_cap = @intCast(c.sl.qsa_k_pools[idx_f].shape[0]),
                            .rope_dims = c.qsa_rope_dim,
                            .pos_base = 0,
                            .eps = c.eps,
                            .rope_theta = c.rope_theta,
                        });
                    }
                    try encodeGdnDecodeReplayRange(c.dev, c.pcache, e, c.sl, c.vc, c.gdn_alt, c.conv_alt, c.active_i, c.out_path, c.out_n_path, c.out_conv_rows, 0, c.s1);
                }

                fn onPass2(raw_ctx: *anyopaque, e: *qs.Encoder) forward_dataflow.DataflowError!void {
                    const c: *@This() = @ptrCast(@alignCast(raw_ctx));
                    try encodeGdnDecodeReplayRange(c.dev, c.pcache, e, c.sl, c.vc, c.gdn_alt, c.conv_alt, c.active_i, c.out_path, c.out_n_path, c.out_conv_rows, c.s1, c.s2);
                }

                fn onEdges(raw_ctx: *anyopaque, e: *qs.Encoder) forward_dataflow.DataflowError!void {
                    const c: *@This() = @ptrCast(@alignCast(raw_ctx));
                    try encodeGdnDecodeReplayRange(c.dev, c.pcache, e, c.sl, c.vc, c.gdn_alt, c.conv_alt, c.active_i, c.out_path, c.out_n_path, c.out_conv_rows, c.s2, c.sl.gdn_states.len);
                }
            };
            var defer_ctx: Deferred1SyncCommitCtx = .{
                .dev = dev,
                .pcache = pcache,
                .fc_cache = fc_cache,
                .sl = sl,
                .vc = vc,
                .gdn_alt = gdn_alt,
                .conv_alt = conv_alt,
                .full_layers = full_layers[0..n_full],
                .kraw_list = kraw_list[0..n_full],
                .active_i = active_i,
                .m_verify = m_verify,
                .ratio = ratio,
                .qsa_rope_dim = qsa_rope_dim,
                .eps = self.cfg.rms_norm_eps,
                .rope_theta = self.cfg.rope_theta,
                .out_path = out_path,
                .out_n_path = out_n_path,
                .out_conv_rows = out_conv_rows,
                .s1 = gdn_splits.s1,
                .s2 = gdn_splits.s2,
            };
            try drafter_dflash2.encodeDraftSelectorWithOverlap(
                dev,
                fc_cache,
                enc,
                &sc_cur,
                out_df2_q_pos,
                out_df2_attn_meta,
                draft_attn_plan,
                &self.weights,
                dw,
                self.cfg,
                ds,
                out_df2_draft_ids,
                q_len,
                out_cands_i32_opt.?,
                out_probs_f32_opt.?,
                draft_nonfinite_opt.?,
                sel_cfg,
                .{
                    .ctx = @ptrCast(&defer_ctx),
                    .during_pass1 = Deferred1SyncCommitCtx.onPass1,
                    .during_pass2 = Deferred1SyncCommitCtx.onPass2,
                    .during_edges = Deferred1SyncCommitCtx.onEdges,
                },
            );
        }

        if (sc_cur.high_water > scratch.offset) {
            scratch.offset = sc_cur.high_water;
            if (scratch.offset > scratch.high_water) {
                scratch.high_water = scratch.offset;
            }
        }

        const t_before_commit_ns = gpu_step.monotonicNowNs();
        const tm = try step.commitAndWait();
        const t_after_commit_ns = gpu_step.monotonicNowNs();

        // ── Post-Wait Host Finalization ──
        const meta_s = out_meta.hostSlice(u32).?;
        const verify_bad = (verify_nonfinite.hostSlice(u32).?[0] != 0) or (meta_s[7] != 0);
        if (verify_bad) {
            var empty_nb: [1]u32 = .{0};
            var empty_tl: [1]u32 = .{0};
            try finalizeCommitSlotCursors(
                sl,
                vc,
                null,
                ds,
                null,
                base_pos,
                0,
                0,
                empty_nb[0..0],
                empty_tl[0..0],
                false,
                ple_ngram,
                &.{},
                true,
            );
            return error.NonFiniteLogits;
        }

        const accepted = meta_s[0];
        const k_commit = meta_s[1];
        const bonus_token = meta_s[2];
        const stopped_on_eos = meta_s[3] != 0;
        const hit_think_end = meta_s[4];
        const emitted_len = meta_s[5];
        const terminal_node = meta_s[6];
        if (k_commit == 0 or k_commit > m_verify or accepted + 1 != k_commit or emitted_len == 0 or emitted_len > m_verify or terminal_node >= m_verify) {
            return error.InvalidAcceptedCount;
        }

        var res: VerifyCommitAndDraftTreeResult = .{
            .accepted = accepted,
            .k_commit = k_commit,
            .bonus_token = bonus_token,
            .stopped_on_eos = stopped_on_eos,
            .hit_think_end = hit_think_end,
            .emitted_len = emitted_len,
            .terminal_node = terminal_node,
        };
        try gpu_token_ids.read(verify_argmax_gpu.hostSlice(i32).?[0..m_verify], self.cfg.vocab_size, res.verify_argmax[0..m_verify]);
        const path_s = out_path.hostSlice(i32).?;
        for (0..k_commit) |pi| {
            const node_i = path_s[pi];
            if (node_i < 0 or @as(u32, @intCast(node_i)) >= m_verify) return error.InvalidAcceptedCount;
            const node_u: u32 = @intCast(node_i);
            res.accepted_path[pi] = node_u;
            res.committed_tokens[pi] = tree.tokens[node_u];
        }
        for (0..emitted_len) |ei| {
            res.emitted[ei] = meta_s[8 + ei];
        }

        var pending_nb: [128]u32 = @splat(0);
        var pending_tl: [128]u32 = @splat(0);
        for (0..n_full) |idx_f| {
            const cat_len = sl.qsa_k_tail_lens[idx_f] + k_commit;
            const n_new = cat_len / ratio;
            const rem = cat_len % ratio;
            const pool_cap: u32 = @intCast(sl.qsa_k_pools[idx_f].shape[0]);
            const n_new_clamped: u32 = if (sl.qsa_nb_cached[idx_f] < pool_cap) @min(n_new, pool_cap - sl.qsa_nb_cached[idx_f]) else 0;
            pending_nb[idx_f] = sl.qsa_nb_cached[idx_f] + n_new_clamped;
            pending_tl[idx_f] = rem;
        }
        const df2_commit_plan = try ds.planAppend(k_commit);
        try finalizeCommitSlotCursors(
            sl,
            vc,
            null,
            ds,
            df2_commit_plan,
            base_pos,
            k_commit,
            n_full,
            pending_nb[0..n_full],
            pending_tl[0..n_full],
            ple_conv_committed,
            ple_ngram,
            res.committed_tokens[0..k_commit],
            false,
        );

        // Expand Round `N+1` selector tree ONLY when Round `N` continues, GPU `attn_meta`/`q_pos`
        // matches host `planDraftAttn` on the committed slot (#274 B2), and Round `N+1`'s draft is
        // finite with valid candidate IDs. Round `N+1` draft failure NEVER fails Round `N` (#237 B1).
        if (fuse_next_draft and !stopped_on_eos and hit_think_end == 0) {
            const gpu_q_pos = out_df2_q_pos.hostSlice(i32).?[0];
            const gpu_attn_meta = out_df2_attn_meta.hostSlice(i32).?[0..5];
            const attn_meta_ok = if (drafter_dflash2.planDraftAttn(ds, ds.absLen(), q_len, dw.config.sliding_window)) |expected_attn|
                (gpu_q_pos == @as(i32, @intCast(ds.absLen())) and std.mem.eql(i32, gpu_attn_meta, &expected_attn.meta))
            else |_|
                false;
            const dnf_flag = draft_nonfinite_opt.?.hostSlice(u32).?[0];
            const cands_s = out_cands_i32_opt.?.hostSlice(i32).?;
            const cands_ok = attn_meta_ok and dnf_flag == 0 and blk_ck: {
                gpu_token_ids.check(cands_s, self.cfg.vocab_size) catch break :blk_ck false;
                break :blk_ck true;
            };
            if (cands_ok) {
                var eff_budget = sel_cfg.budget;
                eff_budget.max_nodes = @min(sel_cfg.budget.max_nodes, @as(u16, @intCast(max_draft_clamped + 1)));
                eff_budget.min_nodes = @min(sel_cfg.budget.min_nodes, eff_budget.max_nodes);
                res.next_tree = spec_tree.expandBestFirstTree(
                    bonus_token,
                    cands_s,
                    out_probs_f32_opt.?.hostSlice(f32).?,
                    @intCast(q_len - 1),
                    @intCast(k_sel),
                    eff_budget,
                    sel_cfg.calib,
                    end_tokens,
                );
                self.fused_commit_draft_rounds += 1;
            }
        }

        const rcpt: gpu_step.StepReceipt = .{
            .active_route = self.active_route,
            .command_buffers = step.total_cbs,
            .host_sync_drains = 0,
            .gpu_elapsed_ms = tm.elapsedMs(),
            .encode_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_before_commit_ns),
            .wall_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_after_commit_ns),
            .total_kernel_calls = telemetry.total(),
            .max_inflight = step.max_inflight,
            .cap_waits = step.cap_waits,
        };
        self.last_receipt = rcpt;
        self.logStepTiming("df2_1sync", m_verify, base_pos, true, rcpt, rt0);
        return res;
    }

    /// Fused 1-CommandBuffer 4-subsystem atomic commit PLUS Round `N+1` DFlash2 selector draft
    /// (`encodeDraftSelector`), eliminating the Commit->Draft CB boundary & GPU idle bubble on every
    /// continuing round (cutting 3 CBs/round -> 2 CBs/round on the 35B selector-tree hot path).
    pub const GroupCommitItem = struct {
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        accepted_path: []const u32,
    };

    const ResolvedDf2Block = struct {
        block_id: usize,
        place: u32,
        places: u32,
        ring_cap: u32,
        ds: *drafter_dflash2.DFlash2SlotState,
        k_rings_pool: []const qs.Tensor,
        v_rings_pool: []const qs.Tensor,
        is_block0: bool,
    };

    fn resolveDFlash2PoolBlock(self: *MetalExecutor, slot: u32) ?ResolvedDf2Block {
        if (self.dflash2_slots.len == 0) return null;
        if (self.dflash2_slots.len > 1) {
            if (slot >= self.dflash2_slots.len) return null;
            const ds = &self.dflash2_slots[slot];
            return .{
                .block_id = slot,
                .place = 0,
                .places = 1,
                .ring_cap = ds.ring_cap,
                .ds = ds,
                .k_rings_pool = ds.k_rings,
                .v_rings_pool = ds.v_rings,
                .is_block0 = true,
            };
        }
        if (slot == (self.df2_owner_slot orelse 0)) {
            const ds = &self.dflash2_slots[0];
            return .{
                .block_id = 0,
                .place = 0,
                .places = 1,
                .ring_cap = ds.ring_cap,
                .ds = ds,
                .k_rings_pool = ds.k_rings,
                .v_rings_pool = ds.v_rings,
                .is_block0 = true,
            };
        }
        const reg = &(self.pool_registry orelse return null);
        const c = reg.coordForHandle(slot) orelse return null;
        if (c.block_idx == 0 or c.block_idx > self.extra_blocks.len) return null;
        const blk = &(self.extra_blocks[c.block_idx - 1] orelse return null);
        if (c.place_idx >= blk.df2_slots.len) return null;
        return .{
            .block_id = c.block_idx,
            .place = c.place_idx,
            .places = blk.places_cap,
            .ring_cap = blk.df2_slots[c.place_idx].ring_cap,
            .ds = &blk.df2_slots[c.place_idx],
            .k_rings_pool = blk.df2_k_ring_pools,
            .v_rings_pool = blk.df2_v_ring_pools,
            .is_block0 = false,
        };
    }

    /// Host lists of a draft for several requests, with one entry for each. They are made before the step changes
    /// anything.
    const DraftLists = struct {
        per_request: PerRequest,
        /// The rings of the requests outside the pool blocks as pools with one place: keys, then values.
        single_rings: []qs.Tensor,

        const PerRequest = struct {
            /// The rings of the requests when the draft starts.
            rings: []drafter_dflash2.DFlash2SlotState,
            all_requests: []drafter_dflash2.PoolRequest,
            blocks: []ResolvedDf2Block,
            // One pool block after the other.
            requests: []drafter_dflash2.PoolRequest,
            metas: []turbonax_dflash2.AttnPoolReqMeta,
            groups: []drafter_dflash2.AttnPoolBlockGroup,
        };

        fn init(work: Allocator, requests: usize, layers: usize) error{OutOfMemory}!DraftLists {
            return .{
                .per_request = try step_lists.alloc(PerRequest, work, requests),
                .single_rings = try work.alloc(qs.Tensor, 2 * layers * requests),
            };
        }
    };

    const StagedBatchDraft = struct {
        all_requests: []const drafter_dflash2.PoolRequest,
        groups: []const drafter_dflash2.AttnPoolBlockGroup,
        plan: drafter_dflash2.DraftBatchPlan,
        draft_ids_gpu: qs.Tensor,
        pos_arr_gpu: qs.Tensor,
        row_pos_gpu: qs.Tensor,
        attn_ml_preinit: ?qs.Tensor,
        nonfinite_flag: qs.Tensor,
        /// The requests that draw their drafts with a temperature.
        sampled: ?drafter_dflash2.SampledDrafts,
    };

    pub const DraftDraw = drafter_dflash2.DraftDraw;
    pub const DraftProbs = drafter_dflash2.DraftProbs;

    /// Whether requests with a temperature can draft in a group.
    pub fn supportsSampledGroupDrafts(self: *const MetalExecutor) bool {
        const dw = if (self.dflash2) |*d| d else return false;
        return drafter_dflash2.supportsSampledDrafts(&self.weights, dw);
    }

    /// `draws` is empty (each draft is the best token) or has one entry for each request. `probs_room`: how many requests
    /// the caller can take the probabilities of. Without them nobody could check drawn drafts.
    fn checkDraws(self: *const MetalExecutor, draws: []const DraftDraw, requests: usize, probs_room: usize) ExecutorError!void {
        if (draws.len == 0) return;
        if (draws.len != requests) return error.InvalidShape;
        for (draws) |d| {
            if (!d.isSampled()) continue;
            if (!self.supportsSampledGroupDrafts()) return error.VerifyUnsupported;
            if (probs_room < requests) return error.InvalidShape;
        }
    }

    /// Host lists of the commits of several requests, with one entry for each. As `DraftLists`.
    const CommitLists = struct {
        stages: []Stage,
        pools: []forward_dataflow.QsaLayerPools,
        // One pool block after the other.
        qsa_requests: []turbonax_qsa.many_requests.Request,
        qsa_groups: []QsaGroup,
        /// The commits that append to the drafter's rings: their index in `stages`.
        append_of: []usize,
        append_items: []drafter_dflash2.AppendBatchItem,
        append_plans: []drafter_dflash2.DFlash2SlotState.RingWritePlan,

        const Stage = struct {
            sl: *forward_dataflow.SlotDataflowState,
            vc: *spec_decode.VerifyCaptureState,
            gdn_alt: []const quickweights.GdnStateDvDk,
            conv_alt: []const qs.Tensor,
            k_commit: u32,
            base_pos: u32,
            active_len: u32,
            need_gdn_replay: bool,
            need_path_gather: bool,
            path_t_opt: ?qs.Tensor = null,
            n_path_t_opt: ?qs.Tensor = null,
            conv_rows_t_opt: ?qs.Tensor = null,
            df2_pos_opt: ?qs.Tensor = null,
            df2_plan_opt: ?drafter_dflash2.DFlash2SlotState.RingWritePlan = null,
            pending_nb: [128]u32 = @splat(0),
            pending_tl: [128]u32 = @splat(0),
            qsa_tlen: [128]u32 = @splat(0),
            qsa_nnew: [128]u32 = @splat(0),
            qsa_rem: [128]u32 = @splat(0),
            kraw_list: [128]qs.Tensor = undefined,
            ple_conv_committed: bool = false,
            any_qsa_new: bool = false,
            any_qsa_rem: bool = false,
        };

        /// The commits of one pool block in one QSA launch for each layer.
        const QsaGroup = struct {
            first_sl: *forward_dataflow.SlotDataflowState,
            requests: []const turbonax_qsa.many_requests.Request,
            table_gpu: qs.Tensor,
            acc_gpu: qs.Tensor,
        };

        /// Groups the staged `commits` by pool block. All of them hold rows of the same check step, and `path` has one
        /// entry for each row of it.
        fn stageQsaGroups(self: CommitLists, scratch: *qs.Arena, commits: []const GroupCommitItem, path: []i32) ExecutorError![]const QsaGroup {
            for (self.stages, self.pools) |*st, *p| p.* = try .of(st.sl, 0);
            var n_groups: usize = 0;
            var n: usize = 0;
            for (self.pools, 0..) |own, ci| {
                if (!forward_dataflow.QsaLayerPools.startsBlock(self.pools, ci)) continue;
                const from = n;
                for (self.pools[ci..], self.stages[ci..], commits[ci..]) |p, *st, cm| {
                    if (p.block != own.block) continue;
                    const first = st.vc.qsa_group_rows.?.first;
                    // `r.rows` is the full active tree span (`active_len`), not `k_commit`:
                    // `tnx_requests::path_row` bounds `node < r.rows`, while `acc_gpu` carries `k_commit`.
                    self.qsa_requests[n] = .{ .place = p.place, .row0 = first, .rows = st.active_len, .pos = st.base_pos };
                    for (cm.accepted_path[0..st.k_commit], path[first..][0..st.k_commit]) |node, *to| to.* = @intCast(node);
                    n += 1;
                }
                const requests = self.qsa_requests[from..n];
                const group: QsaGroup = .{
                    .first_sl = self.stages[ci].sl,
                    .requests = requests,
                    .table_gpu = try scratch.allocTensor(&.{ @intCast(requests.len), 4 }, .uint32),
                    .acc_gpu = try scratch.allocTensor(&.{@intCast(requests.len)}, .int32),
                };
                const acc_slice = group.acc_gpu.hostSlice(i32).?[0..requests.len];
                var gi: usize = 0;
                for (self.pools[ci..], self.stages[ci..]) |p, *st| {
                    if (p.block != own.block) continue;
                    acc_slice[gi] = @intCast(st.k_commit);
                    gi += 1;
                }
                self.qsa_groups[n_groups] = group;
                n_groups += 1;
            }
            return self.qsa_groups[0..n_groups];
        }
    };

    const SharedQsaCommitRefusal = enum {
        disabled,
        missing_group_rows,
        step_rows_mismatch,
        invalid_active_len,
        row_span_oob,
        pool_state_mismatch,
        pool_places_oob,
        duplicate_place,
        block_rows_unordered,
    };

    const SharedQsaCommitCheck = union(enum) {
        ok: u32,
        refused: SharedQsaCommitRefusal,
    };

    /// Pure check matching `turbonax_qsa.many_requests` (`request_table.check` per pool block) against the full
    /// `active_len` span so non-linear accepted paths stay valid and per-block row ordering is preserved.
    fn checkSharedQsaCommit(
        slots: []const *const forward_dataflow.SlotDataflowState,
        commits: []const GroupCommitItem,
        n_full: usize,
        ratio: u32,
        qsa_rope_dim: u32,
    ) SharedQsaCommitCheck {
        const mr = turbonax_qsa.many_requests;
        if (commits.len == 0 or slots.len != commits.len or n_full == 0 or
            !forward_dataflow.canUseManyRequestsQsa(ratio, qsa_rope_dim))
        {
            return .{ .refused = .disabled };
        }
        var step_rows: u32 = 0;
        for (slots, commits, 0..) |sl, cm, ci| {
            const vc = if (sl.verify_capture) |*v| v else return .{ .refused = .missing_group_rows };
            const gr = vc.qsa_group_rows orelse return .{ .refused = .missing_group_rows };
            if (ci == 0) {
                step_rows = gr.step_rows;
            } else if (gr.step_rows != step_rows) {
                return .{ .refused = .step_rows_mismatch };
            }
            const k_commit: u32 = cm.accepted + 1;
            const active_len: u32 = vc.active_len;
            const base_pos: u32 = vc.active_kv_pos;
            if (active_len == 0 or active_len > mr.MAX_ROWS or k_commit > active_len) {
                return .{ .refused = .invalid_active_len };
            }
            if (gr.first > step_rows or active_len > step_rows - gr.first) {
                return .{ .refused = .row_span_oob };
            }
            if (sl.kv_k_caches.len < n_full or sl.qsa_k_pools.len < n_full or
                sl.qsa_nb_cached.len < n_full or sl.qsa_k_tail_lens.len < n_full or
                sl.qsa_k_raw_tails.len < n_full)
            {
                return .{ .refused = .pool_state_mismatch };
            }
            if (sl.qsa_pool) |pb| {
                if (pb.kv_k_pools.len < n_full or pb.kv_v_pools.len < n_full or
                    pb.qsa_k_pools.len < n_full or pb.qsa_k_raw_tails.len < n_full)
                {
                    return .{ .refused = .pool_state_mismatch };
                }
            }
            for (0..n_full) |fi| {
                const kv_cap_u: u32 = @intCast(sl.kv_k_caches[fi].shape[2]);
                const pool_cap_u: u32 = @intCast(sl.qsa_k_pools[fi].shape[0]);
                const cap_eff = @min(kv_cap_u, pool_cap_u *| ratio +| (ratio - 1));
                if (sl.qsa_nb_cached[fi] != base_pos / ratio or
                    sl.qsa_k_tail_lens[fi] != base_pos % ratio or
                    base_pos > cap_eff or
                    active_len > cap_eff - base_pos or
                    sl.qsa_k_raw_tails[fi].shape[0] < @as(i32, @intCast(ratio)))
                {
                    return .{ .refused = .pool_state_mismatch };
                }
            }
        }
        // Per-pool-block invariants (`places <= MAX_REQUESTS`, unique `place`, ascending non-overlapping
        // `[row0, row0 + active_len)` within each block).
        for (slots, 0..) |sl_i, ci| {
            const own = forward_dataflow.QsaLayerPools.of(sl_i, 0) catch return .{ .refused = .pool_state_mismatch };
            var seen_block = false;
            for (slots[0..ci]) |prev_sl| {
                const prev = forward_dataflow.QsaLayerPools.of(prev_sl, 0) catch return .{ .refused = .pool_state_mismatch };
                if (prev.block == own.block) {
                    seen_block = true;
                    break;
                }
            }
            if (seen_block) continue;
            const places_i32 = own.k.shape[0];
            if (places_i32 <= 0 or places_i32 > @as(i32, @intCast(mr.MAX_REQUESTS))) {
                return .{ .refused = .pool_places_oob };
            }
            const places: u32 = @intCast(places_i32);
            var used: std.StaticBitSet(mr.MAX_REQUESTS) = .empty;
            var rows_end: u32 = 0;
            for (slots[ci..]) |sl_j| {
                const p = forward_dataflow.QsaLayerPools.of(sl_j, 0) catch return .{ .refused = .pool_state_mismatch };
                if (p.block != own.block) continue;
                if (p.place >= places) return .{ .refused = .pool_places_oob };
                if (used.isSet(p.place)) return .{ .refused = .duplicate_place };
                used.set(p.place);
                const vc_j = &sl_j.verify_capture.?;
                const first_j = vc_j.qsa_group_rows.?.first;
                if (first_j < rows_end) return .{ .refused = .block_rows_unordered };
                rows_end = first_j + vc_j.active_len;
            }
        }
        return .{ .ok = step_rows };
    }

    /// Returns the shared check-step row count when all `commits` can use the pooled `#368` QSA commit launch,
    /// or `null` to fall back to per-slot commit.
    fn sharedQsaCommitStepRows(
        self: *MetalExecutor,
        commits: []const GroupCommitItem,
        n_full: usize,
        ratio: u32,
        qsa_rope_dim: u32,
    ) ExecutorError!?u32 {
        if (self.group_captures == null or commits.len == 0 or n_full == 0) return null;
        var slot_ptrs: [turbonax_qsa.many_requests.MAX_REQUESTS]*const forward_dataflow.SlotDataflowState = undefined;
        if (commits.len > slot_ptrs.len) {
            std.log.debug("qwen4: shared QSA commit fell back ({s})", .{@tagName(SharedQsaCommitRefusal.pool_places_oob)});
            return null;
        }
        for (commits, slot_ptrs[0..commits.len]) |cm, *dst| {
            dst.* = self.slotStatePtr(cm.slot) orelse return error.InvalidSlot;
        }
        switch (checkSharedQsaCommit(slot_ptrs[0..commits.len], commits, n_full, ratio, qsa_rope_dim)) {
            .ok => |step_rows| return step_rows,
            .refused => |reason| {
                if (reason != .disabled and reason != .missing_group_rows) {
                    std.log.debug("qwen4: shared QSA commit fell back ({s})", .{@tagName(reason)});
                }
                return null;
            },
        }
    }

    /// The requests of a fused step as they will be after its commits, with one entry for each.
    const PreviewLists = struct {
        states: []forward_dataflow.SlotDataflowState,
        ptrs: []*forward_dataflow.SlotDataflowState,
        qsa_nb: [][128]u32,
        qsa_tail: [][128]u32,
        /// The commit of the request in this step.
        commit_of: []?usize,
    };

    fn stageBatchDraftIntoScratch(
        self: *MetalExecutor,
        scratch: *qs.Arena,
        slots: []const u32,
        anchors: []const u32,
        draws: []const DraftDraw,
        lists: DraftLists,
        uniform_w: u32,
    ) ExecutorError!StagedBatchDraft {
        const dw = if (self.dflash2) |*d| d else return error.VerifyUnsupported;
        const cfg = &dw.config;
        const per = lists.per_request;
        if (slots.len < 2 or anchors.len != slots.len or per.rings.len != slots.len) return error.InvalidShape;
        if (uniform_w < 2 or uniform_w > drafter_dflash2.MAX_BLOCK_SIZE) return error.InvalidShape;
        if (slots.len * @as(usize, uniform_w) > self.draftStepRows()) return error.InvalidShape;
        const total_rows: u32 = @intCast(slots.len * @as(usize, uniform_w));
        const layers: usize = cfg.num_hidden_layers;

        for (slots, per.rings, per.all_requests, per.blocks, 0..) |slot, *ring, *request, *block, bi| {
            block.* = self.resolveDFlash2PoolBlock(slot) orelse return error.InvalidSlot;
            request.* = .{
                .place = @intCast(bi),
                .row0 = @intCast(bi * @as(usize, uniform_w)),
                .rows = uniform_w,
                .pos = ring.absLen(),
            };
        }

        const req_words: i32 = 4;
        const meta_words: i32 = @intCast(turbonax_dflash2.pool_dispatch.ATTN_META_WORDS);
        var n_groups: usize = 0;
        var n_requests: usize = 0;
        for (per.blocks, 0..) |own, bi| {
            const seen = for (per.blocks[0..bi]) |before| {
                if (before.block_id == own.block_id) break true;
            } else false;
            if (seen) continue;
            const from = n_requests;
            for (per.blocks[bi..], per.all_requests[bi..], per.rings[bi..]) |other, request, *ring| {
                if (other.block_id != own.block_id) continue;
                per.requests[n_requests] = .{ .place = other.place, .row0 = request.row0, .rows = uniform_w, .pos = request.pos };
                per.metas[n_requests] = drafter_dflash2.planAttnPoolReqMeta(ring, request.pos, cfg.sliding_window);
                n_requests += 1;
            }
            var k_rings = own.k_rings_pool[0..layers];
            var v_rings = own.v_rings_pool[0..layers];
            if (own.is_block0) {
                const shape = [_]i32{ 1, @intCast(cfg.num_key_value_heads), @intCast(own.ring_cap), @intCast(cfg.head_dim) };
                const single = lists.single_rings[2 * layers * n_groups ..][0 .. 2 * layers];
                for (k_rings, single[0..layers]) |from_ring, *view| view.* = try forward_dataflow.viewAs(from_ring, &shape, .bfloat16);
                for (v_rings, single[layers..]) |from_ring, *view| view.* = try forward_dataflow.viewAs(from_ring, &shape, .bfloat16);
                k_rings = single[0..layers];
                v_rings = single[layers..];
            }
            const count: i32 = @intCast(n_requests - from);
            per.groups[n_groups] = .{
                .places = own.places,
                .ring_cap = own.ring_cap,
                .k_rings = k_rings,
                .v_rings = v_rings,
                .requests = per.requests[from..n_requests],
                .attn_reqs = per.metas[from..n_requests],
                .req_table_gpu = try scratch.allocTensor(&.{ count, req_words }, .uint32),
                .attn_meta_gpu = try scratch.allocTensor(&.{ count, meta_words }, .int32),
            };
            n_groups += 1;
        }

        const plan = try drafter_dflash2.planDraftBatch(per.groups[0..n_groups], total_rows, uniform_w);

        const draft_ids_gpu = try scratch.allocTensor(&.{@intCast(total_rows)}, .int32);
        const dids = draft_ids_gpu.hostSlice(i32).?;
        for (anchors, 0..) |anch, bi| {
            const base = bi * @as(usize, uniform_w);
            dids[base] = @intCast(anch);
            for (1..uniform_w) |di| dids[base + di] = @intCast(cfg.mask_token_id);
        }
        const pos_arr_gpu = try scratch.allocTensor(&.{@intCast(total_rows)}, .int32);
        const row_pos_gpu = try scratch.allocTensor(&.{@intCast(total_rows)}, .uint32);
        const nonfinite_flag = try scratch.allocTensor(&.{1}, .uint32);
        nonfinite_flag.hostSlice(u32).?[0] = 0;

        const attn_ml_preinit: ?qs.Tensor = if (plan.mixed_block_splits) blk: {
            const ml = try scratch.allocTensor(&.{ @intCast(plan.max_splits), @intCast(total_rows * cfg.num_attention_heads), 2 }, .float32);
            try drafter_dflash2.initMixedBlockAttnMlHost(ml);
            break :blk ml;
        } else null;
        return .{
            .all_requests = per.all_requests,
            .groups = per.groups[0..n_groups],
            .plan = plan,
            .draft_ids_gpu = draft_ids_gpu,
            .pos_arr_gpu = pos_arr_gpu,
            .row_pos_gpu = row_pos_gpu,
            .attn_ml_preinit = attn_ml_preinit,
            .nonfinite_flag = nonfinite_flag,
            .sampled = try drafter_dflash2.SampledDrafts.stage(scratch, dw, anchors, draws, uniform_w),
        };
    }

    /// `draftGroup` with the best token for each draft.
    pub fn draftGroupGreedy(
        self: *MetalExecutor,
        slots: []const u32,
        anchors: []const u32,
        uniform_w: u32,
        out_drafts: [][spec_decode.MAX_DRAFT_TOKENS]u32,
        out_lens: []u32,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        return self.draftGroup(slots, anchors, &.{}, uniform_w, out_drafts, out_lens, &.{}, telemetry);
    }

    /// Batched DFlash2 draft across `B >= 2` slots in ONE CommandBuffer (`turbonax #380`),
    /// reading 5-layer DFlash2 + Q2/HINT8 LM-head weights ONCE instead of `B` times.
    /// `draws`: how each request picks its drafts (`checkDraws`). `out_probs` gets what drawn drafts were drawn from.
    pub fn draftGroup(
        self: *MetalExecutor,
        slots: []const u32,
        anchors: []const u32,
        draws: []const DraftDraw,
        uniform_w: u32,
        out_drafts: [][spec_decode.MAX_DRAFT_TOKENS]u32,
        out_lens: []u32,
        out_probs: []DraftProbs,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        _ = telemetry;
        try self.checkDraws(draws, slots.len, out_probs.len);
        const dw = if (self.dflash2) |*d| d else return error.VerifyUnsupported;
        const b_cnt = slots.len;
        if (out_drafts.len < b_cnt or out_lens.len < b_cnt) return error.InvalidShape;
        try self.requireGroupPlan(.{ .draft = .{ .slots = slots, .anchors = anchors, .rows = uniform_w } });
        const lists: DraftLists = try .init(self.group_memory.?.startWork(), b_cnt, dw.config.num_hidden_layers);
        self.discardPendingChunkPlePrefetch();
        self.discardPendingMtpLazyAll();
        self.discardPendingPlainGreedyAll();

        for (slots, lists.per_request.rings) |sl_idx, *ring| {
            try self.flushPendingDFlash2AppendSync(sl_idx);
            const ds = self.dflash2Slot(sl_idx) orelse return error.InvalidSlot;
            ring.* = ds.*;
        }

        const scratch = &self.scratch_arena;
        try scratch.reset();
        const staged = try self.stageBatchDraftIntoScratch(scratch, slots, anchors, draws, lists, uniform_w);

        var sc_cur = drafter_dflash2.ScratchCursor.fromArena(scratch).withFormTable(self.formTablePtr());
        var step = try gpu_step.StepScope.begin(&self.ctx, scratch);
        errdefer step.abort();
        try drafter_dflash2.encodeDraftBlockBatch(
            self.ctx.dev,
            self.fcCache(),
            &step.enc,
            &sc_cur,
            staged.all_requests,
            staged.groups,
            staged.plan,
            staged.pos_arr_gpu,
            staged.row_pos_gpu,
            staged.attn_ml_preinit,
            &self.weights,
            dw,
            self.cfg,
            staged.draft_ids_gpu,
            staged.nonfinite_flag,
            if (staged.sampled) |*s| s else null,
        );
        try self.sendGroupCall(.{ .draft = .{ .slots = slots, .anchors = anchors, .rows = uniform_w } });
        _ = try step.commitAndWait();

        const nf = staged.nonfinite_flag.hostSlice(u32).?[0];
        if (nf != 0) return error.NonFiniteLogits;
        const dids = staged.draft_ids_gpu.hostSlice(i32) orelse return error.InvalidShape;
        const n_draft: usize = @intCast(uniform_w - 1);
        for (0..b_cnt) |bi| {
            const base = bi * @as(usize, uniform_w);
            try gpu_token_ids.read(dids[base + 1 .. base + 1 + n_draft], self.cfg.vocab_size, out_drafts[bi][0..n_draft]);
            if (staged.sampled) |*s| try s.results.read(bi, out_drafts[bi][0..n_draft], &out_probs[bi]);
            out_lens[bi] = @intCast(n_draft);
        }
    }

    /// `commitAndDraftGroup` with the best token for each draft.
    pub fn commitAndDraftGroupGreedy(
        self: *MetalExecutor,
        commits: []const GroupCommitItem,
        draft_slots: []const u32,
        draft_anchors: []const u32,
        draft_uniform_w: u32,
        out_drafts: [][spec_decode.MAX_DRAFT_TOKENS]u32,
        out_lens: []u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        return self.commitAndDraftGroup(commits, draft_slots, draft_anchors, &.{}, draft_uniform_w, out_drafts, out_lens, &.{}, ple_ngram, telemetry);
    }

    /// Batched single-CB commit of `B >= 2` checked group slots PLUS optional batched Round `N+1`
    /// DFlash2 draft in ONE `StepScope` (1 CB, 1 `commitAndWait()`, 1x DFlash2+LM-head read).
    /// `draws` and `out_probs` are those of `draftGroup`.
    pub fn commitAndDraftGroup(
        self: *MetalExecutor,
        commits: []const GroupCommitItem,
        draft_slots: []const u32,
        draft_anchors: []const u32,
        draws: []const DraftDraw,
        draft_uniform_w: u32,
        out_drafts: [][spec_decode.MAX_DRAFT_TOKENS]u32,
        out_lens: []u32,
        out_probs: []DraftProbs,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        _ = telemetry;
        try self.requireGroupPlan(.{ .commit = commits });
        var do_draft = draft_slots.len >= 2 and draft_uniform_w >= 2;
        if (do_draft) {
            try self.checkDraws(draws, draft_slots.len, out_probs.len);
            if (out_drafts.len < draft_slots.len or out_lens.len < draft_slots.len) return error.InvalidShape;
            @memset(out_lens[0..draft_slots.len], 0);
            if (out_probs.len >= draft_slots.len) @memset(out_probs[0..draft_slots.len], .{});
            // The drafts are for the next round. If they are not possible, the commits still are.
            if (self.requireGroupPlan(.{ .draft = .{ .slots = draft_slots, .anchors = draft_anchors, .rows = draft_uniform_w } })) |_| {} else |err| {
                std.log.warn("qwen4: {d} requests commit without drafts for their next round: {s}", .{ commits.len, @errorName(err) });
                do_draft = false;
            }
        }
        const work = self.group_memory.?.startWork();
        const lists = try step_lists.alloc(CommitLists, work, commits.len);
        const draft_lists: ?DraftLists = if (do_draft) try .init(work, draft_slots.len, self.dflash2.?.config.num_hidden_layers) else null;

        for (commits) |cm| self.discardPendingMtpLazyForSlot(cm.slot);
        if (self.dflash2 != null) {
            for (commits) |cm| try self.flushPendingDFlash2AppendSync(cm.slot);
            if (do_draft) {
                for (draft_slots) |sl_idx| try self.flushPendingDFlash2AppendSync(sl_idx);
            }
        }

        const dev = self.ctx.dev;
        const pcache = &self.ctx.pipelines;
        const fc_cache = self.fcCache();
        const scratch = &self.scratch_arena;
        try scratch.reset();

        const ratio: u32 = @max(self.cfg.qsa.compress_ratio, 1);
        const qsa_hd: u32 = @max(self.cfg.qsa.head_dim, 128);
        const qsa_rope_dim: u32 = @min(self.cfg.rotaryDims(), qsa_hd);
        const hkv: i32 = @intCast(self.cfg.num_key_value_heads);
        const hd: i32 = @intCast(self.cfg.head_dim);

        var full_layers: [128]*const model_weights.FullAttnTensorBlock = undefined;
        var n_full: usize = 0;
        for (self.weights.layers) |*lw| {
            if (lw.attn != .full) continue;
            full_layers[n_full] = &lw.attn.full;
            n_full += 1;
        }

        const qsa_shared_step_rows_opt = try self.sharedQsaCommitStepRows(commits, n_full, ratio, qsa_rope_dim);
        const use_shared_qsa_commit = qsa_shared_step_rows_opt != null;
        const qsa_shared_step_rows: u32 = qsa_shared_step_rows_opt orelse 0;

        var any_wave1_kraw = false;
        var qsa_path_gpu: ?qs.Tensor = null;
        if (use_shared_qsa_commit) {
            const p = try scratch.allocTensor(&.{@intCast(qsa_shared_step_rows)}, .int32);
            @memset(p.hostSlice(i32).?, 0);
            qsa_path_gpu = p;
        }
        for (commits, lists.stages) |cm, *stage| {
            const sl = self.slotStatePtr(cm.slot) orelse return error.InvalidSlot;
            const vc = &sl.verify_capture.?;
            if (!use_shared_qsa_commit) try self.takeQsaRows(vc);
            const k_commit: u32 = cm.accepted + 1;
            const base_pos: u32 = vc.active_kv_pos;
            const active_len: u32 = vc.active_len;
            const gdn_alt = sl.gdn_states_alt orelse return error.NoActiveVerifyCapture;
            const conv_alt = sl.gdn_conv_states_alt orelse return error.NoActiveVerifyCapture;
            const need_gdn_replay = !vc.gdn_in_rounds and (!vc.gdn_full_accept_valid or k_commit < active_len);
            const need_path_gather = !use_shared_qsa_commit and k_commit < active_len;

            var st: CommitLists.Stage = .{
                .sl = sl,
                .vc = vc,
                .gdn_alt = gdn_alt,
                .conv_alt = conv_alt,
                .k_commit = k_commit,
                .base_pos = base_pos,
                .active_len = active_len,
                .need_gdn_replay = need_gdn_replay,
                .need_path_gather = need_path_gather,
            };
            if (need_gdn_replay or need_path_gather) {
                const path_t = try scratch.allocTensor(&.{@intCast(k_commit)}, .int32);
                const ps = path_t.hostSlice(i32).?;
                for (0..k_commit) |pi| ps[pi] = @intCast(cm.accepted_path[pi]);
                st.path_t_opt = path_t;
            }
            if (need_gdn_replay) {
                const n_path_t = try scratch.allocTensor(&.{1}, .int32);
                n_path_t.hostSlice(i32).?[0] = @intCast(k_commit);
                const conv_rows_t = try scratch.allocTensor(&.{3}, .int32);
                const crs = conv_rows_t.hostSlice(i32).?;
                for (0..3) |ri| {
                    const idx = k_commit + @as(u32, @intCast(ri));
                    crs[ri] = if (idx < 3) @intCast(idx) else @intCast(3 + cm.accepted_path[idx - 3]);
                }
                st.n_path_t_opt = n_path_t;
                st.conv_rows_t_opt = conv_rows_t;
            }
            if (self.dflash2 != null and self.dflash2Slot(cm.slot) != null and vc.dflash2_num_taps > 0) {
                const ds = self.dflash2Slot(cm.slot).?;
                const plan = try ds.planAppend(k_commit);
                st.df2_plan_opt = plan;
                const keep_in: u32 = plan.first_len + plan.wrap_len;
                const drop_in: u32 = k_commit - keep_in;
                const p = try scratch.allocTensor(&.{2}, .int32);
                const ps = p.hostSlice(i32).?;
                ps[0] = @intCast(base_pos + drop_in);
                ps[1] = @intCast(keep_in);
                st.df2_pos_opt = p;
            }
            for (0..n_full) |fi| {
                const t_len = sl.qsa_k_tail_lens[fi];
                const cat_len = t_len + k_commit;
                const n_new = cat_len / ratio;
                const rem = cat_len % ratio;
                const pool_cap: u32 = @intCast(sl.qsa_k_pools[fi].shape[0]);
                const n_new_clamped: u32 = if (sl.qsa_nb_cached[fi] < pool_cap) @min(n_new, pool_cap - sl.qsa_nb_cached[fi]) else 0;
                st.qsa_tlen[fi] = t_len;
                st.qsa_nnew[fi] = n_new_clamped;
                st.qsa_rem[fi] = rem;
                st.pending_nb[fi] = sl.qsa_nb_cached[fi] + n_new_clamped;
                st.pending_tl[fi] = rem;
                if (n_new_clamped > 0) st.any_qsa_new = true;
                if (rem > 0) st.any_qsa_rem = true;
            }
            stage.* = st;
        }
        const qsa_groups: []const CommitLists.QsaGroup = if (qsa_path_gpu) |p| try lists.stageQsaGroups(scratch, commits, p.hostSlice(i32).?) else &.{};

        // Pre-stage next-round batched draft against post-commit preview `DFlash2SlotState`s.
        const staged_draft_opt: ?StagedBatchDraft = if (draft_lists) |dl| blk: {
            for (draft_slots, dl.per_request.rings) |sl_idx, *ring| {
                const ds = self.dflash2Slot(sl_idx) orelse return error.InvalidSlot;
                ring.* = ds.*;
                for (commits, lists.stages) |cm, *st| {
                    if (cm.slot == sl_idx) {
                        if (st.df2_plan_opt) |pl| ring.commitAppendPlan(pl);
                        break;
                    }
                }
            }
            break :blk try self.stageBatchDraftIntoScratch(scratch, draft_slots, draft_anchors, draws, dl, draft_uniform_w);
        } else null;

        var sc_cur = drafter_dflash2.ScratchCursor.fromArena(scratch).withFormTable(self.formTablePtr());
        var step = try gpu_step.StepScope.begin(&self.ctx, scratch);
        errdefer step.abort();
        const enc = &step.enc;

        // ── Wave 1: Concurrent GDN replay + KV/QSA commit + PLE conv across ALL checked slots ──
        if (use_shared_qsa_commit) {
            const gc = self.group_captures.?;
            for (0..n_full) |fi| {
                const layer_rows = try gc.qsa_rows.layer(fi, @intCast(qsa_shared_step_rows));
                for (qsa_groups) |cg| {
                    const pools = try forward_dataflow.QsaLayerPools.of(cg.first_sl, fi);
                    try fc_dispatch.encodeQsaCommitRequests(dev, fc_cache, enc, .{
                        .requests = cg.requests,
                        .table = cg.table_gpu,
                        .acc_lens = cg.acc_gpu,
                        .path = qsa_path_gpu.?,
                        .k_new = layer_rows.k_new,
                        .v_new = layer_rows.v_new,
                        .k_raw = layer_rows.k_raw,
                        .norm_w = full_layers[fi].idx_k_norm,
                        .k_pool = pools.k,
                        .v_pool = pools.v,
                        .idx_pool = pools.idx,
                        .raw_tail = pools.tail,
                        .eps = self.cfg.rms_norm_eps,
                        .rope_theta = self.cfg.rope_theta,
                    });
                }
            }
        }
        for (lists.stages) |*st| {
            if (st.need_gdn_replay) {
                try encodeGdnDecodeReplayRange(
                    dev,
                    pcache,
                    enc,
                    st.sl,
                    st.vc,
                    st.gdn_alt,
                    st.conv_alt,
                    @intCast(st.active_len),
                    st.path_t_opt.?,
                    st.n_path_t_opt.?,
                    st.conv_rows_t_opt.?,
                    0,
                    st.sl.gdn_states.len,
                );
            }
            if (!use_shared_qsa_commit) {
                const active_i: i32 = @intCast(st.active_len);
                const k_i: i32 = @intCast(st.k_commit);
                for (0..n_full) |fi| {
                    var ck = try qs.Tensor.initContiguous(st.vc.attn_cand_k[fi].mtlBuf(), st.vc.attn_cand_k[fi].byteOffset(), st.vc.attn_cand_k[fi].hostPtr(), &.{ 1, hkv, active_i, hd }, .bfloat16);
                    ck.owner = st.vc.attn_cand_k[fi].owner;
                    var cv = try qs.Tensor.initContiguous(st.vc.attn_cand_v[fi].mtlBuf(), st.vc.attn_cand_v[fi].byteOffset(), st.vc.attn_cand_v[fi].hostPtr(), &.{ 1, hkv, active_i, hd }, .bfloat16);
                    cv.owner = st.vc.attn_cand_v[fi].owner;
                    if (st.need_path_gather) {
                        var kraw_all = try qs.Tensor.initContiguous(st.vc.attn_cand_kraw[fi].mtlBuf(), st.vc.attn_cand_kraw[fi].byteOffset(), st.vc.attn_cand_kraw[fi].hostPtr(), &.{ active_i, @intCast(qsa_hd) }, .bfloat16);
                        kraw_all.owner = st.vc.attn_cand_kraw[fi].owner;
                        const kraw_contig = try sc_cur.allocTensor(&.{ k_i, @intCast(qsa_hd) }, .bfloat16);
                        _ = try qwen4_model.dispatch.encodeKvPathGatherAppend(dev, pcache, enc, .{
                            .cand_k = ck,
                            .cand_v = cv,
                            .cand_kraw = kraw_all,
                            .path = st.path_t_opt.?,
                            .kv_k_dst = st.sl.kv_k_caches[fi],
                            .kv_v_dst = st.sl.kv_v_caches[fi],
                            .kraw_dst = kraw_contig,
                            .k_commit = st.k_commit,
                            .hkv = @intCast(hkv),
                            .hd = @intCast(hd),
                            .qsa_hd = qsa_hd,
                            .active_len = st.active_len,
                            .ctx_win = @intCast(st.sl.kv_k_caches[fi].shape[2]),
                            .base_pos = st.base_pos,
                        });
                        st.kraw_list[fi] = kraw_contig;
                        any_wave1_kraw = true;
                    } else {
                        try qs_ops.ops.kvAppendPairBf16(dev, pcache, enc, ck, cv, st.sl.kv_k_caches[fi], st.sl.kv_v_caches[fi], st.base_pos);
                        var kraw_v = try qs.Tensor.initContiguous(st.vc.attn_cand_kraw[fi].mtlBuf(), st.vc.attn_cand_kraw[fi].byteOffset(), st.vc.attn_cand_kraw[fi].hostPtr(), &.{ k_i, @intCast(qsa_hd) }, .bfloat16);
                        kraw_v.owner = st.vc.attn_cand_kraw[fi].owner;
                        st.kraw_list[fi] = kraw_v;
                    }
                }
            }
            st.ple_conv_committed = try encodeCommitPleConvSeq(dev, pcache, enc, st.sl, st.vc, st.k_commit);
        }

        // ── Wave 2: Concurrent QSA pool+tail (when not shared) + 1x batched DFlash2 append ──
        if (any_wave1_kraw) enc.memoryBarrierBuffers();
        if (!use_shared_qsa_commit) {
            for (lists.stages) |*st| {
            if (!st.any_qsa_new and !st.any_qsa_rem) continue;
            if (canUseUnifiedQsaPoolTail(st.sl, st.qsa_tlen[0..n_full], st.qsa_nnew[0..n_full], n_full, st.k_commit, ratio)) {
                try self.encodeCommitQsaUnifiedPoolTailWave(
                    dev,
                    fc_cache,
                    enc,
                    st.sl,
                    st.kraw_list[0..n_full],
                    full_layers[0..n_full],
                    st.qsa_tlen[0..n_full],
                    st.qsa_nnew[0..n_full],
                    n_full,
                    st.k_commit,
                    qsa_hd,
                    ratio,
                    qsa_rope_dim,
                );
            } else {
                for (0..n_full) |fi| {
                    const t_len = st.qsa_tlen[fi];
                    const rem = st.qsa_rem[fi];
                    const cat_len = t_len + st.k_commit;
                    var qsa_cat = st.kraw_list[fi];
                    if (t_len > 0) {
                        var tail_src = try qs.Tensor.initContiguous(st.sl.qsa_k_raw_tails[fi].mtlBuf(), st.sl.qsa_k_raw_tails[fi].byteOffset(), st.sl.qsa_k_raw_tails[fi].hostPtr(), &.{ @intCast(t_len), @intCast(qsa_hd) }, .bfloat16);
                        tail_src.owner = st.sl.qsa_k_raw_tails[fi].owner;
                        const cat_buf = try sc_cur.allocTensor(&.{ @intCast(cat_len), @intCast(qsa_hd) }, .bfloat16);
                        try qs_ops.ops.concatAxis2(dev, pcache, enc, tail_src, st.kraw_list[fi], cat_buf, 1, t_len, st.k_commit, qsa_hd);
                        enc.memoryBarrierBuffers();
                        qsa_cat = cat_buf;
                    }
                    if (st.qsa_nnew[fi] > 0) {
                        _ = try qwen4_model.dispatch.encodeQsaPoolKPrep(dev, pcache, enc, .{
                            .k_cat = qsa_cat,
                            .norm_w = full_layers[fi].idx_k_norm,
                            .k_pool = st.sl.qsa_k_pools[fi],
                            .n_blocks = st.qsa_nnew[fi],
                            .ratio = ratio,
                            .nb_cached = st.sl.qsa_nb_cached[fi],
                            .rope_dims = qsa_rope_dim,
                            .pos_base = 0,
                            .eps = self.cfg.rms_norm_eps,
                            .rope_theta = self.cfg.rope_theta,
                        });
                    }
                    if (rem > 0) {
                        const rem_off_b: usize = @as(usize, (cat_len / ratio) * ratio) * @as(usize, qsa_hd) * 2;
                        const rem_src_raw = try qsa_cat.advanceBytes(rem_off_b);
                        var rem_src = try qs.Tensor.initContiguous(rem_src_raw.mtlBuf(), rem_src_raw.byteOffset(), rem_src_raw.hostPtr(), &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
                        rem_src.owner = rem_src_raw.owner;
                        var rem_dst = try qs.Tensor.initContiguous(st.sl.qsa_k_raw_tails[fi].mtlBuf(), st.sl.qsa_k_raw_tails[fi].byteOffset(), st.sl.qsa_k_raw_tails[fi].hostPtr(), &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
                        rem_dst.owner = st.sl.qsa_k_raw_tails[fi].owner;
                        try qs_ops.ops.copyStrided(dev, pcache, enc, rem_src, rem_dst);
                    }
                }
            }
            }
        }

        // Batched DFlash2 context append across ALL checked slots (1x fc + 5x kv_proj).
        if (self.dflash2) |*dw| {
            _ = try self.encodeCommitAppends(fc_cache, enc, &sc_cur, dw, commits, lists);
        }

        // ── Wave 3: Batched next-round DFlash2 greedy draft in the SAME CB ──
        if (staged_draft_opt) |staged_draft| {
            const dw = &self.dflash2.?;
            try drafter_dflash2.encodeDraftBlockBatch(
                dev,
                fc_cache,
                enc,
                &sc_cur,
                staged_draft.all_requests,
                staged_draft.groups,
                staged_draft.plan,
                staged_draft.pos_arr_gpu,
                staged_draft.row_pos_gpu,
                staged_draft.attn_ml_preinit,
                &self.weights,
                dw,
                self.cfg,
                staged_draft.draft_ids_gpu,
                staged_draft.nonfinite_flag,
                if (staged_draft.sampled) |*s| s else null,
            );
        }

        try self.sendGroupCall(.{ .commit = commits });
        _ = try step.commitAndWait();
        self.last_qsa_commit_requests_launches = @intCast(n_full * qsa_groups.len);

        // Finalize every committed slot's host cursors & return verify captures.
        // Round N+1 draft non-finiteness NEVER fails Round N's commit (`#237 B1`): clear `out_lens` instead.
        for (commits, lists.stages) |cm, *st| {
            try finalizeCommitSlotCursors(
                st.sl,
                st.vc,
                null,
                self.dflash2Slot(cm.slot),
                st.df2_plan_opt,
                st.base_pos,
                st.k_commit,
                n_full,
                st.pending_nb[0..n_full],
                st.pending_tl[0..n_full],
                st.ple_conv_committed,
                ple_ngram,
                cm.verified_tokens,
                false,
            );
            self.returnVerifyCapture(cm.slot);
        }

        if (staged_draft_opt) |staged_draft| {
            const nf = staged_draft.nonfinite_flag.hostSlice(u32).?[0];
            if (nf == 0) {
                if (staged_draft.draft_ids_gpu.hostSlice(i32)) |dids| {
                    const n_draft: usize = @intCast(draft_uniform_w - 1);
                    var all_ok = true;
                    for (0..draft_slots.len) |bi| {
                        const base = bi * @as(usize, draft_uniform_w);
                        gpu_token_ids.check(dids[base + 1 .. base + 1 + n_draft], self.cfg.vocab_size) catch {
                            all_ok = false;
                            break;
                        };
                    }
                    if (all_ok) {
                        for (0..draft_slots.len) |bi| {
                            const base = bi * @as(usize, draft_uniform_w);
                            gpu_token_ids.read(dids[base + 1 .. base + 1 + n_draft], self.cfg.vocab_size, out_drafts[bi][0..n_draft]) catch {
                                out_lens[bi] = 0;
                                continue;
                            };
                            if (staged_draft.sampled) |*s| s.results.read(bi, out_drafts[bi][0..n_draft], &out_probs[bi]) catch {
                                out_lens[bi] = 0;
                                continue;
                            };
                            out_lens[bi] = @intCast(n_draft);
                        }
                        self.fused_commit_draft_rounds += 1;
                    }
                }
            }
        }
    }

    /// Appends the rows of all staged `commits` to the rings of the drafter. False: none of them has rings.
    fn encodeCommitAppends(
        self: *MetalExecutor,
        fc_cache: fc_dispatch.FcCache,
        enc: *qs.Encoder,
        sc_cur: *drafter_dflash2.ScratchCursor,
        dw: *const drafter_dflash2.DFlash2Weights,
        commits: []const GroupCommitItem,
        lists: CommitLists,
    ) ExecutorError!bool {
        var n: usize = 0;
        for (commits, lists.stages, 0..) |cm, *st, ci| {
            const pos_t = st.df2_pos_opt orelse continue;
            const ds = self.dflash2Slot(cm.slot) orelse continue;
            const n_taps = st.vc.dflash2_num_taps;
            const src_taps: []const qs.Tensor = if (st.vc.dflash2_group_taps) |*gt| gt[0..n_taps] else st.vc.dflash2_taps[0..n_taps];
            const pool_block: ?drafter_dflash2.RingPoolBlock = if (self.resolveDFlash2PoolBlock(cm.slot)) |blk|
                (if (!blk.is_block0) .{
                    .block_id = blk.block_id,
                    .places = blk.places,
                    .place = blk.place,
                    .k_rings_pool = blk.k_rings_pool,
                    .v_rings_pool = blk.v_rings_pool,
                } else null)
            else
                null;
            lists.append_items[n] = .{
                .slot = ds,
                .taps = src_taps,
                .n_rows = st.k_commit,
                .pos_arr = pos_t,
                .pool_block = pool_block,
            };
            lists.append_of[n] = ci;
            n += 1;
        }
        if (n == 0) return false;
        try drafter_dflash2.encodeAppendContextBatch(self.ctx.dev, fc_cache, enc, sc_cur, dw, lists.append_items[0..n], lists.append_plans[0..n]);
        for (lists.append_of[0..n], lists.append_plans[0..n]) |ci, plan| lists.stages[ci].df2_plan_opt = plan;
        return true;
    }

    /// Single-wait fused async multi-request speculative round (`e5746bb3` parity):
    /// encodes in ONE async `StepScope` (`commitAsyncFinal()`, 1 GPU wait per round):
    ///   - Wave 1-2 (when `commits.len > 0`): Round `N-1` commits (shared `#368` `encodeQsaCommitRequests`
    ///     + PLE conv + optional GDN replay if not in `#376` GDN rounds + 1x batched DFlash2 append),
    ///   - Wave 3: Round `N` 1x batched DFlash2 greedy draft (`#380`) -> `draft_ids_gpu [B * W] i32`,
    ///   - Wave 4: Round `N` batched trunk verify reading `draft_ids_gpu` directly on GPU via
    ///     `encodeEmbedTakeTile` + `encodePleGatherDevice` (`PleDeviceIdsHashLoader`, `[B, W]`) and
    ///     `#376` GDN lazy-verify (committing Round `N-1` GDN inline!) + `#372/#374/#378` QSA.
    /// Caller streams Round `N-1` tokens while the CB runs, then awaits `finishBatchedDecodeGreedy`.
    pub fn submitCommitDraftAndVerifyGroupGreedy(
        self: *MetalExecutor,
        commits: []const GroupCommitItem,
        slots: []const u32,
        anchors: []const u32,
        uniform_w: u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        return self.submitCommitDraftAndVerifyGroup(commits, slots, anchors, &.{}, uniform_w, 1, ple_ngram, telemetry);
    }

    /// The same with `draws` for the drafts (`draftGroup`), and with the best `k_req` tokens of each row for the host.
    /// `finishGroupStep` gives them and the probabilities of drawn drafts (`GroupSampleOut`).
    pub fn submitCommitDraftAndVerifyGroup(
        self: *MetalExecutor,
        commits: []const GroupCommitItem,
        slots: []const u32,
        anchors: []const u32,
        draws: []const DraftDraw,
        uniform_w: u32,
        k_req: u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!void {
        if (k_req == 0 or k_req > qwen4_model.dispatch.MAX_GPU_TOPK or k_req > self.cfg.vocab_size) return error.InvalidShape;
        try self.checkDraws(draws, slots.len, slots.len);
        try self.requireGroupPlan(.{ .commit_and_step = .{ .commits = commits, .slots = slots, .anchors = anchors, .rows = uniform_w } });
        const memory = self.group_memory.?;
        const b_cnt = slots.len;
        const total_rows: u32 = @intCast(b_cnt * @as(usize, uniform_w));

        const work = memory.startWork();
        const rows = try work.alloc(u32, b_cnt);
        @memset(rows, uniform_w);
        const group = try memory.takeRequests(slots, rows);
        const step_host: forward_dataflow.GroupStepLists = try .init(work, b_cnt);
        const previews = try step_lists.alloc(PreviewLists, work, b_cnt);
        const draft_lists: DraftLists = try .init(work, b_cnt, self.dflash2.?.config.num_hidden_layers);
        const lists = try step_lists.alloc(CommitLists, work, commits.len);

        const ratio: u32 = @max(self.cfg.qsa.compress_ratio, 1);
        const qsa_hd: u32 = @max(self.cfg.qsa.head_dim, 128);
        const qsa_rope_dim: u32 = @min(self.cfg.rotaryDims(), qsa_hd);
        const hkv: i32 = @intCast(self.cfg.num_key_value_heads);
        const hd: i32 = @intCast(self.cfg.head_dim);

        var full_layers: [128]*const model_weights.FullAttnTensorBlock = undefined;
        var n_full: usize = 0;
        for (self.weights.layers) |*lw| {
            if (lw.attn != .full) continue;
            full_layers[n_full] = &lw.attn.full;
            n_full += 1;
        }

        // The states that the step starts from: those after the commits.
        const commit_of_bi = previews.commit_of;
        @memset(commit_of_bi, null);
        for (slots, previews.states, previews.ptrs, previews.qsa_nb, previews.qsa_tail, 0..) |sl_idx, *preview, *ptr, *nb, *tail, bi| {
            const sl = self.slotStatePtr(sl_idx) orelse return error.InvalidSlot;
            preview.* = sl.*;
            if (n_full > 0) {
                @memcpy(nb[0..n_full], sl.qsa_nb_cached[0..n_full]);
                @memcpy(tail[0..n_full], sl.qsa_k_tail_lens[0..n_full]);
                preview.qsa_nb_cached = nb[0..n_full];
                preview.qsa_k_tail_lens = tail[0..n_full];
            }
            for (commits, 0..) |cm, ci| {
                if (cm.slot != sl_idx) continue;
                commit_of_bi[bi] = ci;
                const vc = &sl.verify_capture.?;
                const k_commit: u32 = cm.accepted + 1;
                const base_pos: u32 = vc.active_kv_pos;
                preview.kv_pos = base_pos + k_commit;
                for (0..n_full) |fi| {
                    const t_len = sl.qsa_k_tail_lens[fi];
                    const cat_len = t_len + k_commit;
                    const n_new = cat_len / ratio;
                    const rem = cat_len % ratio;
                    const pool_cap: u32 = @intCast(sl.qsa_k_pools[fi].shape[0]);
                    const n_new_clamped: u32 = if (sl.qsa_nb_cached[fi] < pool_cap) @min(n_new, pool_cap - sl.qsa_nb_cached[fi]) else 0;
                    nb[fi] = sl.qsa_nb_cached[fi] + n_new_clamped;
                    tail[fi] = rem;
                }
                if (!vc.gdn_in_rounds) {
                    const n_gdn = @min(sl.gdn_states.len, preview.gdn_buf_idx.len);
                    for (0..n_gdn) |gi| preview.gdn_buf_idx[gi] ^= 1;
                }
                if (sl.activePleConvState() != null and vc.ple_conv_cat != null) {
                    preview.ple_conv_valid = true;
                }
                if (ple_ngram) |nh| {
                    preview.ple_prev_toks = advancePlePrevToks(sl.ple_prev_toks, sl.ple_prev_valid, nh, cm.verified_tokens);
                    preview.ple_prev_valid = true;
                }
                break;
            }
            ptr.* = preview;
        }
        const gdn_rounds = forward_dataflow.inGdnRounds(previews.ptrs[0]);

        // From here on, state changes.
        self.discardPendingChunkPlePrefetch();
        self.discardPendingMtpLazyAll();
        self.discardPendingPlainGreedyAll();

        // Flush any pending prefill DFlash2 append for slots not being committed in this CB (e.g. Round 0).
        for (slots, 0..) |sl_idx, bi| {
            if (commit_of_bi[bi] == null) {
                try self.flushPendingDFlash2AppendSync(sl_idx);
            }
        }
        const gc = try self.groupCaptures();
        const dw = &self.dflash2.?;
        const taps: []const qs.Tensor = gc.taps[0..dw.config.num_target_layers];

        const t_start_ns = gpu_step.monotonicNowNs();
        const rt0 = self.last_runtime_compile_count;
        const dev = self.ctx.dev;
        const pcache = &self.ctx.pipelines;
        const fc_cache = self.fcCache();
        const scratch = &self.scratch_arena;
        try scratch.reset();

        // Stage Round N-1 commits (shared `#368` QSA commit when all commits hold `qsa_group_rows`).
        const qsa_shared_step_rows_opt = try self.sharedQsaCommitStepRows(commits, n_full, ratio, qsa_rope_dim);
        const use_shared_qsa_commit = qsa_shared_step_rows_opt != null;
        const qsa_shared_step_rows: u32 = qsa_shared_step_rows_opt orelse 0;

        var any_wave1_kraw = false;
        var qsa_path_gpu: ?qs.Tensor = null;
        if (use_shared_qsa_commit) {
            const p = try scratch.allocTensor(&.{@intCast(qsa_shared_step_rows)}, .int32);
            @memset(p.hostSlice(i32).?, 0);
            qsa_path_gpu = p;
        }
        for (commits, lists.stages) |cm, *stage| {
            const sl = self.slotStatePtr(cm.slot).?;
            const vc = &sl.verify_capture.?;
            if (!use_shared_qsa_commit) try self.takeQsaRows(vc);
            const k_commit: u32 = cm.accepted + 1;
            const base_pos: u32 = vc.active_kv_pos;
            const active_len: u32 = vc.active_len;
            const gdn_alt = sl.gdn_states_alt orelse return error.NoActiveVerifyCapture;
            const conv_alt = sl.gdn_conv_states_alt orelse return error.NoActiveVerifyCapture;
            const need_gdn_replay = !vc.gdn_in_rounds and (!vc.gdn_full_accept_valid or k_commit < active_len);
            const need_path_gather = !use_shared_qsa_commit and k_commit < active_len;

            var st: CommitLists.Stage = .{
                .sl = sl,
                .vc = vc,
                .gdn_alt = gdn_alt,
                .conv_alt = conv_alt,
                .k_commit = k_commit,
                .base_pos = base_pos,
                .active_len = active_len,
                .need_gdn_replay = need_gdn_replay,
                .need_path_gather = need_path_gather,
            };
            if (need_gdn_replay or need_path_gather) {
                const path_t = try scratch.allocTensor(&.{@intCast(k_commit)}, .int32);
                const ps = path_t.hostSlice(i32).?;
                for (0..k_commit) |pi| ps[pi] = @intCast(cm.accepted_path[pi]);
                st.path_t_opt = path_t;
            }
            if (need_gdn_replay) {
                const n_path_t = try scratch.allocTensor(&.{1}, .int32);
                n_path_t.hostSlice(i32).?[0] = @intCast(k_commit);
                const conv_rows_t = try scratch.allocTensor(&.{3}, .int32);
                const crs = conv_rows_t.hostSlice(i32).?;
                for (0..3) |ri| {
                    const idx = k_commit + @as(u32, @intCast(ri));
                    crs[ri] = if (idx < 3) @intCast(idx) else @intCast(3 + cm.accepted_path[idx - 3]);
                }
                st.n_path_t_opt = n_path_t;
                st.conv_rows_t_opt = conv_rows_t;
            }
            if (self.dflash2Slot(cm.slot) != null and vc.dflash2_num_taps > 0) {
                const ds = self.dflash2Slot(cm.slot).?;
                const plan = try ds.planAppend(k_commit);
                st.df2_plan_opt = plan;
                const keep_in: u32 = plan.first_len + plan.wrap_len;
                const drop_in: u32 = k_commit - keep_in;
                const p = try scratch.allocTensor(&.{2}, .int32);
                const ps = p.hostSlice(i32).?;
                ps[0] = @intCast(base_pos + drop_in);
                ps[1] = @intCast(keep_in);
                st.df2_pos_opt = p;
            }
            for (0..n_full) |fi| {
                const t_len = sl.qsa_k_tail_lens[fi];
                const cat_len = t_len + k_commit;
                const n_new = cat_len / ratio;
                const rem = cat_len % ratio;
                const pool_cap: u32 = @intCast(sl.qsa_k_pools[fi].shape[0]);
                const n_new_clamped: u32 = if (sl.qsa_nb_cached[fi] < pool_cap) @min(n_new, pool_cap - sl.qsa_nb_cached[fi]) else 0;
                st.qsa_tlen[fi] = t_len;
                st.qsa_nnew[fi] = n_new_clamped;
                st.qsa_rem[fi] = rem;
                st.pending_nb[fi] = sl.qsa_nb_cached[fi] + n_new_clamped;
                st.pending_tl[fi] = rem;
                if (n_new_clamped > 0) st.any_qsa_new = true;
                if (rem > 0) st.any_qsa_rem = true;
            }
            stage.* = st;
        }
        const qsa_groups: []const CommitLists.QsaGroup = if (qsa_path_gpu) |p| try lists.stageQsaGroups(scratch, commits, p.hostSlice(i32).?) else &.{};

        // Pre-stage Round N batched DFlash2 draft against post-commit `DFlash2SlotState` previews.
        for (slots, commit_of_bi, draft_lists.per_request.rings) |sl_idx, commit_of, *ring| {
            const ds = self.dflash2Slot(sl_idx) orelse return error.InvalidSlot;
            ring.* = ds.*;
            if (commit_of) |ci| {
                if (lists.stages[ci].df2_plan_opt) |pl| ring.commitAppendPlan(pl);
            }
        }
        const staged_draft = try self.stageBatchDraftIntoScratch(scratch, slots, anchors, draws, draft_lists, uniform_w);

        const b_i32: i32 = @intCast(total_rows);
        const k_i32: i32 = @intCast(k_req);
        const out_idx_gpu = try scratch.allocTensor(&.{ b_i32, k_i32 }, .int32);
        const out_val_gpu = try scratch.allocTensor(&.{ b_i32, k_i32 }, .float32);
        const part_val_gpu = try scratch.allocTensor(&.{ b_i32, 64 * k_i32 }, .float32);
        const part_idx_gpu = try scratch.allocTensor(&.{ b_i32, 64 * k_i32 }, .int32);
        const nonfinite_flag = try scratch.allocTensor(&.{1}, .uint32);
        nonfinite_flag.hostSlice(u32).?[0] = 0;

        // Pre-stage Round N verify with device-produced `draft_ids_gpu` (`encodePleGatherDevice`).
        var prep = try forward_dataflow.prepareGroupStepWithDeviceIds(
            dev,
            scratch,
            &self.weights,
            self.cfg,
            self.active_route,
            staged_draft.draft_ids_gpu,
            uniform_w,
            group,
            previews.ptrs,
            memory.requests.batched_meta[0..b_cnt],
            step_host,
            ple_ngram,
            self.hint4l_thresholds,
            self.groupDense(),
            self.groupGdnQuant(),
            self.groupExpertsRegdirect(),
            self.groupQ2Head(),
            self.speedBorders(),
        );
        prep.form_table = if (self.form_table) |*ft| ft else null;
        prep.dflash2_tap = dw.config.toTapSpec(self.dflash2_tap_mode, self.dflash2_layer_shift, self.groupRows(), taps);
        if (forward_dataflow.sharesQsaRows(&self.cfg, &group, previews.ptrs)) {
            if (group.total > @as(u32, @intCast(gc.qsa_rows.max_rows))) return error.InvalidShape;
            prep.qsa_rows = gc.qsa_rows;
        }
        prep.gdn_rounds = gdn_rounds;

        // Wave 1-3 temporary cursor starts AFTER `prep.sc` so zero host-staged Wave-4 tables alias.
        var sc_cur = drafter_dflash2.ScratchCursor.fromArena(scratch).withFormTable(self.formTablePtr());
        var step = try gpu_step.StepScope.begin(&self.ctx, scratch);
        step.track_inflight = self.willLogStepTiming(total_rows);
        errdefer step.abort();
        const enc = &step.enc;

        // ── Wave 1-2: Round N-1 commits + batched DFlash2 append (when `commits.len > 0`) ──
        if (commits.len > 0) {
            if (use_shared_qsa_commit) {
                for (0..n_full) |fi| {
                    const layer_rows = try gc.qsa_rows.layer(fi, @intCast(qsa_shared_step_rows));
                    for (qsa_groups) |cg| {
                        const pools = try forward_dataflow.QsaLayerPools.of(cg.first_sl, fi);
                        try fc_dispatch.encodeQsaCommitRequests(dev, fc_cache, enc, .{
                            .requests = cg.requests,
                            .table = cg.table_gpu,
                            .acc_lens = cg.acc_gpu,
                            .path = qsa_path_gpu.?,
                            .k_new = layer_rows.k_new,
                            .v_new = layer_rows.v_new,
                            .k_raw = layer_rows.k_raw,
                            .norm_w = full_layers[fi].idx_k_norm,
                            .k_pool = pools.k,
                            .v_pool = pools.v,
                            .idx_pool = pools.idx,
                            .raw_tail = pools.tail,
                            .eps = self.cfg.rms_norm_eps,
                            .rope_theta = self.cfg.rope_theta,
                        });
                    }
                }
            }
            for (lists.stages) |*st| {
                if (st.need_gdn_replay) {
                    try encodeGdnDecodeReplayRange(
                        dev,
                        pcache,
                        enc,
                        st.sl,
                        st.vc,
                        st.gdn_alt,
                        st.conv_alt,
                        @intCast(st.active_len),
                        st.path_t_opt.?,
                        st.n_path_t_opt.?,
                        st.conv_rows_t_opt.?,
                        0,
                        st.sl.gdn_states.len,
                    );
                }
                if (!use_shared_qsa_commit) {
                    const active_i: i32 = @intCast(st.active_len);
                    const k_i: i32 = @intCast(st.k_commit);
                    for (0..n_full) |fi| {
                        var ck = try qs.Tensor.initContiguous(st.vc.attn_cand_k[fi].mtlBuf(), st.vc.attn_cand_k[fi].byteOffset(), st.vc.attn_cand_k[fi].hostPtr(), &.{ 1, hkv, active_i, hd }, .bfloat16);
                        ck.owner = st.vc.attn_cand_k[fi].owner;
                        var cv = try qs.Tensor.initContiguous(st.vc.attn_cand_v[fi].mtlBuf(), st.vc.attn_cand_v[fi].byteOffset(), st.vc.attn_cand_v[fi].hostPtr(), &.{ 1, hkv, active_i, hd }, .bfloat16);
                        cv.owner = st.vc.attn_cand_v[fi].owner;
                        if (st.need_path_gather) {
                            var kraw_all = try qs.Tensor.initContiguous(st.vc.attn_cand_kraw[fi].mtlBuf(), st.vc.attn_cand_kraw[fi].byteOffset(), st.vc.attn_cand_kraw[fi].hostPtr(), &.{ active_i, @intCast(qsa_hd) }, .bfloat16);
                            kraw_all.owner = st.vc.attn_cand_kraw[fi].owner;
                            const kraw_contig = try sc_cur.allocTensor(&.{ k_i, @intCast(qsa_hd) }, .bfloat16);
                            _ = try qwen4_model.dispatch.encodeKvPathGatherAppend(dev, pcache, enc, .{
                                .cand_k = ck,
                                .cand_v = cv,
                                .cand_kraw = kraw_all,
                                .path = st.path_t_opt.?,
                                .kv_k_dst = st.sl.kv_k_caches[fi],
                                .kv_v_dst = st.sl.kv_v_caches[fi],
                                .kraw_dst = kraw_contig,
                                .k_commit = st.k_commit,
                                .hkv = @intCast(hkv),
                                .hd = @intCast(hd),
                                .qsa_hd = qsa_hd,
                                .active_len = st.active_len,
                                .ctx_win = @intCast(st.sl.kv_k_caches[fi].shape[2]),
                                .base_pos = st.base_pos,
                            });
                            st.kraw_list[fi] = kraw_contig;
                            any_wave1_kraw = true;
                        } else {
                            try qs_ops.ops.kvAppendPairBf16(dev, pcache, enc, ck, cv, st.sl.kv_k_caches[fi], st.sl.kv_v_caches[fi], st.base_pos);
                            var kraw_v = try qs.Tensor.initContiguous(st.vc.attn_cand_kraw[fi].mtlBuf(), st.vc.attn_cand_kraw[fi].byteOffset(), st.vc.attn_cand_kraw[fi].hostPtr(), &.{ k_i, @intCast(qsa_hd) }, .bfloat16);
                            kraw_v.owner = st.vc.attn_cand_kraw[fi].owner;
                            st.kraw_list[fi] = kraw_v;
                        }
                    }
                }
                st.ple_conv_committed = try encodeCommitPleConvSeq(dev, pcache, enc, st.sl, st.vc, st.k_commit);
            }
            if (any_wave1_kraw) enc.memoryBarrierBuffers();
            if (!use_shared_qsa_commit) {
                for (lists.stages) |*st| {
                    if (!st.any_qsa_new and !st.any_qsa_rem) continue;
                    if (canUseUnifiedQsaPoolTail(st.sl, st.qsa_tlen[0..n_full], st.qsa_nnew[0..n_full], n_full, st.k_commit, ratio)) {
                        try self.encodeCommitQsaUnifiedPoolTailWave(dev, fc_cache, enc, st.sl, st.kraw_list[0..n_full], full_layers[0..n_full], st.qsa_tlen[0..n_full], st.qsa_nnew[0..n_full], n_full, st.k_commit, qsa_hd, ratio, qsa_rope_dim);
                    } else {
                        for (0..n_full) |fi| {
                            const t_len = st.qsa_tlen[fi];
                            const rem = st.qsa_rem[fi];
                            const cat_len = t_len + st.k_commit;
                            var qsa_cat = st.kraw_list[fi];
                            if (t_len > 0) {
                                var tail_src = try qs.Tensor.initContiguous(st.sl.qsa_k_raw_tails[fi].mtlBuf(), st.sl.qsa_k_raw_tails[fi].byteOffset(), st.sl.qsa_k_raw_tails[fi].hostPtr(), &.{ @intCast(t_len), @intCast(qsa_hd) }, .bfloat16);
                                tail_src.owner = st.sl.qsa_k_raw_tails[fi].owner;
                                const cat_buf = try sc_cur.allocTensor(&.{ @intCast(cat_len), @intCast(qsa_hd) }, .bfloat16);
                                try qs_ops.ops.concatAxis2(dev, pcache, enc, tail_src, st.kraw_list[fi], cat_buf, 1, t_len, st.k_commit, qsa_hd);
                                enc.memoryBarrierBuffers();
                                qsa_cat = cat_buf;
                            }
                            if (st.qsa_nnew[fi] > 0) {
                                _ = try qwen4_model.dispatch.encodeQsaPoolKPrep(dev, pcache, enc, .{
                                    .k_cat = qsa_cat,
                                    .norm_w = full_layers[fi].idx_k_norm,
                                    .k_pool = st.sl.qsa_k_pools[fi],
                                    .n_blocks = st.qsa_nnew[fi],
                                    .ratio = ratio,
                                    .nb_cached = st.sl.qsa_nb_cached[fi],
                                    .rope_dims = qsa_rope_dim,
                                    .pos_base = 0,
                                    .eps = self.cfg.rms_norm_eps,
                                    .rope_theta = self.cfg.rope_theta,
                                });
                            }
                            if (rem > 0) {
                                const rem_off_b: usize = @as(usize, (cat_len / ratio) * ratio) * @as(usize, qsa_hd) * 2;
                                const rem_src_raw = try qsa_cat.advanceBytes(rem_off_b);
                                var rem_src = try qs.Tensor.initContiguous(rem_src_raw.mtlBuf(), rem_src_raw.byteOffset(), rem_src_raw.hostPtr(), &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
                                rem_src.owner = rem_src_raw.owner;
                                var rem_dst = try qs.Tensor.initContiguous(st.sl.qsa_k_raw_tails[fi].mtlBuf(), st.sl.qsa_k_raw_tails[fi].byteOffset(), st.sl.qsa_k_raw_tails[fi].hostPtr(), &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
                                rem_dst.owner = st.sl.qsa_k_raw_tails[fi].owner;
                                try qs_ops.ops.copyStrided(dev, pcache, enc, rem_src, rem_dst);
                            }
                        }
                    }
                }
            }
            if (!try self.encodeCommitAppends(fc_cache, enc, &sc_cur, dw, commits, lists)) enc.memoryBarrierBuffers();
        }

        // ── Wave 3: Round N 1x batched DFlash2 greedy draft -> `draft_ids_gpu` (trailing barrier inside) ──
        try drafter_dflash2.encodeDraftBlockBatch(
            dev,
            fc_cache,
            enc,
            &sc_cur,
            staged_draft.all_requests,
            staged_draft.groups,
            staged_draft.plan,
            staged_draft.pos_arr_gpu,
            staged_draft.row_pos_gpu,
            staged_draft.attn_ml_preinit,
            &self.weights,
            dw,
            self.cfg,
            staged_draft.draft_ids_gpu,
            staged_draft.nonfinite_flag,
            if (staged_draft.sampled) |*s| s else null,
        );

        // ── Wave 4: Round N batched trunk verify directly on `draft_ids_gpu` ──
        const meta = try forward_dataflow.encodeBatchedDecodeStepIntoEncoder(
            dev,
            fc_cache,
            enc,
            &self.ctx,
            &step,
            scratch,
            &prep,
            &self.weights,
            self.cfg,
            self.active_route,
            previews.ptrs,
            .{ .topk = .{
                .k_req = k_req,
                .out_idx = out_idx_gpu,
                .out_val = out_val_gpu,
                .part_val = part_val_gpu,
                .part_idx = part_idx_gpu,
                .nonfinite_flag = nonfinite_flag,
                .scratch_logits_f32 = self.slot_states[0].logits_f32,
            } },
            telemetry,
        );

        // Commit `prev_acc[place] = k_commit` right before submitting the async CB so pre-commit
        // validation/staging errors never leave `prev_acc` mutated.
        try self.sendGroupCall(.{ .commit_and_step = .{ .commits = commits, .slots = slots, .anchors = anchors, .rows = uniform_w } });
        for (lists.stages) |*st| {
            if (st.vc.gdn_in_rounds) {
                if (st.sl.gdn_round) |*gr| gr.owe(st.k_commit);
            }
        }
        const t_before_commit_ns = gpu_step.monotonicNowNs();
        try step.commitAsyncFinal();
        self.adjustBlocksInFlight(slots, 1);

        const fused_commits = memory.requests.fused_commits[0..commits.len];
        for (commits, lists.stages, fused_commits) |cm, *st, *rec| {
            rec.* = .{
                .slot = cm.slot,
                .base_pos = st.base_pos,
                .k_commit = st.k_commit,
                .n_full = n_full,
                .ple_conv_committed = st.ple_conv_committed,
                .df2_plan_opt = st.df2_plan_opt,
            };
            @memcpy(rec.pending_nb[0..n_full], st.pending_nb[0..n_full]);
            @memcpy(rec.pending_tl[0..n_full], st.pending_tl[0..n_full]);
            @memcpy(rec.verified_tokens[0..st.k_commit], cm.verified_tokens[0..st.k_commit]);
        }
        self.pending_batched = .{
            .mode = .bf16_greedy,
            .slots = memory.requests.slots[0..b_cnt],
            .count = b_cnt,
            .group = group,
            .tokens = memory.rows.tokens[0..total_rows],
            .ring_plans = memory.requests.ring_plans[0..b_cnt],
            .gone = memory.requests.gone[0..b_cnt],
            .has_taps = true,
            .fused_commits = fused_commits,
            .fused_ple_ngram = ple_ngram,
            .fused_qsa_commit_launches = @intCast(n_full * qsa_groups.len),
            .draft_ids_gpu = staged_draft.draft_ids_gpu,
            .draft_nonfinite_flag = staged_draft.nonfinite_flag,
            .sampled_drafts = if (staged_draft.sampled) |*s| s.results else null,
            .k_req = k_req,
            .lm_out_mode = forward_dataflow.selectLmHeadOutputMode(self.weights.lm_head, total_rows, false, k_req),
            .step = step,
            .meta = meta,
            .out_idx_gpu = out_idx_gpu,
            .out_val_gpu = out_val_gpu,
            .nonfinite_flag = nonfinite_flag,
            .logits_bf16 = if (meta.q2_lm_head_used) null else if (prep.sc.logits_bf16) |lb| lb.hostSlice(u16) else null,
            .logits_f32 = if (meta.q2_lm_head_used) null else self.slot_states[0].logits_f32.hostSlice(f32),
            .q2_out_v = if (meta.q2_lm_head_used) (if (prep.sc.q2_lm_out_v) |ov| ov.hostSlice(f32) else null) else null,
            .t_start_ns = t_start_ns,
            .t_before_commit_ns = t_before_commit_ns,
            .rt0 = rt0,
        };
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
        end_tokens: []const i32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!spec_tree.SpecTree {
        try self.validateDraftSpeculativeTree(slot);
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        const vc = if (sl.verify_capture) |*v| v else return error.NoActiveVerifyCapture;
        if (!vc.gdn_replay_valid) return error.NoActiveVerifyCapture;

        if (vc.dflash2_num_taps == 0) {
            try self.commitSpeculativeTree(slot, accepted, verified_tokens, accepted_path_opt, ple_ngram, telemetry);
            return self.draftSpeculativeTree(slot, next_root_token, next_max_draft, end_tokens, telemetry);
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

        defer self.returnVerifyCapture(slot);
        return (try self.executeCommitFastPath(
            slot,
            accepted,
            verified_tokens,
            path,
            .{ .dflash2_tree = .{
                .root_token = next_root_token,
                .max_draft = next_max_draft,
                .end_tokens = end_tokens,
            } },
            ple_ngram,
            telemetry,
        )).dflash2_tree;
    }

    /// Fused 1-CommandBuffer 4-subsystem atomic commit PLUS Round `N+1` MTP draft chain
    /// (`encodeMtpDraftChain`), eliminating the Commit->Draft CB boundary & host sync bubble
    /// on continuing MTP rounds.
    ///
    /// Fail-closed: validates commit preconditions BEFORE GPU work; when MTP is unavailable,
    /// `next_max_draft == 0`, `out_next_draft.len == 0`, or `next_kv_pos` exceeds context /
    /// dense-sparse / oQ4e verify bounds, performs the atomic commit only and returns `0`.
    pub fn commitAndDraftNextMtp(
        self: *MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        accepted_path_opt: ?[]const u32,
        next_root_token: u32,
        next_max_draft: u32,
        out_next_draft: []u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!u32 {
        try self.validateCommitSpeculative(slot, accepted, verified_tokens, accepted_path_opt);
        const k_commit: u32 = accepted + 1;
        var default_path: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
        for (0..k_commit) |pi| default_path[pi] = @intCast(pi);
        const path: []const u32 = accepted_path_opt orelse default_path[0..k_commit];

        return (try self.executeCommitFastPath(
            slot,
            accepted,
            verified_tokens,
            path,
            .{ .mtp_chain = .{
                .root_token = next_root_token,
                .max_draft = next_max_draft,
                .out_draft_tokens = out_next_draft,
            } },
            ple_ngram,
            telemetry,
        )).mtp_draft_count;
    }

    /// Single-owner N+1 draft width cap for `commitAndDraftVerifyNextMtp`, shared by pre-GPU
    /// validation and `.mtp_chain_verify` staging so both enforce identical bounds.
    fn resolveNextMtpVerifyCap(
        self: *const MetalExecutor,
        next_kv_pos: u32,
        next_max_draft: u32,
        out_next_draft_len: usize,
        out_next_verify_argmax_len: usize,
    ) u32 {
        const avail_next_draft: u32 = self.context_window -| (next_kv_pos + 1);
        const max_at_pos: u32 = self.maxDraftAt(next_kv_pos);
        const out_cap: u32 = @intCast(@min(
            @as(usize, spec_decode.MAX_DRAFT_TOKENS),
            @min(out_next_draft_len, out_next_verify_argmax_len -| 1),
        ));
        return @min(next_max_draft, @min(avail_next_draft, @min(max_at_pos, out_cap)));
    }

    /// Pre-GPU validation for `commitAndDraftVerifyNextMtp` (zero GPU or slot state mutation).
    /// Shared with `vtable.commitAndDraftVerifyNextMtp` so clean refusals happen BEFORE `beginStep`.
    pub fn validateCommitAndDraftVerifyNextMtp(
        self: *const MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        accepted_path_opt: ?[]const u32,
        next_max_draft: u32,
        out_next_draft_len: usize,
        out_next_verify_argmax_len: usize,
    ) ExecutorError!void {
        try self.validateCommitSpeculative(slot, accepted, verified_tokens, accepted_path_opt);
        if (next_max_draft == 0) return;
        if (self.cfg.has_ple and self.weights.ple_table == null and self.ple_disk != null) {
            return error.VerifyUnsupported;
        }
        const sl = self.slotStateConstPtr(slot) orelse return error.InvalidSlot;
        if (sl.mtp == null or self.weights.mtp == null) return;
        const vc = &sl.verify_capture.?;
        if (!vc.has_verify_h_stream) return;
        const next_kv_pos: u32 = vc.active_kv_pos + accepted + 1;
        // Compute wanted draft width from `out_next_draft_len` so an undersized
        // `out_next_verify_argmax` (`< 1 + wanted_cap`) fails closed with `error.BatchTooLarge`.
        const wanted_cap = self.resolveNextMtpVerifyCap(next_kv_pos, next_max_draft, out_next_draft_len, std.math.maxInt(usize));
        if (wanted_cap == 0) return;
        if (out_next_verify_argmax_len < 1 + wanted_cap) return error.BatchTooLarge;
    }

    /// Single-sync fused 4-subsystem atomic commit of Round `N` PLUS Round `N+1` MTP draft chain
    /// PLUS read-only Round `N+1` target linear verify + GPU argmax+finite inside ONE `StepScope`
    /// (`qwen4#207` item 2: eliminates the steady-state 2nd host-GPU sync per MTP round, 0 new kernels,
    /// 0 extra GPU memory, 0-ULP bit-identical to unfused commit + draft + verify).
    pub fn commitAndDraftVerifyNextMtp(
        self: *MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        accepted_path_opt: ?[]const u32,
        next_root_token: u32,
        next_max_draft: u32,
        out_next_draft: []u32,
        out_next_verify_argmax: []u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!GreedySpecRoundResult {
        try self.validateCommitAndDraftVerifyNextMtp(
            slot,
            accepted,
            verified_tokens,
            accepted_path_opt,
            next_max_draft,
            out_next_draft.len,
            out_next_verify_argmax.len,
        );
        const k_commit: u32 = accepted + 1;
        var default_path: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
        for (0..k_commit) |pi| default_path[pi] = @intCast(pi);
        const path: []const u32 = accepted_path_opt orelse default_path[0..k_commit];

        return (try self.executeCommitFastPath(
            slot,
            accepted,
            verified_tokens,
            path,
            .{ .mtp_chain_verify = .{
                .root_token = next_root_token,
                .max_draft = next_max_draft,
                .out_draft_tokens = out_next_draft,
                .out_verify_argmax = out_next_verify_argmax,
            } },
            ple_ngram,
            telemetry,
        )).mtp_verify;
    }

    /// Single-owner plan-mode scratch calculation for the oQ4e sparse lazy keep-commit
    /// (`submitMtpLazyCommitAndNext` with `is_keep == true`): runs the exact same `allocTensor`
    /// sequence used by host staging, Wave 1 GDN partial-accept replay, and `encodeMtpCommitFromLazy`.
    pub fn planLazyKeepCommitScratchBytes(cfg: config.Config, gdn_layers: u32) u64 {
        var cur = drafter_mtp.ScratchCursor.initPlan();
        const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
        const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
        const max_k: i32 = @intCast(spec_decode.MAX_VERIFY_TOKENS);
        for (0..gdn_layers) |_| {
            _ = cur.allocTensor(&.{ max_k, 4096 }, .bfloat16) catch unreachable;
        }
        _ = cur.allocTensor(&.{ @intCast(ratio + spec_decode.MAX_VERIFY_TOKENS), @intCast(qsa_hd) }, .bfloat16) catch unreachable;
        return alignUp(cur.high_water, 4096);
    }

    fn canUseUnifiedQsaPoolTail(
        sl: *const forward_dataflow.SlotDataflowState,
        qsa_tlen_list: []const u32,
        qsa_nnew_list: []const u32,
        n_full: usize,
        k_commit: u32,
        ratio: u32,
    ) bool {
        if (k_commit == 0) return false;
        for (0..n_full) |idx_f| {
            const t_len = qsa_tlen_list[idx_f];
            if (t_len >= ratio) return false;
            if (qsa_nnew_list[idx_f] != (t_len + k_commit) / ratio) return false;
            if (sl.qsa_k_raw_tails[idx_f].shape[0] < @as(i32, @intCast(ratio))) return false;
        }
        return true;
    }

    /// Single-owner Wave 1 oQ4e partial-accept GDN replay (shared by `executeCommitFastPath`
    /// and `submitMtpLazyCommitAndNext`).
    fn encodeCommitOq4eGdnReplayWave(
        self: *const MetalExecutor,
        dev: qs.Device,
        pcache: *qs.PipelineCache,
        enc: *qs.Encoder,
        sc_cur: *drafter_mtp.ScratchCursor,
        sl: *const forward_dataflow.SlotDataflowState,
        vc: *const spec_decode.VerifyCaptureState,
        gdn_alt: []const quickweights.GdnStateDvDk,
        conv_alt: []const qs.Tensor,
        k_commit: u32,
    ) ExecutorError!void {
        const kc_i32: i32 = @intCast(k_commit);
        var gi: usize = 0;
        for (self.weights.layers) |lw| {
            if (lw.attn != .linear) continue;
            const g = lw.attn.linear;
            const gi_idx = sl.gdnBufIdx(gi);
            const st_in = if (gi_idx == 1) gdn_alt[gi].raw else sl.gdn_states[gi].raw;
            const st_out = if (gi_idx == 0) gdn_alt[gi].raw else sl.gdn_states[gi].raw;
            const ci_raw = if (gi_idx == 1) conv_alt[gi] else sl.gdn_conv_states[gi];
            const co_raw = if (gi_idx == 0) conv_alt[gi] else sl.gdn_conv_states[gi];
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
            // Disjoint per-layer throwaway output so all GDN layers run concurrently in Wave 1.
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
    }

    /// Single-owner sequential PLE rolling conv state commit (shared by `executeCommitFastPath`
    /// and `submitMtpLazyCommitAndNext`).
    fn encodeCommitPleConvSeq(
        dev: qs.Device,
        pcache: *qs.PipelineCache,
        enc: *qs.Encoder,
        sl: *const forward_dataflow.SlotDataflowState,
        vc: *const spec_decode.VerifyCaptureState,
        k_commit: u32,
    ) ExecutorError!bool {
        const pcs = sl.activePleConvState() orelse return false;
        const pcat = vc.ple_conv_cat orelse return false;
        const state_len: usize = @intCast(pcs.shape[1]);
        const c_tot: usize = @intCast(pcs.shape[2]);
        const src_off_b: usize = @as(usize, k_commit) * c_tot * 2;
        var src_sl = try qs.Tensor.initContiguous(pcat.mtlBuf(), pcat.byteOffset() + src_off_b, if (pcat.hostPtr()) |p| p + src_off_b else null, &.{ 1, @intCast(state_len), @intCast(c_tot) }, .bfloat16);
        src_sl.owner = pcat.owner;
        try qs_ops.ops.copyStrided(dev, pcache, enc, src_sl, pcs);
        return true;
    }

    /// Single-owner unified Full-Attn QSA pool+tail commit wave (shared by `executeCommitFastPath`
    /// and `submitMtpLazyCommitAndNext`).
    fn encodeCommitQsaUnifiedPoolTailWave(
        self: *const MetalExecutor,
        dev: qs.Device,
        fc_cache: fc_dispatch.FcCache,
        enc: *qs.Encoder,
        sl: *const forward_dataflow.SlotDataflowState,
        kraw_list: []const qs.Tensor,
        full_layers: []const *const model_weights.FullAttnTensorBlock,
        qsa_tlen_list: []const u32,
        qsa_nnew_list: []const u32,
        n_full: usize,
        k_commit: u32,
        qsa_hd: u32,
        ratio: u32,
        qsa_rope_dim: u32,
    ) forward_dataflow.DataflowError!void {
        for (0..n_full) |idx_f| {
            const t_len = qsa_tlen_list[idx_f];
            if (forward_dataflow.QsaServingPolicy.usePoolKWithTail(qsa_nnew_list[idx_f])) {
                _ = try fc_dispatch.encodeQsaPoolKPrepWithTail(dev, fc_cache, enc, .{
                    .raw_tail = sl.qsa_k_raw_tails[idx_f],
                    .k_raw = kraw_list[idx_f],
                    .norm_w = full_layers[idx_f].idx_k_norm,
                    .k_pool = sl.qsa_k_pools[idx_f],
                    .t_len = t_len,
                    .k_commit = k_commit,
                    .ratio = ratio,
                    .nb_cached = sl.qsa_nb_cached[idx_f],
                    .rope_dims = qsa_rope_dim,
                    .pos_base = 0,
                    .eps = self.cfg.rms_norm_eps,
                    .rope_theta = self.cfg.rope_theta,
                });
            } else {
                const tail_off_b: usize = @as(usize, t_len) * @as(usize, qsa_hd) * 2;
                const dst_raw = try sl.qsa_k_raw_tails[idx_f].advanceBytes(tail_off_b);
                var tail_dst = try qs.Tensor.initContiguous(dst_raw.mtlBuf(), dst_raw.byteOffset(), dst_raw.hostPtr(), &.{ @intCast(k_commit), @intCast(qsa_hd) }, .bfloat16);
                tail_dst.owner = dst_raw.owner;
                try qs_ops.ops.copyStrided(dev, fc_cache.raw, enc, kraw_list[idx_f], tail_dst);
            }
        }
    }

    /// Submits Round `N` atomic commit + Round `N+1` target verify (`V_{N+1}`) PLUS
    /// asynchronously queues Round `N+1`'s sparse lazy MTP pre-draft (`D_{N+1}`) onto the
    /// Metal FIFO command queue WITHOUT blocking on `D_N` (via alternating `plain_scratch_arenas[2]`
    /// and `mtp_draft_arenas[2]`). Returns `null` when the round is not eligible for sparse lazy
    /// pre-draft (dense regime, non-oQ4e, non-sequential path, or tree limit overflow), in which
    /// case the caller runs `commitAndDraftVerifyNextMtp` cleanly.
    pub fn submitMtpLazyCommitAndNext(
        self: *MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        accepted_path_opt: ?[]const u32,
        next_root_token: u32,
        next_max_draft: u32,
        end_tokens: []const i32,
        allow_lazy_predraft: bool,
        out_next_draft_len: usize,
        out_next_verify_argmax_len: usize,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!?SubmittedMtpLazyVerify {
        try self.validateCommitAndDraftVerifyNextMtp(
            slot,
            accepted,
            verified_tokens,
            accepted_path_opt,
            next_max_draft,
            out_next_draft_len,
            out_next_verify_argmax_len,
        );
        // Never alias `plain_scratch_arenas` while plain-greedy 1-ahead steps are in flight,
        // and never leak a pending lazy draft from another slot.
        if (self.pending_plain_len > 0) {
            self.discardPendingMtpLazyAll();
            return null;
        }
        if (self.pending_mtp_lazy) |p| {
            if (p.slot != slot) self.discardPendingMtpLazyAll();
        }
        if (self.active_route != .oq4e or self.weights.mtp == null) {
            self.discardPendingMtpLazyAll();
            return null;
        }
        const cached_ple = self.cfg.has_ple and self.weights.ple_table == null and self.ple_disk != null;
        if (cached_ple) {
            self.discardPendingMtpLazyAll();
            return null;
        }
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        if (sl.mtp == null or sl.mtp_lazy == null or self.mtp_draft_arenas[0] == null or self.mtp_draft_arenas[1] == null) {
            self.discardPendingMtpLazyAll();
            return null;
        }
        const vc = &sl.verify_capture.?;
        if (!vc.has_verify_h_stream) {
            self.discardPendingMtpLazyAll();
            return null;
        }
        const k_commit: u32 = accepted + 1;
        if (accepted_path_opt) |ap| {
            if (!spec_decode.isSequentialPrefix(ap)) {
                self.discardPendingMtpLazyAll();
                return null;
            }
        }
        const base_pos: u32 = vc.active_kv_pos;
        const next_kv_pos: u32 = base_pos + k_commit;
        const cap: u32 = self.resolveNextMtpVerifyCap(next_kv_pos, next_max_draft, out_next_draft_len, out_next_verify_argmax_len);
        if (cap == 0) {
            self.discardPendingMtpLazyAll();
            return null;
        }
        if (self.checkVerifyAt(next_kv_pos, 1 + cap)) |_| {} else |_| {
            self.discardPendingMtpLazyAll();
            return null;
        }

        const ms_live = &sl.mtp.?;
        const ratio: u32 = @max(self.cfg.qsa.compress_ratio, 1);
        const qsa_hd: u32 = @max(self.cfg.qsa.head_dim, 128);
        const qsa_rope_dim: u32 = @min(self.cfg.rotaryDims(), qsa_hd);
        const m_verify: u32 = 1 + cap;

        // Pre-compute post-commit Full-Attn QSA cursors and verify unified-QSA eligibility
        // BEFORE taking ownership of `pending_mtp_lazy`.
        var pending_nb: [128]u32 = @splat(0);
        var pending_tl: [128]u32 = @splat(0);
        var full_layers: [128]*const model_weights.FullAttnTensorBlock = undefined;
        var qsa_nnew_list: [128]u32 = @splat(0);
        var qsa_tlen_list: [128]u32 = @splat(0);
        var kraw_list: [128]qs.Tensor = undefined;
        const k_i: i32 = @intCast(k_commit);
        var n_full: usize = 0;
        var any_qsa_work = false;
        for (self.weights.layers) |*lw| {
            if (lw.attn != .full) continue;
            full_layers[n_full] = &lw.attn.full;
            const t_len = sl.qsa_k_tail_lens[n_full];
            const cat_len = t_len + k_commit;
            const n_new = cat_len / ratio;
            const rem = cat_len % ratio;
            const pool_cap: u32 = @intCast(sl.qsa_k_pools[n_full].shape[0]);
            const n_new_clamped: u32 = if (sl.qsa_nb_cached[n_full] < pool_cap) @min(n_new, pool_cap - sl.qsa_nb_cached[n_full]) else 0;
            qsa_tlen_list[n_full] = t_len;
            qsa_nnew_list[n_full] = n_new_clamped;
            pending_nb[n_full] = sl.qsa_nb_cached[n_full] + n_new_clamped;
            pending_tl[n_full] = rem;
            if (n_new_clamped > 0 or rem > 0) any_qsa_work = true;
            var kraw_v = try qs.Tensor.initContiguous(vc.attn_cand_kraw[n_full].mtlBuf(), vc.attn_cand_kraw[n_full].byteOffset(), vc.attn_cand_kraw[n_full].hostPtr(), &.{ k_i, @intCast(qsa_hd) }, .bfloat16);
            kraw_v.owner = vc.attn_cand_kraw[n_full].owner;
            kraw_list[n_full] = kraw_v;
            n_full += 1;
        }
        if (!canUseUnifiedQsaPoolTail(sl, qsa_tlen_list[0..n_full], qsa_nnew_list[0..n_full], n_full, k_commit, ratio)) {
            self.discardPendingMtpLazyAll();
            return null;
        }

        // Check whether an in-flight `D_N` matches this round's exact `(slot, base_pos, p0, cap)`
        // AND host greedy verdict `(accepted, next_root_token)` from `spec_decode.verifyLinearGreedy`.
        // Any divergence (e.g. caller truncation or different root) discards `D_N` before keeping.
        const matches_pending: bool = if (self.pending_mtp_lazy) |p|
            (p.slot == slot and p.base_pos_at_submit == base_pos and p.p0_at_submit == ms_live.head_seq_offset and p.d_next == cap and
                p.has_expected_verdict and p.expected_accepted == accepted and p.expected_root == next_root_token)
        else
            false;

        // Predict post-commit MTP cursor state (for bootstrap eligibility + D_{N+1} eligibility).
        var pred_mtp_cur = ms_live.cursorState();
        if (pred_mtp_cur.head_seq_offset == 0 and pred_mtp_cur.head_pos_base < 0) {
            pred_mtp_cur.head_pos_base = @intCast(base_pos);
        }
        const pred_mtp_n_new: u32 = (pred_mtp_cur.qsa_tail_len + k_commit) / ratio;
        const mtp_pool_cap: u32 = @intCast(ms_live.qsa_k_pool.shape[0]);
        const pred_mtp_n_new_c: u32 = if (pred_mtp_cur.qsa_nb_cached < mtp_pool_cap) @min(pred_mtp_n_new, mtp_pool_cap - pred_mtp_cur.qsa_nb_cached) else 0;
        pred_mtp_cur.qsa_nb_cached += pred_mtp_n_new_c;
        pred_mtp_cur.qsa_tail_len = (pred_mtp_cur.qsa_tail_len + k_commit) % ratio;
        pred_mtp_cur.head_seq_offset += k_commit;
        pred_mtp_cur.last_pos = base_pos + accepted;
        pred_mtp_cur.has_last_stream = true;
        var preview_mtp = ms_live.*;
        preview_mtp.applyCursorState(pred_mtp_cur);

        // The GPU decides on the whole list of end tokens, or the round is not drafted ahead.
        const draft_ahead = allow_lazy_predraft and end_tokens.len <= spec_decode.MAX_LAZY_EOS_IDS;
        const next_lazy_eligible = draft_ahead and
            drafter_mtp.canUseSparseLazyMtpPreDraft(self.cfg, self.active_route, &self.weights, &preview_mtp, m_verify, cap);
        if (!matches_pending and !next_lazy_eligible) {
            if (draft_ahead and preview_mtp.head_seq_offset >= self.cfg.qsa.budget + ratio) {
                self.mtp_lazy_boundary_refused += 1;
            }
            self.discardPendingMtpLazyAll();
            return null;
        }

        // Take ownership of matching `D_N` (if keep), or drain any mismatched pending `D_N` (if bootstrap).
        var prev_pending_opt: ?PendingMtpLazy = null;
        if (matches_pending) {
            prev_pending_opt = self.pending_mtp_lazy;
            self.pending_mtp_lazy = null;
        } else {
            self.discardPendingMtpLazyAll();
        }
        errdefer if (prev_pending_opt) |*pp| {
            _ = pp.draft_step.waitSubmitted() catch {};
        };

        const is_keep = (prev_pending_opt != null);
        const cur_bank_idx: u1 = if (prev_pending_opt) |pp| (pp.bank_idx ^ 1) else 0;
        const src_bank_idx: u1 = cur_bank_idx ^ 1;
        const lazy_bufs = &sl.mtp_lazy.?;
        const src_bank = &lazy_bufs.banks[src_bank_idx];
        const cur_bank = &lazy_bufs.banks[cur_bank_idx];
        // `finishMtpLazyVerify` already awaited the prior `verify_step`, so `self.scratch_arena`
        // is idle here while `D_N` only holds `mtp_draft_arenas[src_bank_idx]`. Reusing
        // `self.scratch_arena` avoids inflating `plain_scratch_arenas[2]` beyond `M = 1` (+0 B).
        const verify_arena: *qs.Arena = &self.scratch_arena;

        const gdn_alt = sl.gdn_states_alt orelse return error.NoActiveVerifyCapture;
        const conv_alt = sl.gdn_conv_states_alt orelse return error.NoActiveVerifyCapture;
        const need_gdn_replay = !vc.gdn_full_accept_valid or k_commit < vc.active_len;

        const dev = self.ctx.dev;
        const pcache = &self.ctx.pipelines;
        const fc_cache = self.fcCache();
        const t_start_ns = gpu_step.monotonicNowNs();
        const rt0 = self.last_runtime_compile_count;

        try verify_arena.reset();
        cur_bank.verify_nonfinite.hostSlice(u32).?[0] = 0;

        const ple_conv_will_commit = (sl.activePleConvState() != null and vc.ple_conv_cat != null);

        // Stage tiny host buffers in `verify_arena` BEFORE opening the CommandBuffer.
        var boot_mtp_host_opt: ?drafter_mtp.MtpHostScratch = null;
        var boot_dh_opt: ?drafter_mtp.MtpDraftChainHost = null;
        if (!is_keep) {
            const lr: i32 = @intCast(@max(self.cfg.hc_lowrank, 1));
            boot_mtp_host_opt = .{
                .tok_ids = try verify_arena.allocTensor(&.{@intCast(k_commit)}, .int32),
                .ones_lr = try verify_arena.allocTensor(&.{ @intCast(k_commit), lr }, .bfloat16),
                .two_s = try verify_arena.allocTensor(&.{1}, .bfloat16),
            };
            boot_dh_opt = try drafter_mtp.stageMtpDraftChainHost(
                verify_arena,
                self.cfg,
                &preview_mtp,
                next_root_token,
                cap,
                m_verify,
            );
            src_bank.draft_nonfinite.hostSlice(u32).?[0] = 0;
            src_bank.ctrl.hostSlice(i32).?[132] = 0;
        }

        // Build post-commit preview slot for Round `N+1` target verify `V_{N+1}`.
        var preview_nb_buf: [128]u32 = @splat(0);
        var preview_tl_buf: [128]u32 = @splat(0);
        var preview_q_len_buf: [128]u32 = @splat(0);
        const n_q = @min(sl.qsa_k_pool_q_len.len, preview_q_len_buf.len);
        @memcpy(preview_q_len_buf[0..n_q], sl.qsa_k_pool_q_len[0..n_q]);
        var preview_sl = sl.*;
        preview_sl.qsa_nb_cached = preview_nb_buf[0..n_full];
        preview_sl.qsa_k_tail_lens = preview_tl_buf[0..n_full];
        preview_sl.qsa_k_pool_q_len = preview_q_len_buf[0..n_q];
        var all_alt_p: [forward_dataflow.SlotDataflowState.MAX_GDN_LAYERS]bool = @splat(true);
        const next_ple_prev_opt: ?[8]u32 = if (ple_ngram) |nh|
            advancePlePrevToks(sl.ple_prev_toks, sl.ple_prev_valid, nh, verified_tokens)
        else
            null;
        preview_sl.applyStepCursors(.{
            .next_kv_pos = next_kv_pos,
            .gdn_wrote_alt = all_alt_p[0..@min(sl.gdn_states.len, all_alt_p.len)],
            .qsa = .{
                .nb_cached = pending_nb[0..n_full],
                .tail_lens = pending_tl[0..n_full],
                .pool_q_len = null,
            },
            .ple_conv_updated = ple_conv_will_commit,
            .ple_prev_toks = next_ple_prev_opt,
        });

        var ple_prev_hist_opt: ?qs.Tensor = null;
        if (ple_ngram) |nh| {
            if (self.cfg.has_ple and self.weights.ple_table != null and nh.n_heads > 0 and nh.ngram_size >= 2 and nh.ngram_size <= ple_hash.MAX_NGRAM_SIZE) {
                const ctx_len: usize = @intCast(nh.ngram_size - 1);
                const ph_s = cur_bank.ple_prev_hist.hostSlice(u32).?;
                for (0..ctx_len) |k| ph_s[k] = preview_sl.ple_prev_toks[k];
                ple_prev_hist_opt = try forward_dataflow.viewAs(cur_bank.ple_prev_hist, &.{ 1, @intCast(ctx_len) }, .uint32);
            }
        }

        const verify_ids_view = try forward_dataflow.viewAs(src_bank.draft_ids, &.{@intCast(m_verify)}, .int32);
        const dev_in: forward_dataflow.DeviceVerifyInput = .{
            .ids_i32 = verify_ids_view,
            .ple_prev_hist = ple_prev_hist_opt,
        };
        var prep = try forward_dataflow.prepareForwardStepTreeWithCachedPle(
            dev,
            verify_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            .tree_verify,
            null,
            dev_in,
            null,
            &preview_sl,
            true,
            null,
            null,
            ple_ngram,
            self.hint4l_thresholds,
        );
        prep.form_table = if (self.form_table) |*ft| ft else null;
        prep.speed_borders = self.speedBorders();

        // ── Encode `C_N` (+ `D_0` on bootstrap) + `V_{N+1}` into `verify_arena` ──
        var sc_cur = drafter_mtp.ScratchCursor.fromArenaAt(verify_arena, prep.sc.persistent_end).withFormTable(self.formTablePtr());
        const post_stage_off = sc_cur.offset;
        var v_step = try gpu_step.StepScope.begin(&self.ctx, verify_arena);
        v_step.track_inflight = self.willLogStepTiming(m_verify);
        errdefer v_step.abort();
        const enc = &v_step.enc;

        // Wave 1: shared oQ4e partial-accept GDN replay + PLE rolling conv state.
        if (need_gdn_replay) {
            try self.encodeCommitOq4eGdnReplayWave(dev, pcache, enc, &sc_cur, sl, vc, gdn_alt, conv_alt, k_commit);
        }
        const ple_conv_committed = try encodeCommitPleConvSeq(dev, pcache, enc, sl, vc, k_commit);

        // Wave 2 (concurrent with Wave 1 on oQ4e linear verify because `cand_kraw` is already written):
        // shared unified Full-Attn QSA pool/tail commit across all `n_full` layers.
        try self.encodeCommitQsaUnifiedPoolTailWave(
            dev,
            fc_cache,
            enc,
            sl,
            kraw_list[0..n_full],
            full_layers[0..n_full],
            qsa_tlen_list[0..n_full],
            qsa_nnew_list[0..n_full],
            n_full,
            k_commit,
            qsa_hd,
            ratio,
            qsa_rope_dim,
        );
        if (any_qsa_work) enc.memoryBarrierBuffers();

        // MTP head commit (fast copy from `src_bank` on keep; normal commit + draft chain on bootstrap).
        const vocab: i32 = @intCast(self.cfg.vocab_size);
        var logits_row0 = try qs.Tensor.initContiguous(
            sl.logits_f32.mtlBuf(),
            sl.logits_f32.byteOffset(),
            sl.logits_f32.hostPtr(),
            &.{ 1, vocab },
            .float32,
        );
        logits_row0.owner = sl.logits_f32.owner;

        var mtp_commit_cursor: spec_decode.MtpCursorState = undefined;
        if (is_keep) {
            mtp_commit_cursor = try drafter_mtp.encodeMtpCommitFromLazy(
                dev,
                fc_cache,
                enc,
                &sc_cur,
                &self.weights.mtp.?,
                self.cfg,
                ms_live,
                src_bank,
                accepted,
                base_pos,
            );
            enc.memoryBarrierBuffers();
            sc_cur.rewind(post_stage_off);
        } else {
            mtp_commit_cursor = try drafter_mtp.encodeMtpCommit(
                dev,
                fc_cache,
                enc,
                &sc_cur,
                boot_mtp_host_opt.?,
                &self.weights,
                &self.weights.mtp.?,
                self.cfg,
                ms_live,
                accepted,
                verified_tokens,
                vc.verify_h_stream,
                base_pos,
            );
            enc.memoryBarrierBuffers();
            var draft_sc = drafter_mtp.ScratchCursor.fromArenaAt(verify_arena, post_stage_off).withFormTable(self.formTablePtr());
            var mtp_next = ms_live.*;
            mtp_next.applyCursorState(mtp_commit_cursor);
            const boot_dh = boot_dh_opt.?;
            try drafter_mtp.encodeMtpDraftChain(
                dev,
                fc_cache,
                enc,
                &draft_sc,
                boot_dh,
                &self.weights,
                &self.weights.mtp.?,
                self.cfg,
                self.active_route,
                &mtp_next,
                logits_row0,
                cap,
                self.speedBorders(),
            );
            if (draft_sc.high_water > sc_cur.high_water) sc_cur.high_water = draft_sc.high_water;
            const pos_base_u: u32 = if (mtp_commit_cursor.head_pos_base >= 0) @intCast(mtp_commit_cursor.head_pos_base) else 1;
            mtp_commit_cursor.draft_pos0 = pos_base_u + mtp_commit_cursor.head_seq_offset;
            mtp_commit_cursor.draft_k0_valid = true;
            enc.memoryBarrierBuffers();
            // Copy bootstrap draft IDs + nonfinite flag into `src_bank` so `V_1` and `D_1`
            // share the exact same steady-state buffer contract.
            try qs_ops.ops.copyStrided(dev, pcache, enc, boot_dh.draft_ids_gpu, verify_ids_view);
            try qs_ops.ops.copyStrided(dev, pcache, enc, boot_dh.nonfinite_flag, src_bank.draft_nonfinite);
            enc.memoryBarrierBuffers();
        }

        // Target verify `V_{N+1}` directly consuming `src_bank.draft_ids[0..1+cap]`.
        var verify_tel: telemetry_mod.CallTelemetry = .{};
        const lazy_lm_mode = try forward_dataflow.requireBf16LmHeadOutputMode(self.weights.lm_head, m_verify, null);
        const verify_meta = try forward_dataflow.encodeForwardStepIntoEncoder(
            dev,
            fc_cache,
            enc,
            &self.ctx,
            &v_step,
            false,
            verify_arena,
            &prep,
            &self.weights,
            self.cfg,
            self.active_route,
            .tree_verify,
            null,
            &preview_sl,
            lazy_lm_mode,
            &verify_tel,
        );
        try prep.plan.expected_calls.verify(&verify_tel);
        for (0..telemetry_mod.NUM_OPS) |oi| {
            const c = verify_tel.counts[oi].load(.monotonic);
            if (c > 0) telemetry.recordN(@fromBackingInt(@intCast(oi)), c);
        }
        enc.memoryBarrierBuffers();
        const logits_bf16 = verify_meta.logits_bf16 orelse return error.InvalidShape;
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteBf16(dev, pcache, enc, .{
            .logits = logits_bf16,
            .part_val = cur_bank.part_val,
            .part_idx = cur_bank.part_idx,
            .out_ids = cur_bank.verify_argmax,
            .nonfinite_flag = cur_bank.verify_nonfinite,
            .dst_offset = 0,
            .suppress_mask = self.weights.suppressMaskGpuOpt(),
        });
        if (sc_cur.high_water > verify_arena.offset) {
            verify_arena.offset = sc_cur.high_water;
            if (verify_arena.offset > verify_arena.high_water) verify_arena.high_water = verify_arena.offset;
        }
        const encode_v_ms = gpu_step.elapsedMs(t_start_ns, gpu_step.monotonicNowNs());
        try v_step.commitAsyncFinal();

        // ── Queue `D_{N+1}` onto the SAME FIFO queue immediately after `V_{N+1}` ──
        var next_lazy_opt: ?PendingMtpLazy = null;
        if (next_lazy_eligible) {
            var next_mtp = ms_live.*;
            next_mtp.applyCursorState(mtp_commit_cursor);
            const draft_arena = &self.mtp_draft_arenas[cur_bank_idx].?;
            try draft_arena.reset();
            @memcpy(cur_bank.eos_ids.hostSlice(u32).?[0..end_tokens.len], @as([]const u32, @ptrCast(end_tokens)));
            cur_bank.draft_nonfinite.hostSlice(u32).?[0] = 0;

            var d_step = try gpu_step.StepScope.begin(&self.ctx, draft_arena);
            errdefer d_step.abort();
            var d_sc = drafter_mtp.ScratchCursor.fromArena(draft_arena).withFormTable(self.formTablePtr());

            // Row 0 of Round `N+1`'s MTP observe: already computed in the previous draft step 0!
            const hd: u32 = self.cfg.head_dim;
            var row0_k: qs.Tensor = undefined;
            var row0_v: qs.Tensor = undefined;
            var row0_kraw: qs.Tensor = undefined;
            if (prev_pending_opt) |pp| {
                const off_kv_b: usize = @as(usize, pp.prev_active_len) * @as(usize, hd) * 2;
                row0_k = try src_bank.nk.advanceBytes(off_kv_b);
                row0_k.shape[2] = 1;
                row0_v = try src_bank.nv.advanceBytes(off_kv_b);
                row0_v.shape[2] = 1;
                const off_kr_b: usize = @as(usize, pp.prev_active_len) * @as(usize, qsa_hd) * 2;
                row0_kraw = try forward_dataflow.viewAs(try src_bank.kraw.advanceBytes(off_kr_b), &.{ 1, @intCast(qsa_hd) }, .bfloat16);
            } else {
                row0_k = ms_live.draft_k;
                row0_k.shape[2] = 1;
                row0_v = ms_live.draft_v;
                row0_v.shape[2] = 1;
                row0_kraw = try forward_dataflow.viewAs(ms_live.draft_kraw, &.{ 1, @intCast(qsa_hd) }, .bfloat16);
            }

            try drafter_mtp.encodeMtpLazyPreDraftSparse(
                dev,
                fc_cache,
                &d_step.enc,
                &d_sc,
                &self.weights,
                &self.weights.mtp.?,
                self.cfg,
                self.active_route,
                &next_mtp,
                cur_bank,
                row0_k,
                row0_v,
                row0_kraw,
                vc.verify_h_stream,
                src_bank.draft_ids,
                cur_bank.verify_argmax,
                cur_bank.verify_nonfinite,
                @intCast(end_tokens.len),
                m_verify,
                cap,
                logits_row0,
                self.speedBorders(),
            );
            if (d_sc.high_water > draft_arena.offset) {
                draft_arena.offset = d_sc.high_water;
                if (draft_arena.offset > draft_arena.high_water) draft_arena.high_water = draft_arena.offset;
            }
            try d_step.commitAsyncFinal();
            self.mtp_lazy_built += 1;
            next_lazy_opt = .{
                .slot = slot,
                .bank_idx = cur_bank_idx,
                .draft_step = d_step,
                .prev_active_len = m_verify,
                .d_next = cap,
                .p0_at_submit = next_mtp.head_seq_offset,
                .base_pos_at_submit = next_kv_pos,
            };
        } else if (draft_ahead and preview_mtp.head_seq_offset >= self.cfg.qsa.budget + ratio) {
            self.mtp_lazy_boundary_refused += 1;
        }
        if (is_keep) self.mtp_lazy_kept += 1;

        return .{
            .slot = slot,
            .is_keep = is_keep,
            .src_bank_idx = src_bank_idx,
            .cur_bank_idx = cur_bank_idx,
            .n_draft = cap,
            .root_token = next_root_token,
            .accepted = accepted,
            .k_commit = k_commit,
            .base_pos = base_pos,
            .n_full = n_full,
            .pending_nb = pending_nb,
            .pending_tl = pending_tl,
            .end_tokens = end_tokens,
            .ple_conv_committed = ple_conv_committed,
            .mtp_commit_cursor = mtp_commit_cursor,
            .verify_meta = verify_meta,
            .verify_step = v_step,
            .prev_lazy_step = if (prev_pending_opt) |pp| pp.draft_step else null,
            .next_lazy = next_lazy_opt,
            .t_start_ns = t_start_ns,
            .encode_ms = encode_v_ms,
            .rt0 = rt0,
        };
    }

    /// Awaits `V_{N+1}` (leaving `D_{N+1}` running on GPU!), retires `D_N`, finalizes Round `N`'s
    /// live slot cursors, and applies `#237` B1 finiteness rules before returning Round `N+1`'s
    /// `(draft_tokens, verify_argmax)` to the engine.
    pub fn finishMtpLazyVerify(
        self: *MetalExecutor,
        sub_in: SubmittedMtpLazyVerify,
        verified_tokens: []const u32,
        out_next_draft: []u32,
        out_next_verify_argmax: []u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *const telemetry_mod.CallTelemetry,
    ) ExecutorError!GreedySpecRoundResult {
        var sub = sub_in;
        const tm = sub.verify_step.waitSubmitted() catch |err| {
            if (sub.prev_lazy_step) |*ps| _ = ps.waitSubmitted() catch {};
            if (sub.next_lazy) |*nl| _ = nl.draft_step.waitSubmitted() catch {};
            self.pending_mtp_lazy = null;
            return err;
        };
        // On keep, `C_N` and `V_{N+1}` consumed `D_N`'s outputs; propagate any `D_N` GPU error.
        if (sub.prev_lazy_step) |*ps| {
            if (sub.is_keep) {
                _ = ps.waitSubmitted() catch |err| {
                    if (sub.next_lazy) |*nl| _ = nl.draft_step.waitSubmitted() catch {};
                    self.pending_mtp_lazy = null;
                    return err;
                };
            } else {
                _ = ps.waitSubmitted() catch {};
            }
        }

        const sl = self.slotStatePtr(sub.slot) orelse return error.InvalidSlot;
        const vc = &sl.verify_capture.?;
        const lazy_bufs = &sl.mtp_lazy.?;
        const src_bank = &lazy_bufs.banks[sub.src_bank_idx];
        const cur_bank = &lazy_bufs.banks[sub.cur_bank_idx];
        const m_verify: usize = 1 + @as(usize, sub.n_draft);

        // Fail-closed check: on keep, GPU verdict in `D_N` MUST match host `(accepted, root_token)`
        // and MUST NOT have aborted; otherwise `C_N`/`V_{N+1}` verified the wrong root/stream.
        if (sub.is_keep) {
            const ctrl = src_bank.ctrl.hostSlice(i32) orelse {
                if (sub.next_lazy) |*nl| _ = nl.draft_step.waitSubmitted() catch {};
                self.pending_mtp_lazy = null;
                return error.LazyVerdictMismatch;
            };
            if (ctrl[132] != 0 or
                ctrl[128] != @as(i32, @intCast(sub.accepted)) or
                ctrl[130] != @as(i32, @intCast(sub.root_token)))
            {
                if (sub.next_lazy) |*nl| _ = nl.draft_step.waitSubmitted() catch {};
                self.pending_mtp_lazy = null;
                return error.LazyVerdictMismatch;
            }
        }

        // Check Round `N+1` finiteness & token ID bounds (`#237` B1 rule: Round `N+1` NEVER fails Round `N`).
        const ids_s = src_bank.draft_ids.hostSlice(i32);
        const vam_s = cur_bank.verify_argmax.hostSlice(i32);
        const next_ok = blk_ok: {
            if (ids_s == null or vam_s == null) break :blk_ok false;
            if (src_bank.draft_nonfinite.hostSlice(u32).?[0] != 0) break :blk_ok false;
            if (cur_bank.verify_nonfinite.hostSlice(u32).?[0] != 0) break :blk_ok false;
            if (ids_s.?.len < m_verify or out_next_draft.len < sub.n_draft) break :blk_ok false;
            if (vam_s.?.len < m_verify or out_next_verify_argmax.len < m_verify) break :blk_ok false;
            gpu_token_ids.check(ids_s.?[1..m_verify], self.cfg.vocab_size) catch break :blk_ok false;
            gpu_token_ids.check(vam_s.?[0..m_verify], self.cfg.vocab_size) catch break :blk_ok false;
            gpu_token_ids.read(ids_s.?[1..m_verify], self.cfg.vocab_size, out_next_draft) catch break :blk_ok false;
            gpu_token_ids.read(vam_s.?[0..m_verify], self.cfg.vocab_size, out_next_verify_argmax) catch break :blk_ok false;
            break :blk_ok true;
        };

        var mtp_cur = sub.mtp_commit_cursor;
        if (!next_ok) mtp_cur.draft_k0_valid = false;
        try finalizeCommitSlotCursors(
            sl,
            vc,
            mtp_cur,
            null,
            null,
            sub.base_pos,
            sub.k_commit,
            sub.n_full,
            sub.pending_nb[0..sub.n_full],
            sub.pending_tl[0..sub.n_full],
            sub.ple_conv_committed,
            ple_ngram,
            verified_tokens,
            false,
        );

        if (!next_ok) {
            if (sub.next_lazy) |*nl| _ = nl.draft_step.waitSubmitted() catch {};
            self.pending_mtp_lazy = null;
            return .{ .n_draft = 0, .receipt = null };
        }

        const next_kv_pos: u32 = sub.base_pos + sub.k_commit;
        vc.active_len = @intCast(m_verify);
        vc.active_kv_pos = next_kv_pos;
        vc.active_tokens = @splat(0);
        vc.active_tokens[0] = sub.root_token;
        for (0..sub.n_draft) |di| vc.active_tokens[1 + di] = out_next_draft[di];
        vc.gdn_full_accept_valid = sub.verify_meta.vc_gdn_full_accept;
        vc.gdn_replay_valid = sub.verify_meta.vc_gdn_replay_valid;
        vc.dflash2_captured_rows = 0;

        if (sub.next_lazy) |*nl| {
            if (spec_decode.verifyLinearGreedy(
                sub.root_token,
                out_next_draft[0..sub.n_draft],
                out_next_verify_argmax[0..m_verify],
                sub.end_tokens,
            )) |exp_v| {
                nl.has_expected_verdict = true;
                nl.expected_accepted = exp_v.accepted;
                nl.expected_root = exp_v.bonus_token;
            } else |_| {
                nl.has_expected_verdict = false;
            }
        }
        self.pending_mtp_lazy = sub.next_lazy;
        self.fused_commit_draft_rounds += 1;

        const rcpt: gpu_step.StepReceipt = .{
            .active_route = self.active_route,
            .command_buffers = sub.verify_step.total_cbs,
            .host_sync_drains = 0,
            .gpu_elapsed_ms = tm.elapsedMs(),
            .encode_elapsed_ms = sub.encode_ms,
            .wall_elapsed_ms = gpu_step.elapsedMs(sub.t_start_ns, gpu_step.monotonicNowNs()),
            .total_kernel_calls = telemetry.total(),
            .max_inflight = sub.verify_step.max_inflight,
            .cap_waits = sub.verify_step.cap_waits,
        };
        self.last_receipt = rcpt;
        self.logStepTiming(
            if (sub.is_keep) "commit_mtp_lazy_keep" else "commit_mtp_lazy_boot",
            m_verify,
            next_kv_pos,
            true,
            rcpt,
            sub.rt0,
        );
        return .{ .n_draft = sub.n_draft, .receipt = rcpt };
    }

    /// Pipelined sparse oQ4e 1-round-ahead lazy MTP pre-draft entry point.
    /// Falls back seamlessly to `commitAndDraftVerifyNextMtp` when not sparse-eligible.
    pub fn commitAndDraftVerifyNextMtpLazy(
        self: *MetalExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        accepted_path_opt: ?[]const u32,
        next_root_token: u32,
        next_max_draft: u32,
        end_tokens: []const i32,
        allow_lazy_predraft: bool,
        out_next_draft: []u32,
        out_next_verify_argmax: []u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!GreedySpecRoundResult {
        if (try self.submitMtpLazyCommitAndNext(
            slot,
            accepted,
            verified_tokens,
            accepted_path_opt,
            next_root_token,
            next_max_draft,
            end_tokens,
            allow_lazy_predraft,
            out_next_draft.len,
            out_next_verify_argmax.len,
            ple_ngram,
            telemetry,
        )) |sub| {
            return self.finishMtpLazyVerify(
                sub,
                verified_tokens,
                out_next_draft,
                out_next_verify_argmax,
                ple_ngram,
                telemetry,
            );
        }
        return self.commitAndDraftVerifyNextMtp(
            slot,
            accepted,
            verified_tokens,
            accepted_path_opt,
            next_root_token,
            next_max_draft,
            out_next_draft,
            out_next_verify_argmax,
            ple_ngram,
            telemetry,
        );
    }

    const FusedNextDraftRequest = union(enum) {
        dflash2_tree: struct {
            root_token: u32,
            max_draft: u32,
            end_tokens: []const i32,
        },
        mtp_chain: struct {
            root_token: u32,
            max_draft: u32,
            out_draft_tokens: []u32,
        },
        mtp_chain_verify: struct {
            root_token: u32,
            max_draft: u32,
            out_draft_tokens: []u32,
            out_verify_argmax: []u32,
        },
    };

    const FusedCommitResult = union(enum) {
        none,
        dflash2_tree: spec_tree.SpecTree,
        mtp_draft_count: u32,
        mtp_verify: GreedySpecRoundResult,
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

    const StagedNextMtpDraft = struct {
        n_draft: u32,
        expected_head_pos_base: i32,
        expected_head_seq_offset: u32,
        host: drafter_mtp.MtpDraftChainHost,
        out_draft_tokens: []u32,
    };

    const StagedNextMtpVerify = struct {
        n_draft: u32,
        root_token: u32,
        expected_head_pos_base: i32,
        expected_head_seq_offset: u32,
        host: drafter_mtp.MtpDraftChainHost,
        verify_argmax_gpu: qs.Tensor,
        verify_nonfinite_flag: qs.Tensor,
        stage_prefix_bytes: u64,
        prep: forward_dataflow.PreparedForwardStep,
        out_draft_tokens: []u32,
        out_verify_argmax: []u32,
    };

    pub const CommitProfileMode = enum { off, summary, phases };

    fn readVerifyProfileEnabled() bool {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_VERIFY_PROFILE") orelse return false;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        return s.len > 0 and !std.mem.eql(u8, s, "0");
    }

    fn readCommitProfileMode() CommitProfileMode {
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
    ) ExecutorError!FusedCommitResult {
        self.discardPendingMtpLazyForSlot(slot);
        const sl = self.slotStatePtr(slot) orelse return error.InvalidSlot;
        const vc = &sl.verify_capture.?;
        try self.takeQsaRows(vc);
        const k_commit: u32 = accepted + 1;
        const base_pos: u32 = vc.active_kv_pos;
        const active_len: u32 = vc.active_len;
        const is_seq_prefix = spec_decode.isSequentialPrefix(path);

        const gdn_alt = sl.gdn_states_alt orelse return error.NoActiveVerifyCapture;
        const conv_alt = sl.gdn_conv_states_alt orelse return error.NoActiveVerifyCapture;
        // The next check, or the replay, brings accepted rows in a line into the state.
        if (vc.gdn_in_rounds and !is_seq_prefix) return error.VerifyUnsupported;
        const need_gdn_replay = !vc.gdn_in_rounds and (!vc.gdn_full_accept_valid or !is_seq_prefix or k_commit < active_len);

        const dev = self.ctx.dev;
        const pcache = &self.ctx.pipelines;
        const scratch = &self.scratch_arena;
        if (self.dflash2 != null) {
            if (self.dflash2Slot(slot)) |ds_chk| {
                if (ds_chk.pending_append_rows > 0) {
                    try self.flushPendingDFlash2AppendSync(slot);
                }
            }
        }
        const prof_mode = self.commit_profile_mode;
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
            if (sl.activePleConvState()) |pcs| {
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
            break :blk_mh .{
                .tok_ids = try scratch.allocTensor(&.{@intCast(k_commit)}, .int32),
                .ones_lr = try scratch.allocTensor(&.{ @intCast(k_commit), lr }, .bfloat16),
                .two_s = try scratch.allocTensor(&.{1}, .bfloat16),
            };
        } else null;

        var expected_df2_plan_opt: ?drafter_dflash2.DFlash2SlotState.RingWritePlan = null;
        const df2_ctx_pos_opt: ?qs.Tensor = if (self.dflash2 != null and self.dflash2Slot(slot) != null and vc.dflash2_num_taps > 0) blk_dfp: {
            const ds = self.dflash2Slot(slot).?;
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

        // Pre-compute post-commit QSA block/tail cursors and PLE conv commit flag on CPU so
        // fused `.mtp_chain_verify` can prepare Round `N+1` verify against exact post-commit cursors
        // BEFORE opening the Metal CommandBuffer (zero GPU/CPU races).
        var pending_nb: [128]u32 = @splat(0);
        var pending_tl: [128]u32 = @splat(0);
        var full_layers: [128]*const model_weights.FullAttnTensorBlock = undefined;
        var qsa_nnew_list: [128]u32 = @splat(0);
        var qsa_rem_list: [128]u32 = @splat(0);
        var qsa_tlen_list: [128]u32 = @splat(0);
        const ratio: u32 = @max(self.cfg.qsa.compress_ratio, 1);
        const qsa_hd: u32 = @max(self.cfg.qsa.head_dim, 128);
        const qsa_rope_dim: u32 = @min(self.cfg.rotaryDims(), qsa_hd);
        var n_full: usize = 0;
        var any_qsa_concat = false;
        var any_qsa_new = false;
        var any_qsa_rem = false;
        for (self.weights.layers) |*lw| {
            if (lw.attn != .full) continue;
            full_layers[n_full] = &lw.attn.full;
            const t_len = sl.qsa_k_tail_lens[n_full];
            const cat_len = t_len + k_commit;
            const n_new = cat_len / ratio;
            const rem = cat_len % ratio;
            const pool_cap: u32 = @intCast(sl.qsa_k_pools[n_full].shape[0]);
            const n_new_clamped: u32 = if (sl.qsa_nb_cached[n_full] < pool_cap) @min(n_new, pool_cap - sl.qsa_nb_cached[n_full]) else 0;
            qsa_tlen_list[n_full] = t_len;
            qsa_nnew_list[n_full] = n_new_clamped;
            qsa_rem_list[n_full] = rem;
            pending_nb[n_full] = sl.qsa_nb_cached[n_full] + n_new_clamped;
            pending_tl[n_full] = rem;
            if (t_len > 0) any_qsa_concat = true;
            if (n_new_clamped > 0) any_qsa_new = true;
            if (rem > 0) any_qsa_rem = true;
            n_full += 1;
        }
        const ple_conv_will_commit = (sl.activePleConvState() != null and vc.ple_conv_cat != null);

        var staged_next_opt: ?StagedNextDraft = null;
        var staged_next_mtp_opt: ?StagedNextMtpDraft = null;
        var staged_next_mtp_verify_opt: ?StagedNextMtpVerify = null;
        var preview_nb_buf: [128]u32 = @splat(0);
        var preview_tl_buf: [128]u32 = @splat(0);
        var preview_q_len_buf: [128]u32 = @splat(0);
        var preview_sl: forward_dataflow.SlotDataflowState = undefined;
        if (next_draft_opt) |nd| switch (nd) {
            .dflash2_tree => |dt| {
                const dw = &self.dflash2.?;
                const ds = self.dflash2Slot(slot).?;
                const next_kv_pos: u32 = base_pos + k_commit;
                const avail_next_draft: u32 = self.context_window -| (next_kv_pos + 1);
                const max_draft_clamped: u32 = @min(dt.max_draft, @min(spec_decode.MAX_DRAFT_TOKENS, avail_next_draft));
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
                    dids[0] = @intCast(dt.root_token);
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
            },
            .mtp_chain => |mt| {
                if (sl.mtp) |*ms| {
                    if (self.weights.mtp != null and vc.has_verify_h_stream) {
                        const next_kv_pos: u32 = base_pos + k_commit;
                        const avail_next_draft: u32 = self.context_window -| (next_kv_pos + 1);
                        const max_at_pos: u32 = self.maxDraftAt(next_kv_pos);
                        const cap: u32 = @min(
                            mt.max_draft,
                            @min(
                                spec_decode.MAX_DRAFT_TOKENS,
                                @min(avail_next_draft, @min(max_at_pos, @as(u32, @intCast(mt.out_draft_tokens.len)))),
                            ),
                        );
                        const next_verify_ok = if (cap > 0)
                            (if (self.checkVerifyAt(next_kv_pos, 1 + cap)) |_| true else |_| false)
                        else
                            false;
                        if (next_verify_ok) {
                            var preview_ms = ms.*;
                            const pred_pos_base: i32 = if (ms.head_seq_offset == 0 and ms.head_pos_base < 0)
                                @intCast(base_pos)
                            else
                                ms.head_pos_base;
                            const pred_seq_offset: u32 = ms.head_seq_offset + k_commit;
                            preview_ms.head_pos_base = pred_pos_base;
                            preview_ms.head_seq_offset = pred_seq_offset;

                            const dh = try drafter_mtp.stageMtpDraftChainHost(
                                scratch,
                                self.cfg,
                                &preview_ms,
                                mt.root_token,
                                cap,
                                1,
                            );
                            staged_next_mtp_opt = .{
                                .n_draft = cap,
                                .expected_head_pos_base = pred_pos_base,
                                .expected_head_seq_offset = pred_seq_offset,
                                .host = dh,
                                .out_draft_tokens = mt.out_draft_tokens,
                            };
                        }
                    }
                }
            },
            .mtp_chain_verify => |mv| {
                if (sl.mtp) |*ms| {
                    const cached_ple = self.cfg.has_ple and self.weights.ple_table == null and self.ple_disk != null;
                    if (!cached_ple and self.weights.mtp != null and vc.has_verify_h_stream) {
                        const next_kv_pos: u32 = base_pos + k_commit;
                        const cap: u32 = self.resolveNextMtpVerifyCap(
                            next_kv_pos,
                            mv.max_draft,
                            mv.out_draft_tokens.len,
                            mv.out_verify_argmax.len,
                        );
                        const next_verify_ok = if (cap > 0)
                            (if (self.checkVerifyAt(next_kv_pos, 1 + cap)) |_| true else |_| false)
                        else
                            false;
                        if (next_verify_ok) {
                            const m_verify: u32 = 1 + cap;
                            var preview_ms = ms.*;
                            const pred_pos_base: i32 = if (ms.head_seq_offset == 0 and ms.head_pos_base < 0)
                                @intCast(base_pos)
                            else
                                ms.head_pos_base;
                            const pred_seq_offset: u32 = ms.head_seq_offset + k_commit;
                            preview_ms.head_pos_base = pred_pos_base;
                            preview_ms.head_seq_offset = pred_seq_offset;

                            const dh = try drafter_mtp.stageMtpDraftChainHost(
                                scratch,
                                self.cfg,
                                &preview_ms,
                                mv.root_token,
                                cap,
                                m_verify,
                            );
                            const verify_argmax_gpu = try scratch.allocTensor(&.{@intCast(m_verify)}, .int32);
                            const verify_nonfinite_flag = try scratch.allocTensor(&.{1}, .uint32);
                            verify_nonfinite_flag.hostSlice(u32).?[0] = 0;

                            const n_q = @min(sl.qsa_k_pool_q_len.len, preview_q_len_buf.len);
                            @memcpy(preview_q_len_buf[0..n_q], sl.qsa_k_pool_q_len[0..n_q]);
                            preview_sl = sl.*;
                            preview_sl.qsa_nb_cached = preview_nb_buf[0..n_full];
                            preview_sl.qsa_k_tail_lens = preview_tl_buf[0..n_full];
                            preview_sl.qsa_k_pool_q_len = preview_q_len_buf[0..n_q];
                            var all_alt_p: [forward_dataflow.SlotDataflowState.MAX_GDN_LAYERS]bool = @splat(true);
                            const next_ple_prev_opt: ?[8]u32 = if (ple_ngram) |nh|
                                advancePlePrevToks(sl.ple_prev_toks, sl.ple_prev_valid, nh, verified_tokens)
                            else
                                null;
                            preview_sl.applyStepCursors(.{
                                .next_kv_pos = next_kv_pos,
                                .gdn_wrote_alt = all_alt_p[0..@min(sl.gdn_states.len, all_alt_p.len)],
                                .qsa = .{
                                    .nb_cached = pending_nb[0..n_full],
                                    .tail_lens = pending_tl[0..n_full],
                                    .pool_q_len = null,
                                },
                                .ple_conv_updated = ple_conv_will_commit,
                                .ple_prev_toks = next_ple_prev_opt,
                            });

                            var ple_prev_hist_opt: ?qs.Tensor = null;
                            if (ple_ngram) |nh| {
                                if (self.cfg.has_ple and self.weights.ple_table != null and nh.n_heads > 0 and nh.ngram_size >= 2 and nh.ngram_size <= ple_hash.MAX_NGRAM_SIZE) {
                                    const ctx_len: usize = @intCast(nh.ngram_size - 1);
                                    const ph = try scratch.allocTensor(&.{ 1, @intCast(ctx_len) }, .uint32);
                                    const ph_s = ph.hostSlice(u32).?;
                                    for (0..ctx_len) |k| ph_s[k] = preview_sl.ple_prev_toks[k];
                                    ple_prev_hist_opt = ph;
                                }
                            }

                            const stage_prefix_bytes: u64 = @intCast(scratch.offset);
                            const dev_in: forward_dataflow.DeviceVerifyInput = .{
                                .ids_i32 = dh.draft_ids_gpu,
                                .ple_prev_hist = ple_prev_hist_opt,
                            };
                            var prep = try forward_dataflow.prepareForwardStepTreeWithCachedPle(
                                dev,
                                scratch,
                                &self.weights,
                                self.cfg,
                                self.active_route,
                                .tree_verify,
                                null,
                                dev_in,
                                null,
                                &preview_sl,
                                true,
                                null,
                                null,
                                ple_ngram,
                                self.hint4l_thresholds,
                            );
                            prep.form_table = if (self.form_table) |*ft| ft else null;
                            prep.speed_borders = self.speedBorders();
                            staged_next_mtp_verify_opt = .{
                                .n_draft = cap,
                                .root_token = mv.root_token,
                                .expected_head_pos_base = pred_pos_base,
                                .expected_head_seq_offset = pred_seq_offset,
                                .host = dh,
                                .verify_argmax_gpu = verify_argmax_gpu,
                                .verify_nonfinite_flag = verify_nonfinite_flag,
                                .stage_prefix_bytes = stage_prefix_bytes,
                                .prep = prep,
                                .out_draft_tokens = mv.out_draft_tokens,
                                .out_verify_argmax = mv.out_verify_argmax,
                            };
                        }
                    }
                }
            },
        };

        // All transient GPU allocations begin strictly AFTER all host-staged inputs & outputs
        // (and after Round `N+1` verify's `PHASE_PERSISTENT` region when `.mtp_chain_verify` is active).
        const t_stage_end_ns = gpu_step.monotonicNowNs();
        const cpu_stage_ms = gpu_step.elapsedMs(t_start_ns, t_stage_end_ns);
        const transient_base: usize = if (staged_next_mtp_verify_opt) |smv| smv.prep.sc.persistent_end else scratch.offset;
        var sc_cur = drafter_mtp.ScratchCursor.fromArenaAt(scratch, transient_base).withFormTable(self.formTablePtr());
        const post_stage_off = sc_cur.offset;

        var step = try gpu_step.StepScope.begin(&self.ctx, scratch);
        step.track_inflight = if (staged_next_mtp_verify_opt) |smv| self.willLogStepTiming(1 + smv.n_draft) else false;
        errdefer step.abort();
        var enc = &step.enc;

        var pt_gdn: PhaseSplitTiming = .{};
        var pt_kv_ple: PhaseSplitTiming = .{};
        var pt_qsa: PhaseSplitTiming = .{};
        var pt_df2_app: PhaseSplitTiming = .{};
        var pt_df2_5l: PhaseSplitTiming = .{};
        var pt_df2_sel: PhaseSplitTiming = .{};
        var t_phase0_ns = gpu_step.monotonicNowNs();

        // Unified single-wave QSA pool prep + in-place tail update across all Full-Attn layers.
        const use_unified_qsa_pool_tail = canUseUnifiedQsaPoolTail(
            sl,
            qsa_tlen_list[0..n_full],
            qsa_nnew_list[0..n_full],
            n_full,
            k_commit,
            ratio,
        );
        // When a non-oQ4e DFlash2 selector draft is chained onto this commit (and phase profiling is
        // off), defer independent GDN replay + unified QSA pool+tail into Selector Head's 3 waves
        // so Commit CB 0 finishes right after `encodeAppendContext` and GDN/QSA overlap Q2 LM-head,
        // 7-TG rerank, and 7-TG edges_probs in CB 1.
        const defer_commit_into_df2 = staged_next_opt != null and
            prof_mode != .phases and
            self.active_route != .oq4e and
            use_unified_qsa_pool_tail;

        // ── Wave 1 (ALL INDEPENDENT — ONE SINGLE CONCURRENT WAVE, ZERO INTERMEDIATE BARRIERS) ──
        // Runs concurrently:
        //   1) 30 GDN `encodeDecodeReplay` dispatches (or deferred to Selector Head when `defer_commit_into_df2`)
        //   2) 10 Full-Attn `encodeKvPathGatherAppend` (writes K+V directly into `kv_caches` at
        //      `base_pos+pi` AND gathers contiguous `kraw_dst` in 1 dispatch/layer; or direct
        //      `kvAppendPairBf16` when `is_seq_prefix and k_commit == active_len`)
        //   3) 1 PLE rolling conv state `encodeRowGatherBf16` (or contiguous `copyStrided`)
        //   4) 1 `verify_h_stream` / 5 DFlash2 tap `encodeRowGatherBf16` dispatches (when `!is_seq_prefix`)
        if (need_gdn_replay and !defer_commit_into_df2) {
            if (self.active_route == .oq4e) {
                if (!is_seq_prefix) return error.VerifyUnsupported;
                try self.encodeCommitOq4eGdnReplayWave(dev, pcache, enc, &sc_cur, sl, vc, gdn_alt, conv_alt, k_commit);
            } else {
                try encodeGdnDecodeReplayRange(
                    dev,
                    pcache,
                    enc,
                    sl,
                    vc,
                    gdn_alt,
                    conv_alt,
                    @intCast(active_len),
                    path_t_opt.?,
                    n_path_t_opt.?,
                    conv_rows_t_opt.?,
                    0,
                    sl.gdn_states.len,
                );
            }
        }
        if (prof_mode == .phases) {
            try finishProfilePhase(&step, &self.ctx, &t_phase0_ns, &pt_gdn, true);
            enc = &step.enc;
        }

        // 2. Full-Attention KV + kraw gather (10 layers, 1 dispatch/layer in Wave 1):
        var kraw_list: [128]qs.Tensor = undefined;
        var qsa_cat_list: [128]qs.Tensor = undefined;
        const hkv: i32 = @intCast(self.cfg.num_key_value_heads);
        const hd: i32 = @intCast(self.cfg.head_dim);
        const active_i: i32 = @intCast(vc.active_len);
        const k_i: i32 = @intCast(k_commit);
        var fi: usize = 0;
        var wave1_wrote_kraw = false;
        for (self.weights.layers) |*lw| {
            if (lw.attn != .full) continue;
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
                try qs_ops.ops.kvAppendPairBf16(dev, pcache, enc, ck, cv, sl.kv_k_caches[fi], sl.kv_v_caches[fi], base_pos);
                var kraw_v = try qs.Tensor.initContiguous(vc.attn_cand_kraw[fi].mtlBuf(), vc.attn_cand_kraw[fi].byteOffset(), vc.attn_cand_kraw[fi].hostPtr(), &.{ k_i, @intCast(qsa_hd) }, .bfloat16);
                kraw_v.owner = vc.attn_cand_kraw[fi].owner;
                kraw_list[fi] = kraw_v;
            }
            fi += 1;
        }
        const post_kraw_off = sc_cur.offset;

        // 3. PLE rolling conv state (Layer 1) concurrently in Wave 1 (1 dispatch for both linear & branching!).
        var ple_conv_committed = false;
        if (is_seq_prefix) {
            ple_conv_committed = try encodeCommitPleConvSeq(dev, pcache, enc, sl, vc, k_commit);
        } else if (sl.activePleConvState()) |pcs| {
            if (vc.ple_conv_cat) |pcat| {
                const state_len: usize = @intCast(pcs.shape[1]);
                const c_tot: usize = @intCast(pcs.shape[2]);
                var pcat_2d = try qs.Tensor.initContiguous(pcat.mtlBuf(), pcat.byteOffset(), pcat.hostPtr(), &.{ @intCast(state_len + vc.active_len), @intCast(c_tot) }, .bfloat16);
                pcat_2d.owner = pcat.owner;
                var pcs_2d = try qs.Tensor.initContiguous(pcs.mtlBuf(), pcs.byteOffset(), pcs.hostPtr(), &.{ @intCast(state_len), @intCast(c_tot) }, .bfloat16);
                pcs_2d.owner = pcs.owner;
                _ = try qwen4_model.dispatch.encodeRowGatherBf16(dev, pcache, enc, .{
                    .src = pcat_2d,
                    .row_idx = ple_rows_t_opt.?,
                    .dst = pcs_2d,
                    .src_rows = @intCast(state_len + vc.active_len),
                    .n_rows = @intCast(state_len),
                    .width = @intCast(c_tot),
                });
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
                .src_rows = vc.active_len,
                .n_rows = k_commit,
                .width = @intCast(kh),
            });
            mtp_h_stream_use = gathered_h;
            wave1_wrote_drafter = true;
        }
        var df2_taps_gathered: [spec_decode.MAX_DFLASH2_TAPS]qs.Tensor = undefined;
        var df2_taps_use: []const qs.Tensor = vc.checkedTaps();
        if (!is_seq_prefix and df2_ctx_pos_opt != null) {
            const dw = &self.dflash2.?;
            const h_dim: i32 = @intCast(dw.config.hidden_size);
            for (0..dw.config.num_target_layers) |ti| {
                const g_tap = try sc_cur.allocTensor(&.{ k_i, h_dim }, .bfloat16);
                const src_tap = vc.checkedTaps()[ti];
                var src_2d = try qs.Tensor.initContiguous(src_tap.mtlBuf(), src_tap.byteOffset(), src_tap.hostPtr(), &.{ active_i, h_dim }, .bfloat16);
                src_2d.owner = src_tap.owner;
                _ = try qwen4_model.dispatch.encodeRowGatherBf16(dev, pcache, enc, .{
                    .src = src_2d,
                    .row_idx = path_t_opt.?,
                    .dst = g_tap,
                    .src_rows = vc.active_len,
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
        } else if ((!defer_commit_into_df2 and wave1_wrote_kraw and (any_qsa_concat or any_qsa_new or any_qsa_rem)) or wave1_wrote_drafter) {
            enc.memoryBarrierBuffers();
        }

        const fc_cache = self.fcCache();
        if (use_unified_qsa_pool_tail) {
            if (!defer_commit_into_df2) {
                try self.encodeCommitQsaUnifiedPoolTailWave(
                    dev,
                    fc_cache,
                    enc,
                    sl,
                    kraw_list[0..n_full],
                    full_layers[0..n_full],
                    qsa_tlen_list[0..n_full],
                    qsa_nnew_list[0..n_full],
                    n_full,
                    k_commit,
                    qsa_hd,
                    ratio,
                    qsa_rope_dim,
                );
            }
        } else {
        // Wave 2a (concurrent): QSA tail concat (only when `t_len > 0`).
        for (0..n_full) |idx_f| {
            const t_len = qsa_tlen_list[idx_f];
            const k_raw_v = kraw_list[idx_f];
            if (t_len > 0) {
                const cat_len = t_len + k_commit;
                var tail_src = try qs.Tensor.initContiguous(sl.qsa_k_raw_tails[idx_f].mtlBuf(), sl.qsa_k_raw_tails[idx_f].byteOffset(), sl.qsa_k_raw_tails[idx_f].hostPtr(), &.{ @intCast(t_len), @intCast(qsa_hd) }, .bfloat16);
                tail_src.owner = sl.qsa_k_raw_tails[idx_f].owner;
                const cat_buf = try sc_cur.allocTensor(&.{ @intCast(cat_len), @intCast(qsa_hd) }, .bfloat16);
                try qs_ops.ops.concatAxis2(dev, pcache, enc, tail_src, k_raw_v, cat_buf, 1, t_len, k_commit, qsa_hd);
                qsa_cat_list[idx_f] = cat_buf;
            } else {
                qsa_cat_list[idx_f] = k_raw_v;
            }
        }
        if (any_qsa_concat) enc.memoryBarrierBuffers();

        // Wave C (horizontal concurrent across all Full-Attn layers): fused 1-dispatch KGDAG
        // QSA block compression + RMSNorm + RoPE + pool write (60 dispatches/5 barriers -> 10 concurrent!).
        if (any_qsa_new) {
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
                try qs_ops.ops.copyStrided(dev, pcache, enc, rem_src, rem_dst);
            }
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
        var mtp_commit_cursor_opt: ?spec_decode.MtpCursorState = null;
        if (mtp_host) |mh| {
            const mtp_commit_mark = sc_cur.offset;
            mtp_commit_cursor_opt = try drafter_mtp.encodeMtpCommit(
                dev,
                fc_cache,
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
            sl.mtp.?.recordChainedScratchHighWater(@intCast(sc_cur.high_water -| mtp_commit_mark));
        }
        var df2_commit_plan_opt: ?drafter_dflash2.DFlash2SlotState.RingWritePlan = null;
        if (df2_ctx_pos_opt) |df2_pos| {
            const dw = &self.dflash2.?;
            const ds = self.dflash2Slot(slot).?;
            df2_commit_plan_opt = try drafter_dflash2.encodeAppendContext(
                dev,
                fc_cache,
                enc,
                &sc_cur,
                df2_pos,
                dw,
                ds,
                df2_taps_use,
                k_commit,
            );
        }

        // 5. Fused Round `N+1` draft (DFlash2 selector OR MTP chain OR MTP chain + target verify)
        //    inside the SAME single `StepScope`!
        //    Barrier guarantees updated commit outputs (`ds.{k,v}_rings` or `mtp_st.{k,v}_cache`,
        //    `qsa_k_pool`, `qsa_k_raw_tail`, `last_stream`, `gdn_states_alt`, `ple_conv_state`) are
        //    visible and all Wave A..D transient scratch reads in `[post_stage_off ..)` have completed
        //    before rewinding `sc_cur`.
        const has_fused_draft = staged_next_opt != null or staged_next_mtp_opt != null or staged_next_mtp_verify_opt != null;
        var verify_meta_opt: ?forward_dataflow.EncodedForwardMeta = null;
        if (prof_mode == .phases) {
            try finishProfilePhase(&step, &self.ctx, &t_phase0_ns, &pt_df2_app, has_fused_draft);
            if (has_fused_draft) enc = &step.enc;
        }
        if (staged_next_opt) |sn| {
            if (prof_mode != .phases) {
                // Flush commit+append asynchronously so the GPU starts Wave 1 + append while
                // CPU encodes the 5-layer DFlash2 selector draft; CB boundary orders ring writes
                // and `kraw_list` visibility (qwen4#70).
                const cbs_before = step.total_cbs;
                try step.flushAsync(&self.ctx);
                if (step.total_cbs == cbs_before) enc.memoryBarrierBuffers();
                enc = &step.enc;
            }
            sc_cur.rewind(if (defer_commit_into_df2) post_kraw_off else post_stage_off);
            const dw = &self.dflash2.?;
            const sel_cfg = self.dflash2SelectorConfig();
            if (prof_mode == .phases) {
                const h_dim_i: i32 = @intCast(dw.config.hidden_size);
                const normed_out = try sc_cur.allocTensor(&.{ @intCast(sn.q_len), h_dim_i }, .bfloat16);
                const h_draft = try drafter_dflash2.encodeDraftHidden(
                    dev,
                    fc_cache,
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
                try drafter_dflash2.encodeDraftSelectorHeadWithConfig(
                    dev,
                    fc_cache,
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
                    sel_cfg,
                );
            } else if (defer_commit_into_df2) {
                const gdn_splits = gdnReplayWaveSplits(sl.gdn_states.len);
                const Deferred2SyncCommitCtx = struct {
                    exec: *const MetalExecutor,
                    dev: qs.Device,
                    pcache: *qs.PipelineCache,
                    fc_cache: fc_dispatch.FcCache,
                    sl: *const forward_dataflow.SlotDataflowState,
                    vc: *const spec_decode.VerifyCaptureState,
                    gdn_alt: []const quickweights.GdnStateDvDk,
                    conv_alt: []const qs.Tensor,
                    full_layers: []const *const model_weights.FullAttnTensorBlock,
                    kraw_list: []const qs.Tensor,
                    qsa_tlen_list: []const u32,
                    qsa_nnew_list: []const u32,
                    need_gdn_replay: bool,
                    active_i: i32,
                    k_commit: u32,
                    qsa_hd: u32,
                    ratio: u32,
                    qsa_rope_dim: u32,
                    path_t_opt: ?qs.Tensor,
                    n_path_t_opt: ?qs.Tensor,
                    conv_rows_t_opt: ?qs.Tensor,
                    s1: usize,
                    s2: usize,

                    fn onPass1(raw_ctx: *anyopaque, e: *qs.Encoder) forward_dataflow.DataflowError!void {
                        const c: *@This() = @ptrCast(@alignCast(raw_ctx));
                        try c.exec.encodeCommitQsaUnifiedPoolTailWave(
                            c.dev,
                            c.fc_cache,
                            e,
                            c.sl,
                            c.kraw_list,
                            c.full_layers,
                            c.qsa_tlen_list,
                            c.qsa_nnew_list,
                            c.full_layers.len,
                            c.k_commit,
                            c.qsa_hd,
                            c.ratio,
                            c.qsa_rope_dim,
                        );
                        if (c.need_gdn_replay) {
                            try encodeGdnDecodeReplayRange(c.dev, c.pcache, e, c.sl, c.vc, c.gdn_alt, c.conv_alt, c.active_i, c.path_t_opt.?, c.n_path_t_opt.?, c.conv_rows_t_opt.?, 0, c.s1);
                        }
                    }

                    fn onPass2(raw_ctx: *anyopaque, e: *qs.Encoder) forward_dataflow.DataflowError!void {
                        const c: *@This() = @ptrCast(@alignCast(raw_ctx));
                        if (c.need_gdn_replay) {
                            try encodeGdnDecodeReplayRange(c.dev, c.pcache, e, c.sl, c.vc, c.gdn_alt, c.conv_alt, c.active_i, c.path_t_opt.?, c.n_path_t_opt.?, c.conv_rows_t_opt.?, c.s1, c.s2);
                        }
                    }

                    fn onEdges(raw_ctx: *anyopaque, e: *qs.Encoder) forward_dataflow.DataflowError!void {
                        const c: *@This() = @ptrCast(@alignCast(raw_ctx));
                        if (c.need_gdn_replay) {
                            try encodeGdnDecodeReplayRange(c.dev, c.pcache, e, c.sl, c.vc, c.gdn_alt, c.conv_alt, c.active_i, c.path_t_opt.?, c.n_path_t_opt.?, c.conv_rows_t_opt.?, c.s2, c.sl.gdn_states.len);
                        }
                    }
                };
                var defer_ctx: Deferred2SyncCommitCtx = .{
                    .exec = self,
                    .dev = dev,
                    .pcache = pcache,
                    .fc_cache = fc_cache,
                    .sl = sl,
                    .vc = vc,
                    .gdn_alt = gdn_alt,
                    .conv_alt = conv_alt,
                    .full_layers = full_layers[0..n_full],
                    .kraw_list = kraw_list[0..n_full],
                    .qsa_tlen_list = qsa_tlen_list[0..n_full],
                    .qsa_nnew_list = qsa_nnew_list[0..n_full],
                    .need_gdn_replay = need_gdn_replay,
                    .active_i = @intCast(active_len),
                    .k_commit = k_commit,
                    .qsa_hd = qsa_hd,
                    .ratio = ratio,
                    .qsa_rope_dim = qsa_rope_dim,
                    .path_t_opt = path_t_opt,
                    .n_path_t_opt = n_path_t_opt,
                    .conv_rows_t_opt = conv_rows_t_opt,
                    .s1 = gdn_splits.s1,
                    .s2 = gdn_splits.s2,
                };
                try drafter_dflash2.encodeDraftSelectorWithOverlap(
                    dev,
                    fc_cache,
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
                    sel_cfg,
                    .{
                        .ctx = @ptrCast(&defer_ctx),
                        .during_pass1 = Deferred2SyncCommitCtx.onPass1,
                        .during_pass2 = Deferred2SyncCommitCtx.onPass2,
                        .during_edges = Deferred2SyncCommitCtx.onEdges,
                    },
                );
            } else {
                try drafter_dflash2.encodeDraftSelectorWithConfig(
                    dev,
                    fc_cache,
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
                    sel_cfg,
                );
            }
        } else if (staged_next_mtp_opt) |sm| {
            const mc = mtp_commit_cursor_opt orelse return error.MtpPositionGap;
            if (mc.head_pos_base != sm.expected_head_pos_base or mc.head_seq_offset != sm.expected_head_seq_offset) {
                return error.MtpPositionGap;
            }
            if (prof_mode != .phases) enc.memoryBarrierBuffers();
            var draft_sc = drafter_mtp.ScratchCursor.fromArenaAt(scratch, post_stage_off).withFormTable(self.formTablePtr());
            var mtp_next = sl.mtp.?;
            mtp_next.applyCursorState(mc);
            const vocab: i32 = @intCast(self.cfg.vocab_size);
            var logits_row0 = try qs.Tensor.initContiguous(
                sl.logits_f32.mtlBuf(),
                sl.logits_f32.byteOffset(),
                sl.logits_f32.hostPtr(),
                &.{ 1, vocab },
                .float32,
            );
            logits_row0.owner = sl.logits_f32.owner;
            try drafter_mtp.encodeMtpDraftChain(
                dev,
                fc_cache,
                enc,
                &draft_sc,
                sm.host,
                &self.weights,
                &self.weights.mtp.?,
                self.cfg,
                self.active_route,
                &mtp_next,
                logits_row0,
                sm.n_draft,
                self.speedBorders(),
            );
            sl.mtp.?.recordChainedScratchHighWater(@intCast(draft_sc.high_water));
            if (draft_sc.high_water > sc_cur.high_water) sc_cur.high_water = draft_sc.high_water;
            const pos_base: u32 = if (mc.head_pos_base >= 0) @intCast(mc.head_pos_base) else 1;
            mtp_commit_cursor_opt.?.draft_pos0 = pos_base + mc.head_seq_offset;
            mtp_commit_cursor_opt.?.draft_k0_valid = true;
        } else if (staged_next_mtp_verify_opt) |smv| {
            const mc = mtp_commit_cursor_opt orelse return error.MtpPositionGap;
            if (mc.head_pos_base != smv.expected_head_pos_base or mc.head_seq_offset != smv.expected_head_seq_offset) {
                return error.MtpPositionGap;
            }
            sl.mtp.?.recordChainedScratchHighWater(smv.stage_prefix_bytes + @as(u64, @intCast(sc_cur.high_water -| post_stage_off)));
            if (prof_mode != .phases) enc.memoryBarrierBuffers();
            var draft_sc = drafter_mtp.ScratchCursor.fromArenaAt(scratch, post_stage_off).withFormTable(self.formTablePtr());
            var mtp_next = sl.mtp.?;
            mtp_next.applyCursorState(mc);
            const vocab: i32 = @intCast(self.cfg.vocab_size);
            var logits_row0 = try qs.Tensor.initContiguous(
                sl.logits_f32.mtlBuf(),
                sl.logits_f32.byteOffset(),
                sl.logits_f32.hostPtr(),
                &.{ 1, vocab },
                .float32,
            );
            logits_row0.owner = sl.logits_f32.owner;
            try drafter_mtp.encodeMtpDraftChain(
                dev,
                fc_cache,
                enc,
                &draft_sc,
                smv.host,
                &self.weights,
                &self.weights.mtp.?,
                self.cfg,
                self.active_route,
                &mtp_next,
                logits_row0,
                smv.n_draft,
                self.speedBorders(),
            );
            sl.mtp.?.recordChainedScratchHighWater(smv.stage_prefix_bytes + @as(u64, @intCast(draft_sc.high_water -| post_stage_off)));
            if (draft_sc.high_water > sc_cur.high_water) sc_cur.high_water = draft_sc.high_water;
            const pos_base: u32 = if (mc.head_pos_base >= 0) @intCast(mc.head_pos_base) else 1;
            mtp_commit_cursor_opt.?.draft_pos0 = pos_base + mc.head_seq_offset;
            mtp_commit_cursor_opt.?.draft_k0_valid = true;

            if (prof_mode == .phases) {
                try finishProfilePhase(&step, &self.ctx, &t_phase0_ns, &pt_df2_5l, true);
                enc = &step.enc;
            } else {
                enc.memoryBarrierBuffers();
            }

            // Read-only target verify of Round `N+1` (`[1 + smv.n_draft]` rows) directly consuming
            // `smv.host.draft_ids_gpu` on GPU against exact post-commit cursors in `preview_sl`.
            const next_lm_mode = try forward_dataflow.requireBf16LmHeadOutputMode(self.weights.lm_head, 1 + smv.n_draft, null);
            verify_meta_opt = try forward_dataflow.encodeForwardStepIntoEncoder(
                dev,
                fc_cache,
                enc,
                if (prof_mode == .phases) null else &self.ctx,
                if (prof_mode == .phases) null else &step,
                false,
                scratch,
                &smv.prep,
                &self.weights,
                self.cfg,
                self.active_route,
                .tree_verify,
                null,
                &preview_sl,
                next_lm_mode,
                telemetry,
            );
            enc.memoryBarrierBuffers();
            const logits_bf16 = verify_meta_opt.?.logits_bf16 orelse return error.InvalidShape;
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteBf16(dev, pcache, enc, .{
                .logits = logits_bf16,
                .part_val = smv.host.part_val,
                .part_idx = smv.host.part_idx,
                .out_ids = smv.verify_argmax_gpu,
                .nonfinite_flag = smv.verify_nonfinite_flag,
                .dst_offset = 0,
                .suppress_mask = self.weights.suppressMaskGpuOpt(),
            });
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
            if (has_fused_draft) {
                try finishProfilePhase(&step, &self.ctx, &t_phase0_ns, &pt_df2_sel, false);
            }
        } else {
            tm = try step.commitAndWait();
        }
        const t_after_commit_ns = gpu_step.monotonicNowNs();

        // Check fused next-draft finiteness and token-id bounds BEFORE mutating host slot cursors.
        // For `.mtp_chain_verify` (#207 item 2), Round `N+1` MUST NEVER decide Round `N`'s outcome:
        // when Round `N+1`'s speculative draft or read-only verify produces a non-finite value or
        // out-of-range token ID, we discard Round `N+1` (leaving both output slices untouched and
        // clearing `draft_k0_valid`), finalize Round `N`'s cursors normally, and return `n_draft = 0`.
        // The engine then emits Round `N`'s already-verified tokens identically to unfused execution
        // and encounters the exact same `NonFiniteLogits` on Round `N+1`'s `runGreedySpeculativeRound`.
        var mtp_verify_next_nonfinite = false;
        const draft_nonfinite: bool = blk_nf: {
            if (next_draft_opt == null) break :blk_nf false;
            if (staged_next_opt) |sn| {
                if (sn.nonfinite_flag.hostSlice(u32).?[0] != 0) break :blk_nf true;
                gpu_token_ids.check(sn.out_cands_i32.hostSlice(i32).?, self.cfg.vocab_size) catch break :blk_nf true;
                break :blk_nf false;
            }
            if (staged_next_mtp_opt) |sm| {
                const ids_s = sm.host.draft_ids_gpu.hostSlice(i32) orelse break :blk_nf true;
                break :blk_nf checkAndReadFusedMtpDraftIds(
                    sm.host.nonfinite_flag.hostSlice(u32).?[0],
                    ids_s,
                    sm.n_draft,
                    self.cfg.vocab_size,
                    sm.out_draft_tokens,
                );
            }
            if (staged_next_mtp_verify_opt) |smv| {
                const ids_s = smv.host.draft_ids_gpu.hostSlice(i32);
                const vam_s = smv.verify_argmax_gpu.hostSlice(i32);
                const m_verify: usize = 1 + @as(usize, smv.n_draft);
                const ok = blk_ok: {
                    if (ids_s == null or vam_s == null) break :blk_ok false;
                    if (smv.host.nonfinite_flag.hostSlice(u32).?[0] != 0) break :blk_ok false;
                    if (smv.verify_nonfinite_flag.hostSlice(u32).?[0] != 0) break :blk_ok false;
                    if (ids_s.?.len < m_verify or smv.out_draft_tokens.len < smv.n_draft) break :blk_ok false;
                    if (vam_s.?.len < m_verify or smv.out_verify_argmax.len < m_verify) break :blk_ok false;
                    gpu_token_ids.check(ids_s.?[1..m_verify], self.cfg.vocab_size) catch break :blk_ok false;
                    gpu_token_ids.check(vam_s.?[0..m_verify], self.cfg.vocab_size) catch break :blk_ok false;
                    gpu_token_ids.read(ids_s.?[1..m_verify], self.cfg.vocab_size, smv.out_draft_tokens) catch break :blk_ok false;
                    gpu_token_ids.read(vam_s.?[0..m_verify], self.cfg.vocab_size, smv.out_verify_argmax) catch break :blk_ok false;
                    break :blk_ok true;
                };
                if (!ok) {
                    mtp_verify_next_nonfinite = true;
                    if (mtp_commit_cursor_opt != null) {
                        mtp_commit_cursor_opt.?.draft_k0_valid = false;
                    }
                }
                break :blk_nf false;
            }
            break :blk_nf false;
        };
        try finalizeCommitSlotCursors(
            sl,
            vc,
            mtp_commit_cursor_opt,
            self.dflash2Slot(slot),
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

        if (next_draft_opt) |nd| switch (nd) {
            .dflash2_tree => |dt| {
                if (staged_next_opt) |sn| {
                    const sel_cfg = self.dflash2SelectorConfig();
                    var eff_budget = sel_cfg.budget;
                    eff_budget.max_nodes = @min(sel_cfg.budget.max_nodes, @as(u16, @intCast(sn.max_draft_clamped + 1)));
                    eff_budget.min_nodes = @min(sel_cfg.budget.min_nodes, eff_budget.max_nodes);
                    const t_tree0_ns = gpu_step.monotonicNowNs();
                    const next_tree = spec_tree.expandBestFirstTree(
                        dt.root_token,
                        sn.out_cands_i32.hostSlice(i32).?,
                        sn.out_probs_f32.hostSlice(f32).?,
                        @intCast(sn.q_len - 1),
                        @intCast(sn.k_sel),
                        eff_budget,
                        sel_cfg.calib,
                        dt.end_tokens,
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
                    self.fused_commit_draft_rounds += 1;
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
                    return .{ .dflash2_tree = next_tree };
                }
                return .{ .dflash2_tree = spec_tree.SpecTree.fromLinearChain(dt.root_token, &.{}) catch unreachable };
            },
            .mtp_chain => {
                if (staged_next_mtp_opt) |sm| {
                    // `sm.out_draft_tokens[0..sm.n_draft]` was validated and copied via
                    // `gpu_token_ids.read` in `checkAndReadFusedMtpDraftIds` before
                    // `finalizeCommitSlotCursors`.
                    if (prof_mode == .summary) {
                        const enc_only_ms = gpu_step.elapsedMs(t_stage_end_ns, t_before_commit_ns);
                        const wall_cb_ms = gpu_step.elapsedMs(t_stage_end_ns, t_after_commit_ns);
                        std.debug.print(
                            "qwen4[commit_prof_1cb]: kv_pos={d} k={d} seq={} qsa_new={} fused=1 cpu_stage={d:.3} encode={d:.3} gpu={d:.3} cb_wall={d:.3} cpu_tree=0.000 total={d:.3}\n",
                            .{ base_pos, k_commit, is_seq_prefix, any_qsa_new, cpu_stage_ms, enc_only_ms, tm.elapsedMs(), wall_cb_ms, gpu_step.elapsedMs(t_start_ns, t_after_commit_ns) },
                        );
                    } else if (prof_mode == .phases) {
                        const sum_gpu = pt_gdn.gpu_ms + pt_kv_ple.gpu_ms + pt_qsa.gpu_ms + pt_df2_app.gpu_ms + pt_df2_sel.gpu_ms;
                        const sum_enc = pt_gdn.enc_ms + pt_kv_ple.enc_ms + pt_qsa.enc_ms + pt_df2_app.enc_ms + pt_df2_sel.enc_ms;
                        const sum_wall = pt_gdn.wall_ms + pt_kv_ple.wall_ms + pt_qsa.wall_ms + pt_df2_app.wall_ms + pt_df2_sel.wall_ms;
                        std.debug.print(
                            "qwen4[commit_prof_phases]: kv_pos={d} k={d} seq={} qsa_new={} cpu_stage={d:.3} gdn_gpu={d:.3} kv_ple_gpu={d:.3} qsa_gpu={d:.3} df2_app_gpu={d:.3} df2_5l_gpu=0.000 df2_sel_gpu={d:.3} cpu_tree=0.000 sum_gpu={d:.3} sum_enc={d:.3} sum_wall={d:.3}\n",
                            .{ base_pos, k_commit, is_seq_prefix, any_qsa_new, cpu_stage_ms, pt_gdn.gpu_ms, pt_kv_ple.gpu_ms, pt_qsa.gpu_ms, pt_df2_app.gpu_ms, pt_df2_sel.gpu_ms, sum_gpu, sum_enc, sum_wall },
                        );
                    }
                    self.fused_commit_draft_rounds += 1;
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
                    self.logStepTiming("commit_mtp", k_commit, base_pos, false, rcpt, rt0);
                    return .{ .mtp_draft_count = sm.n_draft };
                }
                return .{ .mtp_draft_count = 0 };
            },
            .mtp_chain_verify => {
                if (staged_next_mtp_verify_opt) |smv| {
                    if (mtp_verify_next_nonfinite) {
                        return .{ .mtp_verify = .{ .n_draft = 0, .receipt = null } };
                    }
                    const verify_meta = verify_meta_opt.?;
                    const m_verify: u32 = 1 + smv.n_draft;
                    vc.active_len = m_verify;
                    vc.active_kv_pos = sl.kv_pos;
                    vc.active_tokens[0] = smv.root_token;
                    @memcpy(vc.active_tokens[1 .. 1 + smv.n_draft], smv.out_draft_tokens[0..smv.n_draft]);
                    vc.gdn_full_accept_valid = verify_meta.vc_gdn_full_accept;
                    vc.gdn_replay_valid = verify_meta.vc_gdn_replay_valid;

                    try smv.prep.plan.expected_calls.verify(telemetry);
                    if (prof_mode == .summary) {
                        const enc_only_ms = gpu_step.elapsedMs(t_stage_end_ns, t_before_commit_ns);
                        const wall_cb_ms = gpu_step.elapsedMs(t_stage_end_ns, t_after_commit_ns);
                        std.debug.print(
                            "qwen4[commit_prof_1cb]: kv_pos={d} k={d} seq={} qsa_new={} fused=2 cpu_stage={d:.3} encode={d:.3} gpu={d:.3} cb_wall={d:.3} cpu_tree=0.000 total={d:.3}\n",
                            .{ base_pos, k_commit, is_seq_prefix, any_qsa_new, cpu_stage_ms, enc_only_ms, tm.elapsedMs(), wall_cb_ms, gpu_step.elapsedMs(t_start_ns, t_after_commit_ns) },
                        );
                    } else if (prof_mode == .phases) {
                        const sum_gpu = pt_gdn.gpu_ms + pt_kv_ple.gpu_ms + pt_qsa.gpu_ms + pt_df2_app.gpu_ms + pt_df2_5l.gpu_ms + pt_df2_sel.gpu_ms;
                        const sum_enc = pt_gdn.enc_ms + pt_kv_ple.enc_ms + pt_qsa.enc_ms + pt_df2_app.enc_ms + pt_df2_5l.enc_ms + pt_df2_sel.enc_ms;
                        const sum_wall = pt_gdn.wall_ms + pt_kv_ple.wall_ms + pt_qsa.wall_ms + pt_df2_app.wall_ms + pt_df2_5l.wall_ms + pt_df2_sel.wall_ms;
                        std.debug.print(
                            "qwen4[commit_prof_phases]: kv_pos={d} k={d} seq={} qsa_new={} cpu_stage={d:.3} gdn_gpu={d:.3} kv_ple_gpu={d:.3} qsa_gpu={d:.3} df2_app_gpu={d:.3} df2_5l_gpu={d:.3} df2_sel_gpu={d:.3} cpu_tree=0.000 sum_gpu={d:.3} sum_enc={d:.3} sum_wall={d:.3}\n",
                            .{ base_pos, k_commit, is_seq_prefix, any_qsa_new, cpu_stage_ms, pt_gdn.gpu_ms, pt_kv_ple.gpu_ms, pt_qsa.gpu_ms, pt_df2_app.gpu_ms, pt_df2_5l.gpu_ms, pt_df2_sel.gpu_ms, sum_gpu, sum_enc, sum_wall },
                        );
                    }
                    self.fused_commit_draft_rounds += 1;
                    const rcpt: gpu_step.StepReceipt = .{
                        .active_route = self.active_route,
                        .command_buffers = step.total_cbs,
                        .host_sync_drains = 0,
                        .gpu_elapsed_ms = tm.elapsedMs(),
                        .encode_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_before_commit_ns),
                        .wall_elapsed_ms = gpu_step.elapsedMs(t_start_ns, t_after_commit_ns),
                        .total_kernel_calls = telemetry.total(),
                        .max_inflight = step.max_inflight,
                        .cap_waits = step.cap_waits,
                    };
                    self.last_receipt = rcpt;
                    self.logStepTiming("commit_mtp_ver", m_verify, base_pos, true, rcpt, rt0);
                    return .{ .mtp_verify = .{ .n_draft = smv.n_draft, .receipt = rcpt } };
                }
                return .{ .mtp_verify = .{ .n_draft = 0, .receipt = null } };
            },
        };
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
        return .none;
    }

    /// Validates fused next-MTP draft finiteness and copies checked draft token IDs into
    /// `out_draft_tokens` via `gpu_token_ids.read` BEFORE `finalizeCommitSlotCursors`.
    /// Returns `true` (`draft_nonfinite`) when `nonfinite_flag != 0` or any drafted ID is outside
    /// `0..vocab_size` (including `id == vocab_size` from Q2 shortlist rerank or `id < 0`),
    /// leaving `out_draft_tokens` untouched.
    pub fn checkAndReadFusedMtpDraftIds(
        nonfinite_flag: u32,
        draft_ids_gpu: []const i32,
        n_draft: u32,
        vocab_size: u32,
        out_draft_tokens: []u32,
    ) bool {
        if (nonfinite_flag != 0) return true;
        const n: usize = @intCast(n_draft);
        if (draft_ids_gpu.len < 1 + n or out_draft_tokens.len < n) return true;
        gpu_token_ids.read(draft_ids_gpu[1..][0..n], vocab_size, out_draft_tokens) catch return true;
        return false;
    }

    /// Finalizes host-side slot cursors after a commit CB completes. When `draft_nonfinite` is
    /// true, fails closed with `error.NonFiniteLogits` BEFORE advancing `kv_pos`, `gdn_buf_idx`,
    /// QSA/PLE cursors, or the DFlash2 ring (marking `sl.dirty = true` so `resetSlotState` wipes
    /// GPU buffers) so GPU and host slot state never desync when `vtable.zig` skips `advanceSlot`.
    pub fn finalizeCommitSlotCursors(
        sl: *forward_dataflow.SlotDataflowState,
        vc: *spec_decode.VerifyCaptureState,
        mtp_commit_cursor_opt: ?spec_decode.MtpCursorState,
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
        if (mtp_commit_cursor_opt) |mc| {
            if (sl.mtp) |*ms| ms.applyCursorState(mc);
        }
        if (df2_commit_plan_opt) |df2_plan| {
            if (df2_slot_opt) |ds| ds.commitAppendPlan(df2_plan);
        }
        if (vc.gdn_in_rounds) sl.gdn_round.?.owe(k_commit);
        var all_alt: [forward_dataflow.SlotDataflowState.MAX_GDN_LAYERS]bool = @splat(!vc.gdn_in_rounds);
        const next_ple_prev_opt: ?[8]u32 = if (ple_ngram) |nh|
            advancePlePrevToks(sl.ple_prev_toks, sl.ple_prev_valid, nh, verified_tokens)
        else
            null;
        // Speculative commit only appends BF16 pool blocks (not INT8 `qsa_k_pool_{q,s}`), so
        // `pool_q_len = null` intentionally leaves `qsa_k_pool_q_len` at its quantized watermark
        // (clamped `<= nb_cached`); any trailing gap is quantized once on the next NAX sparse prefill.
        sl.applyStepCursors(.{
            .next_kv_pos = base_pos + k_commit,
            .gdn_wrote_alt = all_alt[0..@min(sl.gdn_states.len, all_alt.len)],
            .qsa = .{
                .nb_cached = pending_nb[0..n_full],
                .tail_lens = pending_tl[0..n_full],
                .pool_q_len = null,
            },
            .ple_conv_updated = ple_conv_committed,
            .ple_prev_toks = next_ple_prev_opt,
        });
        vc.clearActive();
    }

    fn advancePlePrevToks(
        cur_toks: [8]u32,
        cur_valid: bool,
        nh: *const ple_hash.NgramHash,
        verified_tokens: []const u32,
    ) [8]u32 {
        const ctx_len: usize = @intCast(@max(nh.ngram_size -| 1, 1));
        var prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32 = @splat(nh.eos);
        if (cur_valid) {
            for (0..ctx_len) |k| prev_ctx[k] = cur_toks[k];
        }
        for (verified_tokens) |tok| {
            if (ctx_len > 1) {
                var k: usize = 0;
                while (k + 1 < ctx_len) : (k += 1) prev_ctx[k] = prev_ctx[k + 1];
            }
            prev_ctx[ctx_len - 1] = tok;
        }
        var out = cur_toks;
        for (0..ctx_len) |k| out[k] = prev_ctx[k];
        return out;
    }
};

test "metal_executor: a pending step for several requests stays small, because the open copies the executor on the stack" {
    try std.testing.expect(@sizeOf(MetalExecutor.PendingBatchedDecode) <= 8 * 1024);
}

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

test "metal_executor: planLookaheadPrefetchSlice owns 1A/1B split and skips 1-token final tail" {
    const testing = std.testing;
    const toks = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 };

    // Null / empty lookahead -> empty slice.
    try testing.expectEqual(@as(usize, 0), MetalExecutor.planLookaheadPrefetchSlice(null, 8).len);
    try testing.expectEqual(@as(usize, 0), MetalExecutor.planLookaheadPrefetchSlice(.{
        .next_tokens = &.{},
        .rem_after_chunk = 0,
        .next_emit_logits = false,
    }, 8).len);

    // Interior chunk <= exec_chunk -> full next chunk.
    try testing.expectEqualSlices(u32, toks[0..8], MetalExecutor.planLookaheadPrefetchSlice(.{
        .next_tokens = toks[0..8],
        .rem_after_chunk = 16,
        .next_emit_logits = false,
    }, 8));

    // Interior chunk > exec_chunk -> capped to first exec_chunk sub-chunk.
    try testing.expectEqualSlices(u32, toks[0..8], MetalExecutor.planLookaheadPrefetchSlice(.{
        .next_tokens = &toks,
        .rem_after_chunk = 20,
        .next_emit_logits = false,
    }, 8));

    // Multi-token final chunk <= exec_chunk -> trimmed to Phase 1A (`len - 1`).
    try testing.expectEqualSlices(u32, toks[0..3], MetalExecutor.planLookaheadPrefetchSlice(.{
        .next_tokens = toks[0..4],
        .rem_after_chunk = 4,
        .next_emit_logits = true,
    }, 8));

    // Multi-token final chunk > exec_chunk -> first Phase 1A sub-chunk (`exec_chunk`).
    try testing.expectEqualSlices(u32, toks[0..8], MetalExecutor.planLookaheadPrefetchSlice(.{
        .next_tokens = &toks,
        .rem_after_chunk = 10,
        .next_emit_logits = true,
    }, 8));

    // 1-token final chunk (`prefix_len == 0`) -> empty (skips wasted async prefetch).
    try testing.expectEqual(@as(usize, 0), MetalExecutor.planLookaheadPrefetchSlice(.{
        .next_tokens = toks[0..1],
        .rem_after_chunk = 1,
        .next_emit_logits = true,
    }, 8).len);

    // 1-token non-final chunk (`next_emit_logits == false`) -> prefetched (runs prefix loop).
    try testing.expectEqualSlices(u32, toks[0..1], MetalExecutor.planLookaheadPrefetchSlice(.{
        .next_tokens = toks[0..1],
        .rem_after_chunk = 2,
        .next_emit_logits = false,
    }, 8));
}

test "metal_executor: deferredChunkDFlash2Policy defers contiguous chunks and flushes instead of dropping on plain overflow" {
    const testing = std.testing;
    var logits_storage = [_]f32{0.0};
    const logits_t = try qs.Tensor.initContiguous(@ptrCast(&logits_storage), 0, @ptrCast(&logits_storage), &.{ 1, 1 }, .float32);
    var slots = [_]forward_dataflow.SlotDataflowState{.{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .qsa_k_raw_tails = &.{},
        .qsa_k_tail_lens = &.{},
        .qsa_nb_cached = &.{},
        .kv_pos = 0,
        .dirty = false,
        .logits_f32 = logits_t,
    }};
    var df2_slots = [_]drafter_dflash2.DFlash2SlotState{.{
        .ring_cap = 24,
        .sliding_window = 24,
    }};
    var exec: MetalExecutor = .forTest(&slots);
    exec.dflash2_slots = &df2_slots;
    exec.df2_owner_slot = null;
    var dummy_df2: drafter_dflash2.DFlash2Weights = undefined;
    dummy_df2.config = .{ .sliding_window = 24 };
    exec.dflash2 = dummy_df2;

    // 1. Chunk completely outside sliding window (`rem >= win`) -> tap disabled.
    const p_skip = exec.deferredChunkDFlash2Policy(0, 8, 24);
    try testing.expect(!p_skip.allow_tap);

    // 2. First chunk entering window (`rem = 20`, `keep_budget = 4`) -> deferred at offset 0.
    slots[0].kv_pos = 8;
    const p_enter = exec.deferredChunkDFlash2Policy(0, 8, 20);
    try testing.expect(p_enter.allow_tap);
    try testing.expect(p_enter.defer_append);
    try testing.expectEqual(@as(u32, 0), p_enter.tap_row_offset);
    try testing.expectEqual(@as(?u32, 4), p_enter.max_rows_override);

    // 3. Next contiguous chunk (`pending = [12..16)`, `kv_pos = 16`, `chunk = 8`, `rem = 12`, `keep = 12`).
    slots[0].kv_pos = 16;
    df2_slots[0].pending_append_first_pos = 12;
    df2_slots[0].pending_append_rows = 4;
    const p_cont = exec.deferredChunkDFlash2Policy(0, 8, 12);
    try testing.expect(p_cont.allow_tap);
    try testing.expect(p_cont.defer_append);
    try testing.expectEqual(@as(u32, 4), p_cont.tap_row_offset);
    try testing.expectEqual(@as(?u32, 8), p_cont.max_rows_override);

    // 4. Plain chunk-by-chunk overflow (`rem = 0`, `keep = 24`, `pending = 24`, `chunk = 8 < 24`):
    //    MUST set `defer_append = false` so live pending rows flush into the ring instead of dropping!
    slots[0].kv_pos = 24;
    df2_slots[0].pending_append_first_pos = 0;
    df2_slots[0].pending_append_rows = 24;
    const p_ovf = exec.deferredChunkDFlash2Policy(0, 8, 0);
    try testing.expect(p_ovf.allow_tap);
    try testing.expect(!p_ovf.defer_append);
    try testing.expectEqual(@as(u32, 0), p_ovf.tap_row_offset);
    try testing.expectEqual(@as(?u32, 24), p_ovf.max_rows_override);

    // 5. Same for a 1-token final chunk after a full pending buffer (`chunk = 1 < 24`).
    const p_ovf1 = exec.deferredChunkDFlash2Policy(0, 1, 0);
    try testing.expect(p_ovf1.allow_tap);
    try testing.expect(!p_ovf1.defer_append);
    try testing.expectEqual(@as(u32, 0), p_ovf1.tap_row_offset);

    // 6. With a copy of the turn (#80) 4 tokens before the end of the prompt, the 24 rows before the copy wait,
    //    and the 4 after it go behind them.
    exec.turn_plan = .{ .slot = 0, .at = 24, .prompt_len = 28, .handle = 1 };
    const p_tail = exec.deferredChunkDFlash2Policy(0, 4, 0);
    try testing.expect(p_tail.allow_tap and p_tail.defer_append);
    try testing.expectEqual(@as(u32, 24), p_tail.tap_row_offset);
    try testing.expectEqual(@as(?u32, 4), p_tail.max_rows_override);
    // One chunk with both windows keeps the rows of both.
    df2_slots[0].pending_append_rows = 0;
    slots[0].kv_pos = 0;
    try testing.expectEqual(@as(?u32, 27), exec.deferredChunkDFlash2Policy(0, 27, 1).max_rows_override);
    // A copy in another slot, or too far from the end, changes nothing.
    exec.turn_plan = .{ .slot = 1, .at = 24, .prompt_len = 28, .handle = 1 };
    try testing.expectEqual(@as(u32, 24), exec.dflash2KeepRows(0));
    exec.turn_plan = .{ .slot = 0, .at = 24, .prompt_len = 24 + TURN_TAP_ROWS + 1, .handle = 1 };
    try testing.expectEqual(@as(u32, 24), exec.dflash2KeepRows(0));
}

// `tests/gpu_executor_arena_test.zig` allocates these arenas on a device.
test "metal_executor: scratch arena size from (context=32768, chunk=512..18432) grows with the chunk and stays under its limits" {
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

    // Large recipe prefill chunks need more bytes, chunk by chunk.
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
    // Real served fast-weight caps at chunk=18432 + ctx=32768 MUST stay under 2.15 GiB.
    const fast_18k_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(
        cfg,
        .hint8,
        context_window,
        18432,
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
}

test "metal_executor: real 40-layer Qwen4-35B-A3B-HINT4L arena plan (weights + state + scratch, ctx=32768 chunk=18432, zero disk weights)" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const st = @import("shared/safetensors_manifest.zig");

    const cfg = served_model.withServedSizes(.{
        .vocab_size = 248320,
        .num_hidden_layers = 40,
        .max_position_embeddings = 32768,
        .full_attention_interval = 4,
        .has_ple = true,
        .ple_layer_idx = 1,
        .ple_conv_kernel = 4,
        .ple = .{ .ngram_size = 3, .heads_per_ngram = 8, .ngram_vocab_size_base = 1024, .divisible_by = 512, .split_parts = 1, .seed = 10007 },
        .hint8 = .{ .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
    });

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
            try AddHelper.put(&idx.tensors, alloc, na, try std.fmt.allocPrint(na, "{s}.ple.conv1d.weight", .{base}), "BF16", &.{ 8192, 1, 4 });
        }
    }

    // 1. Weights arena plan: with zero-copy joined HINT8 `w_q` views (`in_proj_qkvz` -720MiB,
    //    `joined_qkvi` -192.5MiB, `shared_gate_up` -80MiB, `ple.joined_kv` -20MiB = -1,012.5MiB),
    //    derived overhead is ~740 MiB (`moe_enb 480MiB + hc_jhs 173MiB + router/scales ~88MiB`)
    //    plus ~152 MiB for load-time Q2-G64 LM-head (`lm_head_q2`) when enabled.
    const raw_bytes = idx.totalTensorBytes();
    const planned_w = try model_weights.planWeightsArenaBytes(alloc, &idx, cfg, .hint8);
    const q2_extra: u64 = 152 * 1024 * 1024;
    try testing.expect(planned_w > raw_bytes + 600 * 1024 * 1024 + q2_extra);
    try testing.expect(planned_w < raw_bytes + 850 * 1024 * 1024 + q2_extra + 16 * 1024 * 1024);

    // 2. State arena plan for real ctx=32768, chunk=18432, max_concurrent=1.
    const counts = kv_cache.countLayers(cfg);
    const state_spec: SlotStateSpec = .{
        .max_concurrent = 1,
        .gdn_layers = counts.gdn_layers,
        .full_attn_layers = counts.full_attn_layers,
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
        .ple_state_len = 9,
        .ple_c_tot = 8192,
        .vocab_size = cfg.vocab_size,
    };
    const planned_st = try planStateArenaBytes(alloc, state_spec);
    try testing.expect(planned_st > 700 * 1024 * 1024);

    // 3. Scratch arena plan for real ctx=32768, chunk=18432 (prefill + verify + decode):
    //    Verify Arm B transient HINT4L unpack (512 MiB gu + 256 MiB dn inside PHASE_MOE) adds 0 bytes!
    const planned_sc = forward_dataflow.computeExecutorScratchBytesWithCaps(cfg, .hint8, 32768, 18432, MAX_STEP_TOKENS, 32, 16, 128, 512, 2048, 4, true, 16, forward_dataflow.FastWeightCaps.all_fast);
    var arm_b_caps = forward_dataflow.FastWeightCaps.all_fast;
    arm_b_caps.transient_hint4l_unpack = true;
    const planned_sc_b = forward_dataflow.computeExecutorScratchBytesWithCaps(cfg, .hint8, 32768, 18432, MAX_STEP_TOKENS, 32, 16, 128, 512, 2048, 4, true, 16, arm_b_caps);
    try testing.expect(planned_sc > 0);
    try testing.expect(planned_sc < 2200 * 1024 * 1024);
    try testing.expectEqual(planned_sc, planned_sc_b);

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
        .gdn_buf_idx = @splat(1),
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
    var exec: MetalExecutor = .forTest(&slots);
    exec.cfg.qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 };
    exec.dflash2_slots = &df2_slots;
    exec.df2_owner_slot = null;

    try exec.rewindSlotState(0, 0);

    try testing.expectEqual(@as(u32, 0), slots[0].kv_pos);
    try testing.expect(!slots[0].dirty);
    try testing.expectEqual(@as(u1, 0), slots[0].gdn_buf_idx[0]);
    for (gdn_rec_storage) |v| try testing.expectEqual(@as(f32, 0.0), v);
    for (gdn_conv_storage) |v| try testing.expectEqual(@as(u16, 0), v);
    try testing.expectEqual(@as(u32, 0), qsa_nb[0]);
    try testing.expectEqual(@as(u32, 0), qsa_tl[0]);
    try testing.expect(!slots[0].ple_conv_valid);
    try testing.expect(!slots[0].ple_prev_valid);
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
    qs.backend.setTestEncoderHooksForTest(&vt, .{ .encEnd = Trace.encEnd });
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
    var gdn_states = [_]quickweights.GdnStateDvDk{.{ .raw = logits_t }};
    var sl: forward_dataflow.SlotDataflowState = .{
        .gdn_states = &gdn_states,
        .gdn_conv_states = &.{},
        .gdn_buf_idx = @splat(0),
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
    const mtp_next: spec_decode.MtpCursorState = .{ .head_seq_offset = 45, .last_pos = 44, .has_last_stream = true };
    sl.mtp = .{
        .k_cache = logits_t,
        .v_cache = logits_t,
        .qsa_k_pool = logits_t,
        .qsa_k_raw_tail = logits_t,
        .last_stream = logits_t,
        .draft_k = logits_t,
        .draft_v = logits_t,
        .draft_kraw = logits_t,
        .draft_stream = logits_t,
        .head_seq_offset = 42,
        .last_pos = 41,
        .has_last_stream = true,
    };
    try testing.expectError(
        error.NonFiniteLogits,
        MetalExecutor.finalizeCommitSlotCursors(&sl, &vc, mtp_next, &df2_slot, df2_plan, 42, 3, 1, &pending_nb, &pending_tl, true, null, &.{ 1, 2, 3 }, true),
    );
    try testing.expectEqual(@as(u32, 42), sl.kv_pos);
    try testing.expectEqual(@as(u32, 42), sl.mtp.?.head_seq_offset);
    try testing.expectEqual(@as(u1, 0), sl.gdnBufIdx(0));
    try testing.expectEqual(@as(u32, 10), qsa_nb[0]);
    try testing.expectEqual(@as(u32, 2), qsa_tl[0]);
    try testing.expect(!sl.ple_conv_valid);
    try testing.expectEqual(@as(u32, 4), df2_slot.ctx_len);
    try testing.expectEqual(@as(u32, 0), vc.active_len);
    try testing.expect(sl.dirty);

    // Finite draft: advances all cursors atomically.
    vc.active_len = 4;
    try MetalExecutor.finalizeCommitSlotCursors(&sl, &vc, mtp_next, &df2_slot, df2_plan, 42, 3, 1, &pending_nb, &pending_tl, true, null, &.{ 1, 2, 3 }, false);
    try testing.expectEqual(@as(u32, 45), sl.kv_pos);
    try testing.expectEqual(@as(u32, 45), sl.mtp.?.head_seq_offset);
    try testing.expectEqual(@as(u1, 1), sl.gdnBufIdx(0));
    try testing.expectEqual(@as(u32, 11), qsa_nb[0]);
    try testing.expectEqual(@as(u32, 1), qsa_tl[0]);
    try testing.expect(sl.ple_conv_valid);
    try testing.expectEqual(@as(u32, 7), df2_slot.ctx_len);
    try testing.expectEqual(@as(u32, 0), vc.active_len);
}

test "metal_executor: checkAndReadFusedMtpDraftIds rejects VOCAB sentinel and negative ids before finalizeCommitSlotCursors (#133/#144)" {
    const testing = std.testing;
    const VOCAB: u32 = 1024;
    var logits_storage: [4]f32 = @splat(0.0);
    const logits_t = try qs.Tensor.initContiguous(null, 0, @ptrCast(&logits_storage), &.{ 1, 4 }, .float32);
    var qsa_nb = [_]u32{10};
    var qsa_tl = [_]u32{2};
    var vc: spec_decode.VerifyCaptureState = .{
        .active_kv_pos = 42,
        .active_len = 4,
    };
    var gdn_states = [_]quickweights.GdnStateDvDk{.{ .raw = logits_t }};
    var sl: forward_dataflow.SlotDataflowState = .{
        .gdn_states = &gdn_states,
        .gdn_conv_states = &.{},
        .gdn_buf_idx = @splat(0),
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
        .mtp = .{
            .k_cache = logits_t,
            .v_cache = logits_t,
            .qsa_k_pool = logits_t,
            .qsa_k_raw_tail = logits_t,
            .last_stream = logits_t,
            .draft_k = logits_t,
            .draft_v = logits_t,
            .draft_kraw = logits_t,
            .draft_stream = logits_t,
            .head_seq_offset = 42,
            .last_pos = 41,
            .has_last_stream = true,
        },
    };
    const mtp_next: spec_decode.MtpCursorState = .{ .head_seq_offset = 45, .last_pos = 44, .has_last_stream = true };
    const pending_nb = [_]u32{11};
    const pending_tl = [_]u32{1};

    // Q2 shortlist rerank invalid sentinel (`id == VOCAB`), negative id (`-1`), and `nonfinite_flag != 0`
    // must all fold into `draft_nonfinite == true`, leave `out_draft` untouched, and abort before cursors move.
    const bad_cases = [_]struct { nf: u32, ids: [3]i32 }{
        .{ .nf = 0, .ids = .{ 7, 13, @intCast(VOCAB) } },
        .{ .nf = 0, .ids = .{ 7, -1, 13 } },
        .{ .nf = 1, .ids = .{ 7, 13, 29 } },
    };
    for (bad_cases) |bc| {
        vc.active_len = 4;
        sl.dirty = false;
        var out_draft = [_]u32{ 0xCAFE, 0xBEEF };
        const draft_nf = MetalExecutor.checkAndReadFusedMtpDraftIds(bc.nf, &bc.ids, 2, VOCAB, &out_draft);
        try testing.expect(draft_nf);
        try testing.expectEqualSlices(u32, &.{ 0xCAFE, 0xBEEF }, &out_draft);
        try testing.expectError(
            error.NonFiniteLogits,
            MetalExecutor.finalizeCommitSlotCursors(&sl, &vc, mtp_next, null, null, 42, 3, 1, &pending_nb, &pending_tl, true, null, &.{ 1, 2, 3 }, draft_nf),
        );
        try testing.expectEqual(@as(u32, 42), sl.kv_pos);
        try testing.expectEqual(@as(u32, 42), sl.mtp.?.head_seq_offset);
        try testing.expectEqual(@as(u1, 0), sl.gdnBufIdx(0));
        try testing.expectEqual(@as(u32, 10), qsa_nb[0]);
        try testing.expectEqual(@as(u32, 2), qsa_tl[0]);
        try testing.expect(!sl.ple_conv_valid);
        try testing.expectEqual(@as(u32, 0), vc.active_len);
        try testing.expect(sl.dirty);
    }

    // Valid in-range draft IDs with `nonfinite_flag == 0`: copies into `out_draft` and advances cursors.
    vc.active_len = 4;
    sl.dirty = false;
    var out_ok = [_]u32{ 0, 0 };
    const ok_ids = [_]i32{ 7, 0, @intCast(VOCAB - 1) };
    const ok_nf = MetalExecutor.checkAndReadFusedMtpDraftIds(0, &ok_ids, 2, VOCAB, &out_ok);
    try testing.expect(!ok_nf);
    try testing.expectEqualSlices(u32, &.{ 0, VOCAB - 1 }, &out_ok);
    try MetalExecutor.finalizeCommitSlotCursors(&sl, &vc, mtp_next, null, null, 42, 3, 1, &pending_nb, &pending_tl, true, null, &.{ 1, 2, 3 }, ok_nf);
    try testing.expectEqual(@as(u32, 45), sl.kv_pos);
    try testing.expectEqual(@as(u32, 45), sl.mtp.?.head_seq_offset);
    try testing.expectEqual(@as(u1, 1), sl.gdnBufIdx(0));
    try testing.expectEqual(@as(u32, 11), qsa_nb[0]);
    try testing.expectEqual(@as(u32, 1), qsa_tl[0]);
    try testing.expect(sl.ple_conv_valid);
    try testing.expectEqual(@as(u32, 0), vc.active_len);
}

test "metal_executor: resetSlotState restores dflash2_tap_enabled even when clean at kv_pos=0 (#68 item 7b)" {
    const testing = std.testing;
    var logits_storage: [4]f32 = @splat(0.0);
    const logits_t = try qs.Tensor.initContiguous(null, 0, @ptrCast(&logits_storage), &.{ 1, 4 }, .float32);
    var slots = [_]forward_dataflow.SlotDataflowState{.{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .gdn_buf_idx = @splat(0),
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
    var exec: MetalExecutor = .forTest(&slots);

    exec.resetSlotState(0);
    try testing.expect(slots[0].dflash2_tap_enabled);
}

test "metal_executor: registerArchiveForApiVersion relabels compatible metal3.2 and metal4.0 units to effectiveMetalLangVer (#173)" {
    const testing = std.testing;
    const Rec = struct {
        var entries: [8]qs.PrecompiledEntry = undefined;
        var count: usize = 0;

        fn reg(_: *anyopaque, _: []const u8, batch: []const qs.PrecompiledEntry) qs.Error!void {
            for (batch) |e| {
                entries[count] = e;
                count += 1;
            }
        }
    };

    var dummy: u8 = 0;
    var vt: qs.backend.VTable = undefined;
    vt.kind = .metal;
    vt.kernelRegisterPrecompiled = Rec.reg;
    const mock_dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = std.mem.zeroes(qs.backend.DeviceInfo),
        .env = undefined,
    };

    const sha_m32: [32]u8 = @splat(0x32);
    const sha_m40: [32]u8 = @splat(0x40);
    const manifest = [_]qs.PrecompiledEntry{
        .{ .source_sha256 = sha_m32, .lang_ver = 0x00030002, .math_mode = 3 },
        .{ .source_sha256 = sha_m40, .lang_ver = 0x00040000, .math_mode = 0 },
    };
    const fake_lib = "MTLB_FAKE";

    // macOS 27 (0x00040001): BOTH metal3.2 (e.g. qs_mlx_gemm_splitk_accum_bf16_f32) and metal4.0
    // entries relabel to 0x00040001 so lookup under effectiveMetalLangVer hits AOT.
    Rec.count = 0;
    try registerArchiveForApiVersion(mock_dev, fake_lib, &manifest, 0x00040001);
    try testing.expectEqual(@as(usize, 2), Rec.count);
    try testing.expectEqualSlices(u8, &sha_m32, &Rec.entries[0].source_sha256);
    try testing.expectEqual(@as(u32, 0x00040001), Rec.entries[0].lang_ver);
    try testing.expectEqual(@as(i32, 3), Rec.entries[0].math_mode);
    try testing.expectEqualSlices(u8, &sha_m40, &Rec.entries[1].source_sha256);
    try testing.expectEqual(@as(u32, 0x00040001), Rec.entries[1].lang_ver);

    // macOS 26 (0x00040000): both compatible entries relabel to 0x00040000.
    Rec.count = 0;
    try registerArchiveForApiVersion(mock_dev, fake_lib, &manifest, 0x00040000);
    try testing.expectEqual(@as(usize, 2), Rec.count);
    try testing.expectEqual(@as(u32, 0x00040000), Rec.entries[0].lang_ver);
    try testing.expectEqual(@as(u32, 0x00040000), Rec.entries[1].lang_ver);

    // Metal 3.2 device (0x00030002): only the metal3.2 entry registers; metal4.0 NAX entry is skipped.
    Rec.count = 0;
    try registerArchiveForApiVersion(mock_dev, fake_lib, &manifest, 0x00030002);
    try testing.expectEqual(@as(usize, 1), Rec.count);
    try testing.expectEqualSlices(u8, &sha_m32, &Rec.entries[0].source_sha256);
    try testing.expectEqual(@as(u32, 0x00030002), Rec.entries[0].lang_ver);

    // Zero api_version: registers nothing.
    Rec.count = 0;
    try registerArchiveForApiVersion(mock_dev, fake_lib, &manifest, 0);
    try testing.expectEqual(@as(usize, 0), Rec.count);
}

test "metal_executor: warmModelFixedFcPipelines prewarms Q8-G64 PLE key_proj and value_proj shapes" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const MockMetal = struct {
        var dev_tok: u8 = 1;
        var kern_tok: u8 = 2;

        fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return .{
                .raw = @ptrCast(&kern_tok),
                .max_threads_per_block = 1024,
                .warp_size = 32,
                .static_tg_memory_bytes = 0,
                .written_slots = null,
            };
        }
        fn compileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, _: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            return .{
                .raw = @ptrCast(&kern_tok),
                .max_threads_per_block = 1024,
                .warp_size = 32,
                .static_tg_memory_bytes = 0,
                .written_slots = null,
            };
        }
        fn release(_: *anyopaque) void {}
    };

    var vt: qs.backend.VTable = undefined;
    vt.kind = .metal;
    vt.kernelCompile = MockMetal.compile;
    vt.kernelCompileFc = MockMetal.compileFc;
    vt.kernelRelease = MockMetal.release;
    const mock_dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&MockMetal.dev_tok),
        .info = std.mem.zeroes(qs.backend.DeviceInfo),
        .env = undefined,
    };

    const dummyTensor = struct {
        fn make(shape: []const i32, dt: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(null, 0, null, shape, dt) catch unreachable;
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
    const bfLin = struct {
        fn make(n: i32, k: i32) model_weights.LinearTensor {
            return .{ .bf16 = dummyTensor(&.{ n, k }, .bfloat16) };
        }
    }.make;

    inline for (.{ @as(i32, 2048), @as(i32, 512) }) |ple_k| {
        var pcache = qs.PipelineCache.init(alloc);
        defer pcache.deinit();

        const bf_hc: model_weights.HcTensorBlock = .{
            .hc_norm = dummyTensor(&.{2048}, .bfloat16),
            .down = bfLin(256, 8192),
            .up = bfLin(8192, 256),
        };
        const cfg = served_model.withServedSizes(.{});
        var layers = [_]model_weights.LayerTensors{.{
            .hc_attn = bf_hc,
            .hc_mlp = bf_hc,
            .attn = .{ .linear = .{
                .in_proj_qkv = bfLin(8192, 2048),
                .in_proj_z = bfLin(4096, 2048),
                .in_proj_a = bfLin(32, 2048),
                .in_proj_b = bfLin(32, 2048),
                .out_proj = bfLin(2048, 4096),
                .conv1d_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
                .a_log = dummyTensor(&.{32}, .float32),
                .dt_bias = dummyTensor(&.{32}, .bfloat16),
                .norm_w = dummyTensor(&.{128}, .bfloat16),
            } },
            .moe = .{
                .router = bfLin(256, 2048),
                .experts = .{ .bf16 = .{
                    .gu_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16),
                    .dn_w = dummyTensor(&.{ 1, 2, 2 }, .bfloat16),
                } },
                .shared_gate = bfLin(512, 2048),
                .shared_up = bfLin(512, 2048),
                .shared_down = bfLin(2048, 512),
                .shared_expert_gate = bfLin(1, 2048),
            },
            .ple = .{
                .key_proj = q8Lin(8192, ple_k),
                .value_proj = q8Lin(2048, ple_k),
                .norm_key = dummyTensor(&.{128}, .bfloat16),
                .norm_query = dummyTensor(&.{128}, .bfloat16),
                .norm_conv = dummyTensor(&.{128}, .bfloat16),
                .conv_w = dummyTensor(&.{ 8192, 4 }, .bfloat16),
            },
        }};
        var w: model_weights.LoadedQwen4Weights = .forTest(.hint8);
        w.final_mixer = bf_hc;
        w.layers = &layers;
        w.lm_head = bfLin(4, 4);

        const n_warmed = try warmModelFixedFcPipelines(mock_dev, &pcache, cfg, &w, null);
        // Expect 2 GDN norm-gate BF16 + 2 * Q8G64_KERNEL_ROWS (for ple.key_proj and ple.value_proj).
        try testing.expectEqual(@as(usize, 2 + 2 * turbonax_nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS.len), n_warmed);

        const count_after = pcache.count();
        for (turbonax_nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS) |m_rep| {
            _ = try turbonax_nax_bf16.prewarmQ8G64Fc(mock_dev, &pcache, m_rep, 8192, @intCast(ple_k));
            _ = try turbonax_nax_bf16.prewarmQ8G64Fc(mock_dev, &pcache, m_rep, 2048, @intCast(ple_k));
        }
        try testing.expectEqual(count_after, pcache.count());
    }
}

test "metal_executor: the host memory of a group step has the limits of the engine, and an error leaks nothing" {
    const testing = std.testing;
    const run = struct {
        fn run(gpa: Allocator, group_rows: u32, requests: usize) !void {
            const memory = try GroupStepMemory.create(gpa, group_rows);
            defer memory.destroy(gpa);
            try testing.expectEqual(requests, memory.requests.slots.len);
            try testing.expectEqual(@as(usize, group_rows), memory.rows.tokens.len);

            const group = try memory.takeRequests(&.{ 7, 3, 5 }, &.{ 4, 1, 2 });
            const work = memory.startWork();
            _ = try step_lists.alloc(MetalExecutor.CommitLists, work, requests);
            _ = try step_lists.alloc(MetalExecutor.PreviewLists, work, requests);
            _ = try MetalExecutor.DraftLists.init(work, requests, 5);
            _ = try forward_dataflow.GroupStepLists.init(work, requests);
            // The requests of a step are not in the work memory.
            try testing.expectEqualSlices(u32, &.{ 7, 3, 5 }, memory.requests.slots[0..3]);
            try testing.expectEqualSlices(u32, &.{ 0, 4, 5 }, group.first);
            try testing.expectEqual(@as(u32, 7), group.total);
        }
    }.run;
    for ([_][2]u32{ .{ 16, 16 }, .{ 32, 32 }, .{ 512, 256 } }) |c| {
        try testing.checkAllAllocationFailures(testing.allocator, run, .{ c[0], @as(usize, c[1]) });
    }

    const memory = try GroupStepMemory.create(testing.allocator, 16);
    defer memory.destroy(testing.allocator);
    try testing.expectError(error.InvalidShape, memory.takeRequests(&.{ 0, 1, 2 }, &.{ 8, 8, 1 }));
    const many: [17]u32 = @splat(1);
    try testing.expectError(error.InvalidShape, memory.takeRequests(&many, &many));
}

test "gdnReplayWaveSplits and planDFlash2CommitKrawBytes invariants" {
    const testing = std.testing;
    const z = MetalExecutor.gdnReplayWaveSplits(0);
    try testing.expectEqual(@as(usize, 0), z.s1);
    try testing.expectEqual(@as(usize, 0), z.s2);

    const one = MetalExecutor.gdnReplayWaveSplits(1);
    try testing.expectEqual(@as(usize, 0), one.s1);
    try testing.expectEqual(@as(usize, 0), one.s2);

    const two = MetalExecutor.gdnReplayWaveSplits(2);
    try testing.expectEqual(@as(usize, 0), two.s1);
    try testing.expectEqual(@as(usize, 1), two.s2);

    const three = MetalExecutor.gdnReplayWaveSplits(3);
    try testing.expectEqual(@as(usize, 1), three.s1);
    try testing.expectEqual(@as(usize, 2), three.s2);

    const full = MetalExecutor.gdnReplayWaveSplits(30);
    try testing.expectEqual(@as(usize, 12), full.s1);
    try testing.expectEqual(@as(usize, 24), full.s2);

    // Pin `planDFlash2CommitKrawBytes` to the exact ScratchCursor layout of Wave 1's `kraw_list`
    // upper bound (`full_layers` x `[MAX_VERIFY_TOKENS, max(head_dim, 128)] bf16`).
    const cfg = served_model.withServedSizes(.{});
    try testing.expectEqual(@as(u64, 0), MetalExecutor.planDFlash2CommitKrawBytes(cfg, 0));
    var expected_cur = drafter_dflash2.ScratchCursor.initPlan();
    const hd: i32 = @intCast(@max(cfg.qsa.head_dim, 128));
    for (0..10) |_| {
        _ = expected_cur.allocTensor(&.{ @intCast(spec_decode.MAX_VERIFY_TOKENS), hd }, .bfloat16) catch unreachable;
    }
    const kraw_10 = MetalExecutor.planDFlash2CommitKrawBytes(cfg, 10);
    try testing.expectEqual(@as(u64, expected_cur.high_water), kraw_10);
    try testing.expect(kraw_10 >= 10 * spec_decode.MAX_VERIFY_TOKENS * @as(u64, @intCast(hd)) * 2);
}

test "CommitLists.stageQsaGroups preserves active_len in r.rows and k_commit in acc_gpu for non-linear paths" {
    const testing = std.testing;
    const dummyTensor = struct {
        fn make(shape: []const i32, dt: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, null, shape, dt) catch unreachable;
        }
    }.make;

    var raw_backing: [4096]u8 align(16) = @splat(0);
    var scratch: qs.Arena = .{
        .buf = .{
            .vt = undefined,
            .raw = @ptrFromInt(0x2000),
            .ptr = raw_backing[0..].ptr,
            .len = raw_backing.len,
            .domain = .unified_shared,
        },
    };

    const pool_k_0 = [_]qs.Tensor{dummyTensor(&.{ 2, 2, 256, 256 }, .bfloat16)};
    const pool_v_0 = [_]qs.Tensor{dummyTensor(&.{ 2, 2, 256, 256 }, .bfloat16)};
    const pool_idx_0 = [_]qs.Tensor{dummyTensor(&.{ 2, 64, 128 }, .bfloat16)};
    const pool_tail_0 = [_]qs.Tensor{dummyTensor(&.{ 2, 4, 128 }, .bfloat16)};

    const pool_k_1 = [_]qs.Tensor{dummyTensor(&.{ 1, 2, 256, 256 }, .bfloat16)};
    const pool_v_1 = [_]qs.Tensor{dummyTensor(&.{ 1, 2, 256, 256 }, .bfloat16)};
    const pool_idx_1 = [_]qs.Tensor{dummyTensor(&.{ 1, 64, 128 }, .bfloat16)};
    const pool_tail_1 = [_]qs.Tensor{dummyTensor(&.{ 1, 4, 128 }, .bfloat16)};

    var sl0: forward_dataflow.SlotDataflowState = .{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .logits_f32 = dummyTensor(&.{ 1, 1 }, .float32),
        .qsa_pool = .{
            .block_id = 0xA000,
            .place = 0,
            .kv_k_pools = &pool_k_0,
            .kv_v_pools = &pool_v_0,
            .qsa_k_pools = &pool_idx_0,
            .qsa_k_raw_tails = &pool_tail_0,
        },
    };
    var sl1 = sl0;
    sl1.qsa_pool.?.place = 1;
    var sl2 = sl0;
    sl2.qsa_pool = .{
        .block_id = 0xB000,
        .place = 0,
        .kv_k_pools = &pool_k_1,
        .kv_v_pools = &pool_v_1,
        .qsa_k_pools = &pool_idx_1,
        .qsa_k_raw_tails = &pool_tail_1,
    };

    var vc0: spec_decode.VerifyCaptureState = .{
        .active_len = 4,
        .active_kv_pos = 100,
        .qsa_group_rows = .{ .first = 0, .step_rows = 9 },
    };
    var vc1: spec_decode.VerifyCaptureState = .{
        .active_len = 3,
        .active_kv_pos = 120,
        .qsa_group_rows = .{ .first = 4, .step_rows = 9 },
    };
    var vc2: spec_decode.VerifyCaptureState = .{
        .active_len = 2,
        .active_kv_pos = 140,
        .qsa_group_rows = .{ .first = 7, .step_rows = 9 },
    };

    var stages = [_]MetalExecutor.CommitLists.Stage{
        .{ .sl = &sl0, .vc = &vc0, .gdn_alt = &.{}, .conv_alt = &.{}, .k_commit = 2, .base_pos = 100, .active_len = 4, .need_gdn_replay = false, .need_path_gather = false },
        .{ .sl = &sl1, .vc = &vc1, .gdn_alt = &.{}, .conv_alt = &.{}, .k_commit = 1, .base_pos = 120, .active_len = 3, .need_gdn_replay = false, .need_path_gather = false },
        .{ .sl = &sl2, .vc = &vc2, .gdn_alt = &.{}, .conv_alt = &.{}, .k_commit = 2, .base_pos = 140, .active_len = 2, .need_gdn_replay = false, .need_path_gather = false },
    };
    var pools: [3]forward_dataflow.QsaLayerPools = undefined;
    var qsa_requests: [3]turbonax_qsa.many_requests.Request = undefined;
    var qsa_groups: [3]MetalExecutor.CommitLists.QsaGroup = undefined;
    const lists: MetalExecutor.CommitLists = .{
        .stages = &stages,
        .pools = &pools,
        .qsa_requests = &qsa_requests,
        .qsa_groups = &qsa_groups,
        .append_of = &.{},
        .append_items = &.{},
        .append_plans = &.{},
    };

    const p0 = [_]u32{ 0, 3 }; // non-linear branch: node 3 >= k_commit (2), must pass `node < r.rows` (4)!
    const p1 = [_]u32{0};
    const p2 = [_]u32{ 0, 1 };
    const commits = [_]MetalExecutor.GroupCommitItem{
        .{ .slot = 0, .accepted = 1, .verified_tokens = &.{ 10, 11 }, .accepted_path = &p0 },
        .{ .slot = 1, .accepted = 0, .verified_tokens = &.{20}, .accepted_path = &p1 },
        .{ .slot = 2, .accepted = 1, .verified_tokens = &.{ 30, 31 }, .accepted_path = &p2 },
    };
    var path: [9]i32 = @splat(-1);
    const groups = try lists.stageQsaGroups(&scratch, &commits, &path);

    try testing.expectEqual(@as(usize, 2), groups.len);
    // Block 0: two requests with `r.rows == active_len` and `acc_gpu == k_commit`.
    try testing.expectEqual(@as(usize, 2), groups[0].requests.len);
    try testing.expectEqual(@as(u32, 4), groups[0].requests[0].rows);
    try testing.expectEqual(@as(u32, 0), groups[0].requests[0].row0);
    try testing.expectEqual(@as(u32, 3), groups[0].requests[1].rows);
    try testing.expectEqual(@as(u32, 4), groups[0].requests[1].row0);
    try testing.expectEqualSlices(i32, &.{ 2, 1 }, groups[0].acc_gpu.hostSlice(i32).?[0..2]);

    // Block 1: one request.
    try testing.expectEqual(@as(usize, 1), groups[1].requests.len);
    try testing.expectEqual(@as(u32, 2), groups[1].requests[0].rows);
    try testing.expectEqual(@as(u32, 7), groups[1].requests[0].row0);
    try testing.expectEqualSlices(i32, &.{2}, groups[1].acc_gpu.hostSlice(i32).?[0..1]);

    // Path entries written at each request's `row0..row0+k_commit`.
    try testing.expectEqualSlices(i32, &.{ 0, 3 }, path[0..2]);
    try testing.expectEqualSlices(i32, &.{0}, path[4..5]);
    try testing.expectEqualSlices(i32, &.{ 0, 1 }, path[7..9]);
}

test "MetalExecutor.checkSharedQsaCommit enforces per-block ordering, place uniqueness, and active_len bounds" {
    const testing = std.testing;
    const dummyTensor = struct {
        fn make(shape: []const i32, dt: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, null, shape, dt) catch unreachable;
        }
    }.make;

    var kv_k = [_]qs.Tensor{dummyTensor(&.{ 1, 2, 128, 256 }, .bfloat16)};
    var kv_v = [_]qs.Tensor{dummyTensor(&.{ 1, 2, 128, 256 }, .bfloat16)};
    var idx_p = [_]qs.Tensor{dummyTensor(&.{ 32, 128 }, .bfloat16)};
    var tail_p = [_]qs.Tensor{dummyTensor(&.{ 4, 128 }, .bfloat16)};
    var nb_cached_0 = [_]u32{25}; // pos 100 / 4
    var tail_len_0 = [_]u32{0}; // pos 100 % 4
    var nb_cached_1 = [_]u32{26}; // pos 105 / 4
    var tail_len_1 = [_]u32{1}; // pos 105 % 4

    const blk_a_k = [_]qs.Tensor{dummyTensor(&.{ 4, 2, 128, 256 }, .bfloat16)};
    const blk_a_v = [_]qs.Tensor{dummyTensor(&.{ 4, 2, 128, 256 }, .bfloat16)};
    const blk_a_idx = [_]qs.Tensor{dummyTensor(&.{ 4, 32, 128 }, .bfloat16)};
    const blk_a_tail = [_]qs.Tensor{dummyTensor(&.{ 4, 4, 128 }, .bfloat16)};

    const blk_b_k = [_]qs.Tensor{dummyTensor(&.{ 2, 2, 128, 256 }, .bfloat16)};
    const blk_b_v = [_]qs.Tensor{dummyTensor(&.{ 2, 2, 128, 256 }, .bfloat16)};
    const blk_b_idx = [_]qs.Tensor{dummyTensor(&.{ 2, 32, 128 }, .bfloat16)};
    const blk_b_tail = [_]qs.Tensor{dummyTensor(&.{ 2, 4, 128 }, .bfloat16)};

    const baseSlot = forward_dataflow.SlotDataflowState{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .kv_k_caches = &kv_k,
        .kv_v_caches = &kv_v,
        .qsa_k_pools = &idx_p,
        .qsa_k_raw_tails = &tail_p,
        .qsa_nb_cached = &nb_cached_0,
        .qsa_k_tail_lens = &tail_len_0,
        .logits_f32 = dummyTensor(&.{ 1, 1 }, .float32),
        .qsa_pool = .{
            .block_id = 0xA000,
            .place = 0,
            .kv_k_pools = &blk_a_k,
            .kv_v_pools = &blk_a_v,
            .qsa_k_pools = &blk_a_idx,
            .qsa_k_raw_tails = &blk_a_tail,
        },
        .verify_capture = .{
            .active_len = 4,
            .active_kv_pos = 100,
            .qsa_group_rows = .{ .first = 4, .step_rows = 12 },
        },
    };

    // Interleaved blocks: Block A (row0=4), Block B (row0=0), Block A (row0=8).
    // Globally out of row order, but ascending per block -> MUST be accepted.
    var sl_a0 = baseSlot;
    var sl_b0 = baseSlot;
    sl_b0.qsa_nb_cached = &nb_cached_1;
    sl_b0.qsa_k_tail_lens = &tail_len_1;
    sl_b0.qsa_pool = .{
        .block_id = 0xB000,
        .place = 1,
        .kv_k_pools = &blk_b_k,
        .kv_v_pools = &blk_b_v,
        .qsa_k_pools = &blk_b_idx,
        .qsa_k_raw_tails = &blk_b_tail,
    };
    sl_b0.verify_capture = .{
        .active_len = 4,
        .active_kv_pos = 105,
        .qsa_group_rows = .{ .first = 0, .step_rows = 12 },
    };
    var sl_a1 = baseSlot;
    sl_a1.qsa_pool.?.place = 2;
    sl_a1.verify_capture = .{
        .active_len = 4,
        .active_kv_pos = 100,
        .qsa_group_rows = .{ .first = 8, .step_rows = 12 },
    };

    const p2 = [_]u32{ 0, 1 };
    const commits_ok = [_]MetalExecutor.GroupCommitItem{
        .{ .slot = 0, .accepted = 1, .verified_tokens = &.{ 1, 2 }, .accepted_path = &p2 },
        .{ .slot = 1, .accepted = 0, .verified_tokens = &.{3}, .accepted_path = p2[0..1] },
        .{ .slot = 2, .accepted = 1, .verified_tokens = &.{ 4, 5 }, .accepted_path = &p2 },
    };
    try testing.expectEqual(
        MetalExecutor.SharedQsaCommitCheck{ .ok = 12 },
        MetalExecutor.checkSharedQsaCommit(&.{ &sl_a0, &sl_b0, &sl_a1 }, &commits_ok, 1, 4, 64),
    );

    // Refused: per-block rows unordered (Block A row0=8 before row0=4).
    try testing.expectEqual(
        MetalExecutor.SharedQsaCommitCheck{ .refused = .block_rows_unordered },
        MetalExecutor.checkSharedQsaCommit(&.{ &sl_a1, &sl_a0 }, commits_ok[0..2], 1, 4, 64),
    );

    // Refused: duplicate place in same pool block.
    var sl_dup = sl_a1;
    sl_dup.qsa_pool.?.place = 0;
    try testing.expectEqual(
        MetalExecutor.SharedQsaCommitCheck{ .refused = .duplicate_place },
        MetalExecutor.checkSharedQsaCommit(&.{ &sl_a0, &sl_dup }, commits_ok[0..2], 1, 4, 64),
    );

    // Refused: `base_pos + active_len > cap_eff` (125 + 4 = 129 > 128), even though `base_pos + k_commit = 126 <= 128`.
    var nb_edge = [_]u32{31}; // 125 / 4
    var tl_edge = [_]u32{1}; // 125 % 4
    var sl_cap = sl_a0;
    sl_cap.qsa_nb_cached = &nb_edge;
    sl_cap.qsa_k_tail_lens = &tl_edge;
    sl_cap.verify_capture.?.active_kv_pos = 125;
    try testing.expectEqual(
        MetalExecutor.SharedQsaCommitCheck{ .refused = .pool_state_mismatch },
        MetalExecutor.checkSharedQsaCommit(&.{&sl_cap}, commits_ok[1..2], 1, 4, 64),
    );

    // Refused: `active_len > MAX_ROWS` and `gr.first + active_len > step_rows`.
    var sl_wide = sl_a0;
    sl_wide.verify_capture.?.active_len = turbonax_qsa.many_requests.MAX_ROWS + 1;
    try testing.expectEqual(
        MetalExecutor.SharedQsaCommitCheck{ .refused = .invalid_active_len },
        MetalExecutor.checkSharedQsaCommit(&.{&sl_wide}, commits_ok[0..1], 1, 4, 64),
    );
    var sl_oob = sl_a1;
    sl_oob.verify_capture.?.qsa_group_rows.?.first = 9; // 9 + 4 = 13 > 12
    try testing.expectEqual(
        MetalExecutor.SharedQsaCommitCheck{ .refused = .row_span_oob },
        MetalExecutor.checkSharedQsaCommit(&.{&sl_oob}, commits_ok[0..1], 1, 4, 64),
    );
}
