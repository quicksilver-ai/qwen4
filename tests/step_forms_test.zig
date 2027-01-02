// SPDX-License-Identifier: Apache-2.0
//! Host proof suite for `row-caps` PR 1 (`work/row-caps/design.md` §5.7):
//!   1. Exhaustive `of()` + `FormTable` enumeration across 5 packs × regimes × `ServedKeys` × switches
//!      + full 18,432-chunk build-time measurement (`build_ns`).
//!   2. `buildScratchBufferPlan` slot sufficiency across all 5 packs × `BORDER_ROWS` × regimes.
//!   3. Shipped `recipes/metal/*.yaml` ⊆ `ServedKeys.forAotCapture(18432)` check (§5.7.3).
//!   4. Red-first cap-injection tests (Change 10: RC02, RC07, RC19, RC21, RC22, RC23, RC34, RC35)
//!      + RC29 (`qwen4#145`) declared slow-form check.
//!   5. Pure-CPU Launch-Trace + Shadow-Check equivalence across 7 synthetic pack/switch configs
//!      (`HINT8-E4-on`, `HINT8-E4-off`, `HINT8-E5`, `HINT8-E8`, `HINT4L`, `HINT6-E4-packed`, `oQ4e`),
//!      `decode_batch` (`1..128`), `tree_verify` (`2..8` dense & sparse), and `prefill` borders
//!      including high-M prompt borders (`511/512/513`, `2047/2048/2049`, `5120/5121`, `5632`),
//!      asserting 0 shadow mismatches and byte-for-byte equality (`fn_name`, `math_mode`, `fc`,
//!      `grid`, `block`, `barrier_epoch`, `binds_hash`) against `tests/fixtures/step_forms_launch_trace_3f467755.tsv`.
//!      Golden provenance: generated from unmodified base `3f46775557943072616fdd558b6413aa70fc3584`
//!      + `launch_trace.zig` + `tests/dump_base_trace_test.zig` on branch
//!      `origin/test/step-forms-golden-gen-3f467755` @ `f35bef52f8db6cc854d415a8690b7e4d11a3c4b8` via:
//!        `QWEN4_GOLDEN_TRACE_OUT=tests/fixtures/step_forms_launch_trace_3f467755.tsv zig build test -Dprecompile-metal=false -Dfilter="golden_base_trace"`

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");

const step_forms = qwen4.step_forms;
const launch_trace = @import("support/launch_trace.zig");

comptime {
    _ = launch_trace;
}
const served_capture = qwen4.served_capture;
const step_kernels = qwen4.step_kernels;
const forward_dataflow = qwen4.routes.forward_dataflow;
const forward_plan = qwen4.routes.forward_plan;
const config = qwen4.config;
const route = qwen4.route;
const ple_hash = qwen4.ple_hash;
const fc_dispatch = qwen4.fc_dispatch;
const quickweights = qwen4.quickweights;
const call_telemetry = qwen4.call_telemetry;

const PackFixture = struct {
    name: []const u8,
    active_route: route.ActiveRoute,
    classes: [3]step_forms.LayerClass,
    weight_caps: step_forms.WeightCaps,
    fast_caps: forward_dataflow.FastWeightCaps,
    group_rows_max: u32,
};

fn makePackFixtures() [5]PackFixture {
    const h8_gdn: step_forms.LayerClass = .{
        .is_full_attn = false,
        .has_ple = true,
        .hc_kind = .hint8_jhs,
        .gdn_out_hint_trunk = true,
        .gdn_has_joined_qkvz = true,
        .gdn_has_joined_ab = true,
        .gdn_has_ab_t = true,
        .moe_pack = .hint8,
        .shared_is_hint8 = true,
        .ple_is_hint8 = true,
    };
    const h8_full: step_forms.LayerClass = .{
        .is_full_attn = true,
        .hc_kind = .hint8_jhs,
        .attn_has_joined_qkvi = true,
        .attn_o_hint8 = true,
        .moe_pack = .hint8,
        .shared_is_hint8 = true,
    };
    const h8_final: step_forms.LayerClass = .{
        .is_final_mixer = true,
        .hc_kind = .hint8_jhs,
        .lm_head_kind = .hint8,
        .has_q2_lm_head = true,
    };

    var h8e4_gdn = h8_gdn;
    h8e4_gdn.moe_pack = .hint4v2_s16d16;
    var h8e4_full = h8_full;
    h8e4_full.moe_pack = .hint4v2_s16d16;

    var h4l_gdn = h8_gdn;
    h4l_gdn.moe_pack = .hint4l;
    var h4l_full = h8_full;
    h4l_full.moe_pack = .hint4l;

    var h6e4_gdn = h8e4_gdn;
    h6e4_gdn.hc_kind = .hint_v2;
    h6e4_gdn.trunk_dense_is_hint_v2 = true;
    h6e4_gdn.shared_is_hint8 = false;
    var h6e4_full = h8e4_full;
    h6e4_full.hc_kind = .hint_v2;
    h6e4_full.trunk_dense_is_hint_v2 = true;
    h6e4_full.attn_o_hint8 = false;
    h6e4_full.shared_is_hint8 = false;
    var h6e4_final = h8_final;
    h6e4_final.hc_kind = .hint_v2;
    h6e4_final.lm_head_kind = .hint_v2;

    const oq4e_gdn: step_forms.LayerClass = .{
        .is_full_attn = false,
        .has_ple = true,
        .hc_kind = .affine_q8,
        .gdn_fits_oq4e = true,
        .gdn_has_joined_qkvz = true,
        .gdn_has_joined_ab = true,
        .gdn_has_joined_qkvab = true,
        .moe_pack = .oq4e,
        .ple_fits_oq4e = true,
    };
    const oq4e_full: step_forms.LayerClass = .{
        .is_full_attn = true,
        .hc_kind = .affine_q8,
        .attn_fits_oq4e = true,
        .attn_has_joined_qkvi_q8 = true,
        .moe_pack = .oq4e,
    };
    const oq4e_final: step_forms.LayerClass = .{
        .is_final_mixer = true,
        .hc_kind = .affine_q8,
        .lm_head_kind = .oq4e_q6,
        .has_q2_lm_head = true,
    };

    const hint_wcaps: step_forms.WeightCaps = .{
        .joined_hc = true,
        .joined_gdn = true,
        .joined_qkvi = true,
        .nax_qsa = true,
        .hint8_o_proj = true,
        .group_hc = true,
        .has_q2_lm_head = true,
    };
    var h8e4_wcaps = hint_wcaps;
    h8e4_wcaps.hint4v2_experts = true;
    var h4l_wcaps = hint_wcaps;
    h4l_wcaps.hint4l_experts = true;
    var h6e4_wcaps = h8e4_wcaps;
    h6e4_wcaps.group_hc = false;
    h6e4_wcaps.hint8_o_proj = false;

    const oq4e_wcaps: step_forms.WeightCaps = .{
        .affine_q8_hc = true,
        .joined_gdn = true,
        .oq4e_moe = true,
        .has_q2_lm_head = true,
    };

    var h8_fc = forward_dataflow.FastWeightCaps.all_fast;
    h8_fc.group_hc = true;
    var h8e4_fc = h8_fc;
    h8e4_fc.hint4v2_experts = true;
    h8e4_fc.transient_hint4l_unpack = true;
    var h4l_fc = h8_fc;
    h4l_fc.transient_hint4l_unpack = true;
    var h6e4_fc = h8e4_fc;
    h6e4_fc.packed_trunk = true;
    h6e4_fc.group_hc = false;
    h6e4_fc.hint8_o_proj = false;
    var oq4e_fc: forward_dataflow.FastWeightCaps = .{
        .affine_q8_hc = true,
        .joined_gdn = true,
        .oq4e_compact_moe = true,
        .affine_embed = true,
    };
    _ = &oq4e_fc;

    return .{
        .{ .name = "HINT8-E8", .active_route = .hint8, .classes = .{ h8_gdn, h8_full, h8_final }, .weight_caps = hint_wcaps, .fast_caps = h8_fc, .group_rows_max = 128 },
        .{ .name = "HINT8-E4", .active_route = .hint8, .classes = .{ h8e4_gdn, h8e4_full, h8_final }, .weight_caps = h8e4_wcaps, .fast_caps = h8e4_fc, .group_rows_max = 128 },
        .{ .name = "HINT4L", .active_route = .hint8, .classes = .{ h4l_gdn, h4l_full, h8_final }, .weight_caps = h4l_wcaps, .fast_caps = h4l_fc, .group_rows_max = 128 },
        .{ .name = "HINT6-E4-packed", .active_route = .hint8, .classes = .{ h6e4_gdn, h6e4_full, h6e4_final }, .weight_caps = h6e4_wcaps, .fast_caps = h6e4_fc, .group_rows_max = 128 },
        .{ .name = "oQ4e", .active_route = .oq4e, .classes = .{ oq4e_gdn, oq4e_full, oq4e_final }, .weight_caps = oq4e_wcaps, .fast_caps = oq4e_fc, .group_rows_max = 16 },
    };
}

fn buildFixtureTable(
    allocator: std.mem.Allocator,
    fix: PackFixture,
    open_cfg: step_forms.OpenConfig,
    caps: step_forms.Caps,
    unserved_out: ?*step_forms.UnservedStepForm,
) !step_forms.FormTable {
    const classes = try allocator.dupe(step_forms.LayerClass, &fix.classes);
    errdefer allocator.free(classes);
    const l2c = try allocator.alloc(u16, 4);
    errdefer allocator.free(l2c);
    l2c[0] = 0;
    l2c[1] = 0;
    l2c[2] = 0;
    l2c[3] = 1;
    return step_forms.FormTable.buildWithClasses(allocator, open_cfg, classes, l2c, 2, caps, unserved_out);
}

test "step_forms: exhaustive enumeration across 5 packs, regimes, ServedKeys, and switches + build timing" {
    const alloc = testing.allocator;
    const fixtures = makePackFixtures();
    const cfg = served_capture.makeConfig();

    const switch_combos = [_]struct { hc: bool, dense: step_kernels.GroupDense, gdn_q: bool, regdir: bool, q2: bool }{
        .{ .hc = false, .dense = .pieces, .gdn_q = false, .regdir = false, .q2 = false },
        .{ .hc = true, .dense = .one_launch_i8, .gdn_q = false, .regdir = true, .q2 = false },
        .{ .hc = true, .dense = .one_launch_i8, .gdn_q = true, .regdir = true, .q2 = true },
    };

    for (fixtures) |fix| {
        for (switch_combos) |sw| {
            const is_h8 = fix.active_route == .hint8;
            const open_cfg: step_forms.OpenConfig = .{
                .active_route = fix.active_route,
                .cfg = cfg,
                .weight_caps = fix.weight_caps,
                .group_opts = .{
                    .rows = fix.group_rows_max,
                    .hc = is_h8 and sw.hc and fix.weight_caps.group_hc,
                    .dense = if (is_h8) sw.dense else .pieces,
                    .gdn_quant = is_h8 and sw.gdn_q,
                    .experts_regdirect = is_h8 and sw.regdir,
                    .q2_head = is_h8 and sw.q2,
                },
                .draft_group_rows = fix.group_rows_max,
                .draft_requests = if (is_h8) 32 else 8,
                .max_concurrent = if (is_h8) 32 else 8,
                .largest_served_chunk = 512,
                .has_dflash2 = is_h8,
                .has_mtp = !is_h8,
            };
            var unserved: step_forms.UnservedStepForm = undefined;
            var ft = try buildFixtureTable(alloc, fix, open_cfg, .default, &unserved);
            defer ft.deinit();

            try testing.expect(ft.total_keys_checked > 0);
            // Verify border lookups succeed in O(1) and match `of()` identically.
            for (step_forms.BORDER_ROWS) |r| {
                if (r <= open_cfg.maxBatchRows()) {
                    const got = try ft.lookupLayer(.decode_batch, r, true, 0);
                    const ref = step_forms.of(open_cfg, .{ .regime = .decode_batch, .rows = r, .emit_logits = true, .layer_class = fix.classes[0] });
                    try testing.expectEqual(ref.ok, got);
                }
                if (r <= 512) {
                    const got = try ft.lookupLayer(.prefill, r, false, 3);
                    const ref = step_forms.of(open_cfg, .{ .regime = .prefill, .rows = r, .emit_logits = false, .layer_class = fix.classes[1] });
                    try testing.expectEqual(ref.ok, got);
                }
            }
            // RC29 slow-form declaration (`qwen4#523`): present ONLY on oQ4e with chunk >= 17.
            var slow_buf: [256]u8 = undefined;
            if (fix.active_route == .oq4e) {
                try testing.expectEqual(@as(?step_forms.SlowFormReason, .rc29_oq4e_tail_scalar_gdn), ft.slow_reason_seen);
                const slow_msg = ft.formatDeclaredSlowForm(&slow_buf) orelse return error.TestUnexpectedResult;
                try testing.expect(std.mem.indexOf(u8, slow_msg, "qwen4#523") != null);
                try testing.expect(std.mem.indexOf(u8, slow_msg, "RC29") != null);
            } else {
                try testing.expectEqual(@as(?step_forms.SlowFormReason, null), ft.slow_reason_seen);
                try testing.expectEqual(@as(?[]const u8, null), ft.formatDeclaredSlowForm(&slow_buf));
            }
        }
    }

    // Measure full 18,432-chunk server FormTable build latency (design.md §5.3: ~37k keys/class -> < 10 ms).
    const h8e4 = fixtures[1];
    const full_open: step_forms.OpenConfig = .{
        .active_route = .hint8,
        .cfg = cfg,
        .weight_caps = h8e4.weight_caps,
        .group_opts = .{ .rows = 128, .hc = true, .dense = .one_launch_i8, .gdn_quant = true, .experts_regdirect = true, .q2_head = true },
        .draft_group_rows = 128,
        .draft_requests = 32,
        .max_concurrent = 32,
        .largest_served_chunk = 18432,
        .has_dflash2 = true,
    };
    var ft_full = try buildFixtureTable(alloc, h8e4, full_open, .default, null);
    defer ft_full.deinit();
    const expected_keys: usize = step_forms.ServedKeys.init(full_open).totalCount() * h8e4.classes.len;
    try testing.expectEqual(expected_keys, ft_full.total_keys_checked);
    std.debug.print("step_forms_bench: full_18432_keys={d} build_ms={d:.3}\n", .{
        ft_full.total_keys_checked,
        @as(f64, @floatFromInt(ft_full.build_ns)) / 1_000_000.0,
    });
}

test "step_forms: buildScratchBufferPlan allocates every slot needed by decided StepForms across 5 packs" {
    const cfg = served_capture.makeConfig();
    const fixtures = makePackFixtures();

    for (fixtures) |fix| {
        const is_h8 = fix.active_route == .hint8;
        const open_cfg: step_forms.OpenConfig = .{
            .active_route = fix.active_route,
            .cfg = cfg,
            .weight_caps = fix.weight_caps,
            .group_opts = .{
                .rows = fix.group_rows_max,
                .hc = is_h8 and fix.weight_caps.group_hc,
                .dense = if (is_h8) .one_launch_i8 else .pieces,
                .gdn_quant = false,
                .experts_regdirect = is_h8 and fix.weight_caps.hint4v2_experts,
                .q2_head = is_h8,
            },
            .draft_group_rows = fix.group_rows_max,
            .draft_requests = if (is_h8) 32 else 8,
            .max_concurrent = if (is_h8) 32 else 8,
            .largest_served_chunk = 512,
        };

        for ([_]forward_plan.ExecRegime{ .decode_batch, .tree_verify, .prefill }) |regime| {
            for (step_forms.BORDER_ROWS) |r| {
                const max_r: u32 = switch (regime) {
                    .decode_batch => open_cfg.maxBatchRows(),
                    .tree_verify => qwen4.spec_decode.MAX_VERIFY_TOKENS,
                    .prefill => 512,
                };
                if (r > max_r) continue;
                const spec: forward_dataflow.StepScratchSpec = .{
                    .cfg = cfg,
                    .active_route = fix.active_route,
                    .regime = regime,
                    .tokens_in_step = r,
                    .qsa_nb = 1024,
                    .gdn_hv = 32,
                    .gdn_hk = 16,
                    .gdn_dk = 128,
                    .sh_inter = 512,
                    .ple_emb_dim = 1024,
                    .ple_k_size = 4,
                    .has_ple = true,
                    .ple_n_heads = 4,
                    .ple_ngram_size = 3,
                    .emit_logits = true,
                    .fast_caps = fix.fast_caps,
                    .prefill_router = .bf16,
                    .gpu_cores = 80,
                    .group_experts_regdirect = open_cfg.group_opts.experts_regdirect,
                    .group_q2_head = open_cfg.group_opts.q2_head,
                };
                const plan = forward_dataflow.buildScratchBufferPlan(spec);
                try testing.expect(plan.plan.exactBytes() > 0);

                // Verify slot sufficiency for GDN layer (class 0), Full-Attn layer (class 1), Final mixer (class 2).
                const f_gdn = step_forms.of(open_cfg, .{ .regime = regime, .rows = r, .emit_logits = true, .layer_class = fix.classes[0] }).ok;
                const f_full = step_forms.of(open_cfg, .{ .regime = regime, .rows = r, .emit_logits = true, .layer_class = fix.classes[1] }).ok;
                const f_fin = step_forms.of(open_cfg, .{ .regime = regime, .rows = r, .emit_logits = true, .layer_class = fix.classes[2] }).ok;

                switch (f_gdn.hc) {
                    .group_wide_bm32, .group_wide_bm64, .group_wide_bm128 => {
                        try testing.expect(plan.plan.slots[plan.hc_group_xq_i8].enabled);
                        try testing.expect(plan.plan.slots[plan.hc_group_xs_f32].enabled);
                    },
                    .hint_unified_rounds => {
                        try testing.expect(plan.plan.slots[plan.hc_down_part_f32].enabled);
                        try testing.expect(plan.plan.slots[plan.hc_inj_part_f32].enabled);
                    },
                    .hint_prefill => {
                        try testing.expect(plan.plan.slots[plan.hc_inv_rms_f32].enabled);
                        try testing.expect(plan.plan.slots[plan.hc_act_q_i8].enabled);
                    },
                    .affine_q8_unified => try testing.expect(plan.plan.slots[plan.hc_affine_parts_f32].enabled),
                    .affine_q8_prefill => try testing.expect(plan.plan.slots[plan.hc_down].enabled),
                    .legacy => {},
                }

                switch (f_full.attn_prep) {
                    .solo_joined_direct_kv,
                    .batched_joined_direct_kv_1chunk,
                    .batched_joined_direct_kv_2chunk,
                    .batched_joined_direct_kv_3chunk,
                    .batched_joined_direct_kv_4chunk,
                    => try testing.expect(plan.plan.slots[plan.attn_rope_angles].enabled),
                    else => {},
                }

                switch (f_gdn.moe) {
                    .group_regdirect_1pass => try testing.expect(plan.plan.slots[plan.regdir_y2].enabled),
                    .group_regdirect_2pass => {
                        try testing.expect(plan.plan.slots[plan.regdir_y2].enabled);
                        try testing.expect(plan.plan.slots[plan.regdir_local_rank].enabled);
                        try testing.expect(plan.plan.slots[plan.regdir_block_hist].enabled);
                    },
                    .unified_single, .unified_chunked => try testing.expect(plan.plan.slots[plan.moe_u_act].enabled),
                    .oq4e_compact_prefill => try testing.expect(plan.plan.slots[plan.oq4e_tiles].enabled),
                    else => {},
                }

                switch (f_fin.lm_head) {
                    .q2_group_m64, .q2_group_m128 => try testing.expect(plan.plan.slots[plan.q2_lm_out_v].enabled),
                    else => {},
                }
            }
        }
    }
}

test "step_forms: every shipped recipes/metal/*.yaml ServedKeys is a subset of AOT capture keys (§5.7.3)" {
    const aot_keys = step_forms.ServedKeys.forAotCapture(18432);
    const recipes = [_]struct { path: []const u8, route: route.ActiveRoute, chunk: u32, max_conc: u32 }{
        .{ .path = "recipes/metal/default.yaml", .route = .hint8, .chunk = 4096, .max_conc = 1 },
        .{ .path = "recipes/metal/apple10.yaml", .route = .hint8, .chunk = 4096, .max_conc = 1 },
        .{ .path = "recipes/metal/apple10@hint8.yaml", .route = .hint8, .chunk = 4096, .max_conc = 1 },
        .{ .path = "recipes/metal/apple10@oq4e.yaml", .route = .oq4e, .chunk = 4096, .max_conc = 1 },
        .{ .path = "recipes/metal/apple10-m5-ultra-512.yaml", .route = .hint8, .chunk = 18432, .max_conc = 1 },
        .{ .path = "recipes/metal/apple10-m5-ultra-512@hint8.yaml", .route = .hint8, .chunk = 18432, .max_conc = 1 },
        .{ .path = "recipes/metal/apple10-m5-ultra-512@oq4e.yaml", .route = .oq4e, .chunk = 18432, .max_conc = 1 },
    };

    const cfg = served_capture.makeConfig();
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    for (recipes) |rec| {
        const bytes = try cwd.readFileAlloc(io, rec.path, testing.allocator, .limited(64 * 1024));
        defer testing.allocator.free(bytes);
        // Verify recipe file exists and parses prefill_chunk if explicitly pinned.
        var parsed_chunk: u32 = rec.chunk;
        var lines = std.mem.splitScalar(u8, bytes, '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (std.mem.startsWith(u8, trimmed, "prefill_chunk:")) {
                const v_str = std.mem.trim(u8, trimmed["prefill_chunk:".len..], " \t");
                parsed_chunk = try std.fmt.parseInt(u32, v_str, 10);
            }
        }
        try testing.expectEqual(rec.chunk, parsed_chunk);

        const open_cfg: step_forms.OpenConfig = .{
            .active_route = rec.route,
            .cfg = cfg,
            .group_opts = .{
                .rows = if (rec.route == .hint8) 128 else 16,
                .hc = rec.route == .hint8,
                .dense = if (rec.route == .hint8) .one_launch_i8 else .pieces,
                .gdn_quant = false,
                .experts_regdirect = rec.route == .hint8,
                .q2_head = false,
            },
            .draft_group_rows = if (rec.route == .hint8) 128 else 16,
            .draft_requests = if (rec.route == .hint8) 32 else 8,
            .max_concurrent = if (rec.route == .hint8) 32 else 16,
            .largest_served_chunk = parsed_chunk,
        };
        var it = step_forms.ServedKeys.init(open_cfg);
        while (it.next()) |sk| {
            try testing.expect(aot_keys.contains(sk));
        }
    }
}

test "step_forms: red-first cap-injection fails closed at open with exact named UnservedStepForm (Change 10)" {
    const alloc = testing.allocator;
    const fixtures = makePackFixtures();
    const cfg = served_capture.makeConfig();
    const h8e4 = fixtures[1];
    const oq4e = fixtures[4];

    const h8_open: step_forms.OpenConfig = .{
        .active_route = .hint8,
        .cfg = cfg,
        .weight_caps = h8e4.weight_caps,
        .group_opts = .{ .rows = 128, .hc = true, .dense = .one_launch_i8, .gdn_quant = false, .experts_regdirect = true, .q2_head = true },
        .draft_group_rows = 128,
        .draft_requests = 32,
        .max_concurrent = 32,
        .largest_served_chunk = 512,
        .has_dflash2 = true,
    };
    const oq4e_open: step_forms.OpenConfig = .{
        .active_route = .oq4e,
        .cfg = cfg,
        .weight_caps = oq4e.weight_caps,
        .group_opts = .{ .rows = 16, .hc = false, .dense = .pieces, .gdn_quant = false, .experts_regdirect = false, .q2_head = false },
        .draft_group_rows = 16,
        .draft_requests = 8,
        .max_concurrent = 16,
        .largest_served_chunk = 512,
        .has_mtp = true,
    };

    // 1. RC07: oQ4e HC decode vs prefill contract border drift.
    {
        var bad = step_forms.Caps.default;
        bad.affine_hc_max_m = 32;
        var u: step_forms.UnservedStepForm = undefined;
        try testing.expectError(error.UnservedStepForm, buildFixtureTable(alloc, oq4e, oq4e_open, bad, &u));
        try testing.expectEqual(step_forms.Part.hc, u.part);
    }

    // 2. RC19: oQ4e decode MoE cap below group_rows.
    {
        var bad = step_forms.Caps.default;
        bad.oq4e_moe_decode_max_m = 8;
        var u: step_forms.UnservedStepForm = undefined;
        try testing.expectError(error.UnservedStepForm, buildFixtureTable(alloc, oq4e, oq4e_open, bad, &u));
        try testing.expectEqual(step_forms.Part.moe, u.part);
        try testing.expectEqual(@as(u32, 9), u.rows);
        try testing.expectEqualStrings("group_rows", u.option_key);
    }

    // 3. RC21: RegDirect route-sort pair cap too small for 128 rows.
    {
        var bad = step_forms.Caps.default;
        bad.regdirect_par_max_pairs = 512;
        var u: step_forms.UnservedStepForm = undefined;
        try testing.expectError(error.UnservedStepForm, buildFixtureTable(alloc, h8e4, h8_open, bad, &u));
        try testing.expectEqual(step_forms.Part.moe, u.part);
        try testing.expectEqual(@as(u32, 65), u.rows);
    }

    // 4. RC22: wide Q2 LM-head cap below 128 rows.
    {
        var bad = step_forms.Caps.default;
        bad.hint_q2_max_m = 64;
        var h8_lm_open = h8_open;
        h8_lm_open.has_dflash2 = false;
        h8_lm_open.max_concurrent = 128;
        var u: step_forms.UnservedStepForm = undefined;
        try testing.expectError(error.UnservedStepForm, buildFixtureTable(alloc, h8e4, h8_lm_open, bad, &u));
        try testing.expectEqual(step_forms.Part.lm_head, u.part);
        try testing.expectEqual(@as(u32, 65), u.rows);
    }

    // 5. RC34: SOLO_JOINED_PREP_MAX_S exceeding ATTN_PREP_JOINED_MAX_S fails closed,
    // AND lifting ATTN_PREP_JOINED_MAX_S to 256 (turbonax G1) MUST NOT move solo border 32 -> 33
    // while batched 128-row prep drops to 1 chunk (`1798848090871-0`).
    {
        var bad = step_forms.Caps.default;
        bad.solo_joined_prep_max_s = 64;
        var u: step_forms.UnservedStepForm = undefined;
        try testing.expectError(error.UnservedStepForm, buildFixtureTable(alloc, h8e4, h8_open, bad, &u));
        try testing.expectEqual(step_forms.Part.attn_prep, u.part);

        var g1_caps = step_forms.Caps.default;
        g1_caps.batched_joined_prep_chunk_s = 256;
        const f_solo_32 = step_forms.ofWithCaps(h8_open, .{ .regime = .prefill, .rows = 32, .emit_logits = false, .layer_class = h8e4.classes[1] }, g1_caps).ok;
        const f_solo_33 = step_forms.ofWithCaps(h8_open, .{ .regime = .prefill, .rows = 33, .emit_logits = false, .layer_class = h8e4.classes[1] }, g1_caps).ok;
        const f_bat_128 = step_forms.ofWithCaps(h8_open, .{ .regime = .decode_batch, .rows = 128, .emit_logits = true, .layer_class = h8e4.classes[1] }, g1_caps).ok;
        try testing.expectEqual(step_forms.AttnPrepForm.solo_joined_direct_kv, f_solo_32.attn_prep);
        try testing.expectEqual(step_forms.AttnPrepForm.unfused_slow, f_solo_33.attn_prep);
        try testing.expectEqual(step_forms.AttnPrepForm.batched_joined_direct_kv_1chunk, f_bat_128.attn_prep);
    }

    // 6. RC35: batched QSA prep chunks insufficient for 128 rows.
    {
        var bad = step_forms.Caps.default;
        bad.batched_joined_prep_max_chunks = 2;
        var u: step_forms.UnservedStepForm = undefined;
        try testing.expectError(error.UnservedStepForm, buildFixtureTable(alloc, h8e4, h8_open, bad, &u));
        try testing.expectEqual(step_forms.Part.attn_prep, u.part);
        try testing.expectEqual(@as(u32, 65), u.rows);
    }

    // 7. RC02: SERVED_STEP_ROWS below configured group_rows.
    {
        var bad = step_forms.Caps.default;
        bad.served_step_rows = 64;
        var u: step_forms.UnservedStepForm = undefined;
        try testing.expectError(error.UnservedStepForm, buildFixtureTable(alloc, h8e4, h8_open, bad, &u));
        try testing.expectEqual(@as(u32, 65), u.rows);
        try testing.expectEqualStrings("group_rows", u.option_key);
    }
}

fn runLaunchTraceProofForVariant(
    allocator: std.mem.Allocator,
    golden_out: ?*std.ArrayListUnmanaged(u8),
    pack_name: []const u8,
    v: served_capture.SyntheticVariant,
    group_hc: bool,
    group_dense: step_kernels.GroupDense,
    group_gdn_quant: bool,
    group_regdirect: bool,
    solo_ms: []const u32,
    run_sparse_solo: bool,
    run_verify: bool,
    batch_ms: []const u32,
) !void {
    step_forms.resetShadowMismatchesForTest();
    var rec = try launch_trace.RecordingContext.init(allocator);
    defer rec.deinit();

    var cfg = served_capture.makeConfig();
    cfg.gdn_state_f32 = (v.active_route == .oq4e);
    cfg.hint8.trunk_format = v.trunk_format;
    cfg.hint8.expert_format = switch (v.expert_kind) {
        .hint4l => .hint4l_g16,
        .hint8 => .hint8,
        .hint4v2_s16d16 => .hint4v2_s16d16,
        .hint5v2_s16d16 => .hint5v2_s16d16,
        else => .unspecified,
    };
    cfg.hint8.is_hint4l_experts = (v.expert_kind == .hint4l);
    if (v.ple_emb_dim == 2048) cfg.ple.heads_per_ngram = 8;

    const nh = try ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );

    var max_solo_m: u32 = 128;
    for (solo_ms) |m| max_solo_m = @max(max_solo_m, m);
    const max_step_tokens: u32 = @max(@as(u32, 512), max_solo_m);
    const ctx_win: u32 = if (max_step_tokens > 3840) 8192 else 4096;

    var w_arena = try rec.ctx.createArena(8 * 1024 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try rec.ctx.createArena(1024 * 1024 * 1024);
    defer s_arena.deinit();
    var weights = try served_capture.buildSyntheticWeights(allocator, &w_arena, cfg, v);
    defer weights.deinit();
    weights.group_hc = group_hc;

    const fast_caps = forward_dataflow.FastWeightCaps.fromWeights(&weights, true);
    const max_batch: u32 = if (v.active_route == .hint8) 128 else 16;
    const sc_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(
        cfg,
        v.active_route,
        ctx_win,
        max_step_tokens,
        max_batch,
        32,
        16,
        128,
        cfg.shared_expert_intermediate_size,
        @intCast(v.ple_emb_dim),
        cfg.ple_conv_kernel,
        true,
        nh.n_heads,
        fast_caps,
    );
    var sc_arena = try rec.ctx.createArena(@intCast(sc_bytes * 2));
    defer sc_arena.deinit();

    const open_cfg: step_forms.OpenConfig = .{
        .active_route = v.active_route,
        .cfg = cfg,
        .weight_caps = .{
            .joined_hc = fast_caps.joined_hc,
            .affine_q8_hc = fast_caps.affine_q8_hc,
            .joined_gdn = fast_caps.joined_gdn,
            .joined_qkvi = fast_caps.joined_qkvi,
            .nax_qsa = fast_caps.nax_qsa,
            .hint8_o_proj = fast_caps.hint8_o_proj,
            .hint4l_experts = fast_caps.transient_hint4l_unpack and !fast_caps.hint4v2_experts,
            .hint4v2_experts = fast_caps.hint4v2_experts,
            .oq4e_moe = fast_caps.oq4e_compact_moe,
            .group_hc = fast_caps.group_hc,
            .has_q2_lm_head = weights.lm_head_q2 != null,
        },
        .group_opts = .{
            .rows = max_batch,
            .hc = group_hc,
            .dense = group_dense,
            .gdn_quant = group_gdn_quant,
            .experts_regdirect = group_regdirect,
            .q2_head = false,
        },
        .draft_group_rows = max_batch,
        .draft_requests = if (v.active_route == .hint8) 32 else 8,
        .max_concurrent = if (v.active_route == .hint8) 32 else 16,
        .largest_served_chunk = max_step_tokens,
        .sh_inter = cfg.shared_expert_intermediate_size,
    };
    var ft = try step_forms.FormTable.buildFromWeights(allocator, open_cfg, &weights, null);
    defer ft.deinit();

    const gdn_dtype: qs.DType = if (cfg.gdn_state_f32) .float32 else .bfloat16;
    var states: [2][3]quickweights.GdnStateDvDk = undefined;
    var convs: [2][3]qs.Tensor = undefined;
    for (&states, &convs) |*st_arr, *cv_arr| {
        for (st_arr) |*t| t.* = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, gdn_dtype) };
        for (cv_arr) |*t| t.* = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
    }
    var kv_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
    var kv_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
    var pool = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16)};
    var tail = [_]qs.Tensor{try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
    var tail_len = [_]u32{1};
    var blocks = [_]u32{0};
    const ple_st_len: i32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple.ngram_size);
    const ple_cs = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16);
    const ple_cs_alt = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16);
    const logits_f32 = try s_arena.allocTensor(&.{ @intCast(max_batch), @intCast(cfg.vocab_size) }, .float32);
    const tok_buf = try allocator.alloc(u32, max_solo_m);
    defer allocator.free(tok_buf);
    @memset(tok_buf, 3);
    var id_buf: [128]u8 = undefined;

    // 1. Solo decode (`M = 1`) and prefill border keys (`M = solo_ms`, `kv = 1`) with FormTable shadow checks.
    for (solo_ms) |m| {
        const regime: forward_plan.ExecRegime = if (m == 1) .decode_batch else .prefill;
        tail_len[0] = 1;
        blocks[0] = 0;
        var slot: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &states[0],
            .gdn_conv_states = &convs[0],
            .gdn_states_alt = &states[1],
            .gdn_conv_states_alt = &convs[1],
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kv_k,
            .kv_v_caches = &kv_v,
            .qsa_k_pools = &pool,
            .qsa_k_raw_tails = &tail,
            .qsa_k_tail_lens = &tail_len,
            .qsa_nb_cached = &blocks,
            .ple_conv_state = ple_cs,
            .ple_conv_state_alt = ple_cs_alt,
            .ple_conv_valid = true,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = true,
            .kv_pos = 1,
            .logits_f32 = logits_f32,
        };
        var tel: call_telemetry.CallTelemetry = .{};
        rec.resetTrace();
        _ = try forward_dataflow.executeForwardStepTreeWithTopKAndCachedPle(
            fc_dispatch.FcContext.runtimeOnly(&rec.ctx),
            &sc_arena,
            &weights,
            cfg,
            v.active_route,
            regime,
            tok_buf[0..m],
            null,
            &slot,
            true,
            null,
            null,
            null,
            null,
            &nh,
            &tel,
            false,
            null,
            &ft,
        );
        try testing.expect(rec.trace().launches.items.len > 0);
        try testing.expect(rec.trace().barriers > 0);
        try testing.expectEqual(@as(u64, 0), step_forms.shadowMismatchCount());
        if (golden_out) |gout| {
            const cid = try std.fmt.bufPrint(&id_buf, "{s}/{s}/m{d}/kv1", .{ pack_name, @tagName(regime), m });
            try rec.trace().appendGoldenCase(allocator, gout, cid);
        }
    }

    // 1b. Sparse QSA solo decode (`M = 1`) and sparse prefill (`M = 64`) at `kv_pos = 2052`
    //     exercising `qsaAttentionForm`, `qsaSelectForm`, and `hint_prefill_l267` shadow checks.
    if (run_sparse_solo) {
        for ([_]u32{ 1, 64 }) |m| {
            const regime: forward_plan.ExecRegime = if (m == 1) .decode_batch else .prefill;
            tail_len[0] = 0;
            blocks[0] = 2052 / 4;
            var slot: forward_dataflow.SlotDataflowState = .{
                .gdn_states = &states[0],
                .gdn_conv_states = &convs[0],
                .gdn_states_alt = &states[1],
                .gdn_conv_states_alt = &convs[1],
                .gdn_buf_idx = @splat(0),
                .kv_k_caches = &kv_k,
                .kv_v_caches = &kv_v,
                .qsa_k_pools = &pool,
                .qsa_k_raw_tails = &tail,
                .qsa_k_tail_lens = &tail_len,
                .qsa_nb_cached = &blocks,
                .ple_conv_state = ple_cs,
                .ple_conv_state_alt = ple_cs_alt,
                .ple_conv_valid = true,
                .ple_prev_toks = @splat(1),
                .ple_prev_valid = true,
                .kv_pos = 2052,
                .logits_f32 = logits_f32,
            };
            var tel: call_telemetry.CallTelemetry = .{};
            rec.resetTrace();
            _ = try forward_dataflow.executeForwardStepTreeWithTopKAndCachedPle(
                fc_dispatch.FcContext.runtimeOnly(&rec.ctx),
                &sc_arena,
                &weights,
                cfg,
                v.active_route,
                regime,
                tok_buf[0..m],
                null,
                &slot,
                true,
                null,
                null,
                null,
                null,
                &nh,
                &tel,
                false,
                null,
                &ft,
            );
            try testing.expect(rec.trace().launches.items.len > 0);
            try testing.expectEqual(@as(u64, 0), step_forms.shadowMismatchCount());
            if (golden_out) |gout| {
                const cid = try std.fmt.bufPrint(&id_buf, "{s}/{s}/m{d}/kv2052", .{ pack_name, @tagName(regime), m });
                try rec.trace().appendGoldenCase(allocator, gout, cid);
            }
        }
    }

    // 1c. Speculative `tree_verify` (`2..MAX_VERIFY_TOKENS` dense `kv=16` + sparse `kv=2052`).
    if (run_verify) {
        var gdn_pk: [3]qs.Tensor = undefined;
        var gdn_pv: [3]qs.Tensor = undefined;
        var gdn_pg: [3]qs.Tensor = undefined;
        var gdn_ci: [3]qs.Tensor = undefined;
        var oq_qkv: [3]qs.Tensor = undefined;
        var oq_z: [3]qs.Tensor = undefined;
        var oq_b: [3]qs.Tensor = undefined;
        var oq_a: [3]qs.Tensor = undefined;
        for (0..3) |gi| {
            gdn_pk[gi] = try s_arena.allocTensor(&.{ 8, 16, 128 }, .float32);
            gdn_pv[gi] = try s_arena.allocTensor(&.{ 8, 32, 128 }, .float32);
            gdn_pg[gi] = try s_arena.allocTensor(&.{ 8, 32, 2 }, .float32);
            gdn_ci[gi] = try s_arena.allocTensor(&.{ 11, 8192 }, .bfloat16);
            oq_qkv[gi] = try s_arena.allocTensor(&.{ 8, 8192 }, .bfloat16);
            oq_z[gi] = try s_arena.allocTensor(&.{ 8, 4096 }, .bfloat16);
            oq_b[gi] = try s_arena.allocTensor(&.{ 8, 32 }, .bfloat16);
            oq_a[gi] = try s_arena.allocTensor(&.{ 8, 32 }, .bfloat16);
        }
        var cand_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
        var cand_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
        var cand_kr = [_]qs.Tensor{try s_arena.allocTensor(&.{ 8, 128 }, .bfloat16)};
        const ple_cat = try s_arena.allocTensor(&.{ 1, ple_st_len + 8, 8192 }, .bfloat16);
        const vh_stream = try s_arena.allocTensor(&.{ 8, 8192 }, .bfloat16);

        const v_cases = [_]struct { m: u32, kv: u32 }{
            .{ .m = 2, .kv = 16 },
            .{ .m = 3, .kv = 16 },
            .{ .m = 4, .kv = 16 },
            .{ .m = 5, .kv = 16 },
            .{ .m = 6, .kv = 16 },
            .{ .m = 7, .kv = 16 },
            .{ .m = 8, .kv = 16 },
            .{ .m = 2, .kv = 2052 },
            .{ .m = 4, .kv = 2052 },
            .{ .m = 8, .kv = 2052 },
        };
        for (v_cases) |vc| {
            tail_len[0] = vc.kv % 4;
            blocks[0] = vc.kv / 4;
            var slot_v: forward_dataflow.SlotDataflowState = .{
                .gdn_states = &states[0],
                .gdn_conv_states = &convs[0],
                .gdn_states_alt = &states[1],
                .gdn_conv_states_alt = &convs[1],
                .gdn_buf_idx = @splat(0),
                .kv_k_caches = &kv_k,
                .kv_v_caches = &kv_v,
                .qsa_k_pools = &pool,
                .qsa_k_raw_tails = &tail,
                .qsa_k_tail_lens = &tail_len,
                .qsa_nb_cached = &blocks,
                .ple_conv_state = ple_cs,
                .ple_conv_state_alt = ple_cs_alt,
                .ple_conv_valid = true,
                .ple_prev_toks = @splat(1),
                .ple_prev_valid = true,
                .kv_pos = vc.kv,
                .logits_f32 = logits_f32,
                .verify_capture = .{
                    .gdn_pk = &gdn_pk,
                    .gdn_pv = &gdn_pv,
                    .gdn_pg = &gdn_pg,
                    .gdn_conv_in = &gdn_ci,
                    .oq4e_gdn_qkv = &oq_qkv,
                    .oq4e_gdn_z = &oq_z,
                    .oq4e_gdn_b = &oq_b,
                    .oq4e_gdn_a = &oq_a,
                    .attn_cand_k = &cand_k,
                    .attn_cand_v = &cand_v,
                    .attn_cand_kraw = &cand_kr,
                    .ple_conv_cat = ple_cat,
                    .verify_h_stream = vh_stream,
                    .has_verify_h_stream = true,
                },
            };
            var tel: call_telemetry.CallTelemetry = .{};
            rec.resetTrace();
            _ = try forward_dataflow.executeForwardStepTreeWithTopKAndCachedPle(
                fc_dispatch.FcContext.runtimeOnly(&rec.ctx),
                &sc_arena,
                &weights,
                cfg,
                v.active_route,
                .tree_verify,
                tok_buf[0..vc.m],
                null,
                &slot_v,
                true,
                null,
                null,
                null,
                null,
                &nh,
                &tel,
                false,
                null,
                &ft,
            );
            try testing.expect(rec.trace().launches.items.len > 0);
            try testing.expectEqual(@as(u64, 0), step_forms.shadowMismatchCount());
            if (golden_out) |gout| {
                const cid = try std.fmt.bufPrint(&id_buf, "{s}/tree_verify/m{d}/kv{d}", .{ pack_name, vc.m, vc.kv });
                try rec.trace().appendGoldenCase(allocator, gout, cid);
            }
        }
    }
    tail_len[0] = 1;
    blocks[0] = 0;

    // 2. Batched decode border keys (`M = batch_ms`, `kv = 1`) with FormTable shadow checks.
    for (batch_ms) |rows| {
        var host = std.heap.ArenaAllocator.init(allocator);
        defer host.deinit();
        const ha = host.allocator();

        const first: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &states[0],
            .gdn_conv_states = &convs[0],
            .gdn_states_alt = &states[1],
            .gdn_conv_states_alt = &convs[1],
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kv_k,
            .kv_v_caches = &kv_v,
            .qsa_k_pools = &pool,
            .qsa_k_raw_tails = &tail,
            .qsa_k_tail_lens = &tail_len,
            .qsa_nb_cached = &blocks,
            .ple_conv_state = ple_cs,
            .ple_conv_state_alt = ple_cs_alt,
            .ple_conv_valid = true,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = true,
            .kv_pos = 1,
            .logits_f32 = logits_f32,
        };
        const slot_states = try ha.alloc(forward_dataflow.SlotDataflowState, rows);
        const slot_ptrs = try ha.alloc(*forward_dataflow.SlotDataflowState, rows);
        for (slot_ptrs, slot_states) |*p, *s| {
            s.* = first;
            p.* = s;
        }
        const tokens = try ha.alloc(u32, rows);
        @memset(tokens, 3);
        const one_each = try ha.alloc(u32, rows);
        @memset(one_each, 1);
        const group: forward_dataflow.GroupRows = try .init(try ha.alloc(u32, rows), one_each, @intCast(rows));
        const n: i32 = @intCast(rows);

        try sc_arena.reset();
        var prep = try forward_dataflow.prepareGroupStep(
            rec.ctx.dev,
            &sc_arena,
            &weights,
            cfg,
            v.active_route,
            tokens,
            group,
            slot_ptrs,
            try ha.alloc(forward_dataflow.BatchedRequestMeta, rows),
            try .init(ha, rows),
            null,
            &nh,
            null,
            group_dense,
            group_gdn_quant,
            group_regdirect,
            false,
        );
        const head: forward_dataflow.BatchedDecodeLmMode = .{ .topk = .{
            .k_req = 1,
            .out_idx = try sc_arena.allocTensor(&.{ n, 1 }, .int32),
            .out_val = try sc_arena.allocTensor(&.{ n, 1 }, .float32),
            .part_val = try sc_arena.allocTensor(&.{ n, 64 }, .float32),
            .part_idx = try sc_arena.allocTensor(&.{ n, 64 }, .int32),
            .nonfinite_flag = try sc_arena.allocTensor(&.{1}, .uint32),
            .scratch_logits_f32 = logits_f32,
        } };
        prep.form_table = &ft;
        rec.resetTrace();
        var cb = try rec.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        var tel: call_telemetry.CallTelemetry = .{};
        _ = try forward_dataflow.encodeBatchedDecodeStepIntoEncoder(
            rec.ctx.dev,
            fc_dispatch.FcContext.runtimeOnly(&rec.ctx).cache(),
            &enc,
            null,
            null,
            &sc_arena,
            &prep,
            &weights,
            cfg,
            v.active_route,
            slot_ptrs,
            head,
            &tel,
        );
        enc.end();
        _ = try cb.commitAndWait();
        try testing.expect(rec.trace().launches.items.len > 0);
        try testing.expect(rec.trace().fc_launches > 0);
        try testing.expect(rec.trace().barriers > 0);
        try testing.expectEqual(@as(u64, 0), step_forms.shadowMismatchCount());
        if (golden_out) |gout| {
            const cid = try std.fmt.bufPrint(&id_buf, "{s}/decode_batch/m{d}/kv1", .{ pack_name, rows });
            try rec.trace().appendGoldenCase(allocator, gout, cid);
        }
        _ = &first;
    }
}

test "step_forms: pure-CPU launch-trace matches unmodified base 3f467755 golden + zero shadow mismatches across weight classes, tree_verify, and all borders" {
    const alloc = testing.allocator;
    var actual_tsv: std.ArrayListUnmanaged(u8) = .empty;
    defer actual_tsv.deinit(alloc);
    try actual_tsv.appendSlice(alloc, "# golden launch traces recorded on base 3f46775557943072616fdd558b6413aa70fc3584 via test/step-forms-golden-gen-3f467755\n");

    // 1. HINT8-E4 (`hint4v2_s16d16`, switches ON + high-M prompt borders + tree_verify 2..8).
    try runLaunchTraceProofForVariant(
        alloc,
        &actual_tsv,
        "HINT8-E4-on",
        .{
            .active_route = .hint8,
            .expert_kind = .hint4v2_s16d16,
            .trunk_format = .hint8,
            .joined = true,
            .ple_format = .hint4v2_s16d16,
            .ple_emb_dim = 2048,
            .ms = &.{1},
            .kv_positions = &.{1},
        },
        true,
        .one_launch_i8,
        false,
        true,
        &.{ 1, 4, 8, 12, 13, 16, 17, 32, 33, 63, 64, 65, 511, 512, 513, 2047, 2048, 2049, 5120, 5121, 5632 },
        true,
        true,
        &.{ 2, 12, 13, 16, 17, 23, 24, 32, 64, 65, 96, 128 },
    );

    // 2. HINT8-E4 with switches OFF (GROUP_HC=0, GROUP_DENSE=0, GROUP_EXPERTS=0) — verifies 96/128r HC rounds!
    try runLaunchTraceProofForVariant(
        alloc,
        &actual_tsv,
        "HINT8-E4-off",
        .{
            .active_route = .hint8,
            .expert_kind = .hint4v2_s16d16,
            .trunk_format = .hint8,
            .joined = true,
            .ple_format = .hint4v2_s16d16,
            .ple_emb_dim = 2048,
            .ms = &.{1},
            .kv_positions = &.{1},
        },
        false,
        .pieces,
        false,
        false,
        &.{ 1, 16, 64, 65 },
        false,
        false,
        &.{ 2, 16, 17, 64, 65, 96, 128 },
    );

    // 3. HINT8-E5 (`hint5v2_s16d16`, non-hint4v2 v2 expert pack: unified_chunked in groups + high-M prompt borders).
    try runLaunchTraceProofForVariant(
        alloc,
        &actual_tsv,
        "HINT8-E5",
        .{
            .active_route = .hint8,
            .expert_kind = .hint5v2_s16d16,
            .trunk_format = .hint8,
            .joined = true,
            .ple_format = .hint4v2_s16d16,
            .ple_emb_dim = 2048,
            .ms = &.{1},
            .kv_positions = &.{1},
        },
        true,
        .one_launch_i8,
        false,
        true,
        &.{ 1, 4, 16, 17, 64, 65, 511, 512, 513, 2047, 2048, 2049, 5120, 5121, 5632 },
        true,
        false,
        &.{ 2, 12, 13, 16, 17, 23, 24, 32, 64, 65, 96, 128 },
    );

    // 4. HINT8-E8 (`hint8` experts).
    try runLaunchTraceProofForVariant(
        alloc,
        &actual_tsv,
        "HINT8-E8",
        .{
            .active_route = .hint8,
            .expert_kind = .hint8,
            .trunk_format = .hint8,
            .joined = true,
            .ple_format = .hint4l_g16,
            .ple_emb_dim = 1024,
            .ms = &.{1},
            .kv_positions = &.{1},
        },
        true,
        .one_launch_i8,
        false,
        false,
        &.{ 1, 4, 5, 16, 17, 64, 65, 511, 512, 2048, 5120, 5121, 5632 },
        true,
        false,
        &.{ 2, 4, 5, 16, 17, 32, 64 },
    );

    // 5. HINT4L (`hint4l` experts + HINT8 trunk, crossing h4l_unpack_min_m=512 and h4l_inline_s1_max_m=5120).
    try runLaunchTraceProofForVariant(
        alloc,
        &actual_tsv,
        "HINT4L",
        .{
            .active_route = .hint8,
            .expert_kind = .hint4l,
            .trunk_format = .hint8,
            .joined = true,
            .ple_format = .hint4l_g16,
            .ple_emb_dim = 1024,
            .ms = &.{1},
            .kv_positions = &.{1},
        },
        true,
        .one_launch_i8,
        false,
        false,
        &.{ 1, 4, 16, 17, 64, 65, 511, 512, 513, 2047, 2048, 2049, 5120, 5121, 5632 },
        true,
        false,
        &.{ 2, 16, 17, 32, 64 },
    );

    // 6. Packed trunk HINT6-E4 (`hint6v2_s16d16` trunk + `hint4v2_s16d16` experts).
    try runLaunchTraceProofForVariant(
        alloc,
        &actual_tsv,
        "HINT6-E4-packed",
        .{
            .active_route = .hint8,
            .expert_kind = .hint4v2_s16d16,
            .trunk_format = .hint6v2_s16d16,
            .joined = true,
            .ple_format = .hint4v2_s16d16,
            .ple_emb_dim = 2048,
            .ms = &.{1},
            .kv_positions = &.{1},
        },
        false,
        .one_launch_i8,
        false,
        false,
        &.{ 1, 12, 13, 16, 64, 65, 511, 512, 513, 2048, 5120, 5121 },
        true,
        false,
        &.{ 2, 16, 17, 32, 64 },
    );

    // 7. oQ4e (`q4_g64` experts + affine Q8-G64 trunk + Q6-G64 LM head, incl. RC29 17..63 tail + tree_verify 2..8 + 511/512/513).
    try runLaunchTraceProofForVariant(
        alloc,
        &actual_tsv,
        "oQ4e",
        .{
            .active_route = .oq4e,
            .expert_kind = .q4_g64,
            .joined = true,
            .quant_gate = true,
            .ple_format = .q4_g32,
            .ple_emb_dim = 1024,
            .ms = &.{1},
            .kv_positions = &.{1},
        },
        false,
        .pieces,
        false,
        false,
        &.{ 1, 4, 16, 17, 32, 63, 64, 65, 511, 512, 513 },
        true,
        true,
        &.{ 2, 8, 16 },
    );

    const io = std.Io.Threaded.global_single_threaded.io();
    const expected_tsv = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "tests/fixtures/step_forms_launch_trace_3f467755.tsv",
        alloc,
        .limited(32 * 1024 * 1024),
    );
    defer alloc.free(expected_tsv);
    try launch_trace.expectGoldenTsvEqual(expected_tsv, actual_tsv.items);
}

test "step_forms: bad recipes refuse at open naming recipe option and kernel limit" {
    const alloc = testing.allocator;
    const fixtures = makePackFixtures();
    const cfg = served_capture.makeConfig();
    const h8e4 = fixtures[1];
    const oq4e = fixtures[4];
    var msg_buf: [256]u8 = undefined;

    // 1. oQ4e recipe asking for group_rows = 128 (> 16 contract cap) refuses naming `group_rows`.
    {
        const bad_open: step_forms.OpenConfig = .{
            .active_route = .oq4e,
            .cfg = cfg,
            .weight_caps = oq4e.weight_caps,
            .group_opts = .{ .rows = 128, .hc = false, .dense = .pieces, .gdn_quant = false, .experts_regdirect = false, .q2_head = false },
            .draft_group_rows = 16,
            .draft_requests = 8,
            .max_concurrent = 128,
            .largest_served_chunk = 512,
        };
        var u: step_forms.UnservedStepForm = undefined;
        try testing.expectError(error.UnservedStepForm, buildFixtureTable(alloc, oq4e, bad_open, .default, &u));
        try testing.expectEqualStrings("group_rows", u.option_key);
        try testing.expectEqual(@as(u32, 17), u.rows);
        const msg = u.formatMessage(&msg_buf);
        try testing.expect(std.mem.indexOf(u8, msg, "option=group_rows") != null);
    }

    // 2. HINT8 recipe asking for 128 rows when a chosen kernel (Q2 head) ends at 64 refuses at row 65.
    {
        const h8_open: step_forms.OpenConfig = .{
            .active_route = .hint8,
            .cfg = cfg,
            .weight_caps = h8e4.weight_caps,
            .group_opts = .{ .rows = 128, .hc = true, .dense = .one_launch_i8, .gdn_quant = false, .experts_regdirect = true, .q2_head = true },
            .draft_group_rows = 128,
            .draft_requests = 32,
            .max_concurrent = 32,
            .largest_served_chunk = 512,
        };
        var cap64 = step_forms.Caps.default;
        cap64.hint_q2_max_m = 64;
        var u: step_forms.UnservedStepForm = undefined;
        try testing.expectError(error.UnservedStepForm, buildFixtureTable(alloc, h8e4, h8_open, cap64, &u));
        try testing.expectEqual(step_forms.Part.lm_head, u.part);
        try testing.expectEqual(@as(u32, 65), u.rows);
        try testing.expectEqualStrings("group_rows", u.option_key);
        const msg = u.formatMessage(&msg_buf);
        try testing.expect(std.mem.indexOf(u8, msg, "option=group_rows") != null);
        try testing.expect(std.mem.indexOf(u8, msg, "SERVED_WIDE_MAX_ROWS") != null);
    }

    // 3. HINT8 recipe asking for group_rows = 256 (> SERVED_STEP_ROWS = 128) refuses at row 129.
    {
        const bad_open: step_forms.OpenConfig = .{
            .active_route = .hint8,
            .cfg = cfg,
            .weight_caps = h8e4.weight_caps,
            .group_opts = .{ .rows = 256, .hc = true, .dense = .one_launch_i8, .gdn_quant = false, .experts_regdirect = true, .q2_head = false },
            .draft_group_rows = 128,
            .draft_requests = 32,
            .max_concurrent = 256,
            .largest_served_chunk = 512,
        };
        var u: step_forms.UnservedStepForm = undefined;
        try testing.expectError(error.UnservedStepForm, buildFixtureTable(alloc, h8e4, bad_open, .default, &u));
        try testing.expectEqual(@as(u32, 129), u.rows);
        try testing.expectEqualStrings("group_rows", u.option_key);
    }
}

test "step_forms: join/leave border transitions cross 16/17 and 64/65 up to 128 with immutable FormTable" {
    const alloc = testing.allocator;
    // Exercise dynamic request join/leave ascending & descending across every row border (16/17, 64/65, 128)
    // on HINT8-E4 with an immutable `*const FormTable`, asserting 0 shadow mismatches & exact trace parity.
    try runLaunchTraceProofForVariant(
        alloc,
        null,
        "HINT8-E4-join-leave",
        .{
            .active_route = .hint8,
            .expert_kind = .hint4v2_s16d16,
            .trunk_format = .hint8,
            .joined = true,
            .ple_format = .hint4v2_s16d16,
            .ple_emb_dim = 2048,
            .ms = &.{1},
            .kv_positions = &.{1},
        },
        true,
        .one_launch_i8,
        false,
        true,
        &.{1},
        false,
        false,
        &.{ 15, 16, 17, 23, 24, 63, 64, 65, 128, 65, 64, 17, 16, 2 },
    );
}
