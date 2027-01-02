// SPDX-License-Identifier: Apache-2.0
//! Root module for `quicksilver-ai/qwen4` reference `qpk` runner repository.

pub const route = @import("route.zig");
pub const config = @import("config.zig");
pub const memory_plan = @import("memory_plan.zig");
pub const kv_cache = @import("kv_cache.zig");
pub const routes = @import("routes/root.zig");
pub const engine = @import("engine.zig");
pub const vtable = @import("vtable.zig");
pub const engine_entry = @import("engine_entry.zig");
pub const ple_hash = @import("shared/ple_hash.zig");
pub const qsa_geom = @import("shared/qsa_geom.zig");
pub const rope = @import("shared/rope.zig");
pub const suppress = @import("shared/suppress.zig");
pub const safetensors_manifest = @import("shared/safetensors_manifest.zig");
pub const call_telemetry = @import("shared/call_telemetry.zig");
pub const fallback_guard = @import("shared/fallback_guard.zig");
pub const kernel_hook = @import("qwen4_model").kernel_hook;
pub const spec_tree = @import("shared/spec_tree.zig");
pub const spec_decode = @import("shared/spec_decode.zig");
pub const step_kernels = @import("shared/step_kernels.zig");
pub const draft_options = @import("shared/draft_options.zig");
pub const step_forms = @import("shared/step_forms.zig");
pub const step_lists = @import("shared/step_lists.zig");
pub const group_drafts = @import("shared/group_drafts.zig");
pub const round_costs = @import("shared/round_costs.zig");
pub const gpu_token_ids = @import("shared/gpu_token_ids.zig");
pub const drafter_mtp = @import("shared/drafter_mtp.zig");
pub const drafter_dflash2 = @import("shared/drafter_dflash2.zig");
pub const ple_storage = @import("shared/ple_storage.zig");
pub const load_policy = @import("shared/load_policy.zig");
pub const pack_fs = @import("shared/pack_fs.zig");
pub const pack_lists = @import("shared/pack_lists.zig");
pub const pack_config = @import("shared/pack_config.zig");
pub const gpu_device = @import("shared/gpu_device.zig");
pub const checkpoint_loader = @import("shared/checkpoint_loader.zig");
pub const vision_weights = @import("shared/vision_weights.zig");
pub const metal_weights = @import("shared/metal_weights.zig");
pub const model_weights = @import("shared/model_weights.zig");
pub const served_model = @import("shared/served_model.zig");
pub const fc_dispatch = @import("shared/fc_dispatch.zig");
pub const linear_dispatch = @import("shared/linear_dispatch.zig");
pub const quickweights = @import("shared/quickweights.zig");
pub const qwen4_math_ref = @import("shared/qwen4_math_ref.zig");
pub const gguf_weights = @import("shared/gguf_weights.zig");
pub const metal_executor = @import("metal_executor.zig");
pub const pool_blocks = @import("pool_blocks.zig");
pub const turn_state = @import("turn_state.zig");
pub const rdna_dflash2 = @import("rdna_dflash2.zig");
pub const rdna_executor = @import("rdna_executor.zig");
pub const rdna_hint_executor = @import("rdna_hint_executor.zig");
pub const rdna_hint_weights = @import("shared/rdna_hint_weights.zig");
pub const rdna_hint_policy = @import("routes/rdna/hint_policy.zig");
pub const rdna_contracts = @import("rdna_contracts.zig");
pub const rdna_hsaco_abi = @import("rdna_hsaco_abi.zig");
pub const served_capture = @import("shared/served_capture.zig");

const cpu_level = @import("cpu_level.zig");

comptime {
    // With the gate, `cpu_gate.zig` exports the public names and calls these after its check.
    const gated = @import("qwen4_build_opts").cpu_gate;
    if (@sizeOf(cpu_level.GateVerdict) != @sizeOf(vtable.Verdict) or @sizeOf(cpu_level.GateStr) != @sizeOf(vtable.Str))
        @compileError("cpu_level.zig: the types of the engine interface have other sizes");
    @export(&engine_entry.qs_engine_plugin_init_v2, .{
        .name = if (gated) "qwen4_v3_engine_plugin_init_v2" else "qs_engine_plugin_init_v2",
        .visibility = if (gated) .hidden else .default,
    });
    @export(&engine_entry.qs_engine_options_schema_v1, .{
        .name = if (gated) "qwen4_v3_engine_options_schema_v1" else "qs_engine_options_schema_v1",
        .visibility = if (gated) .hidden else .default,
    });
    @export(&engine_entry.qs_engine_pack_bytes_v1, .{
        .name = if (gated) "qwen4_v3_engine_pack_bytes_v1" else "qs_engine_pack_bytes_v1",
        .visibility = if (gated) .hidden else .default,
    });
    @export(&vtable.qs_model_vtable_v3, .{
        .name = if (gated) "qwen4_v3_model_vtable_v3" else "qs_model_vtable_v3",
        .visibility = if (gated) .hidden else .default,
    });
}

test {
    _ = route;
    _ = config;
    _ = memory_plan;
    _ = kv_cache;
    _ = routes;
    _ = engine;
    _ = vtable;
    _ = engine_entry;
    _ = cpu_level;
    _ = ple_hash;
    _ = qsa_geom;
    _ = rope;
    _ = suppress;
    _ = safetensors_manifest;
    _ = call_telemetry;
    _ = fallback_guard;
    _ = spec_tree;
    _ = spec_decode;
    _ = step_kernels;
    _ = draft_options;
    _ = step_forms;
    _ = step_lists;
    _ = group_drafts;
    _ = round_costs;
    _ = gpu_token_ids;
    _ = drafter_mtp;
    _ = drafter_dflash2;
    _ = ple_storage;
    _ = load_policy;
    _ = pack_lists;
    _ = pack_config;
    _ = checkpoint_loader;
    _ = metal_weights;
    _ = model_weights;
    _ = fc_dispatch;
    _ = linear_dispatch;
    _ = quickweights;
    _ = qwen4_math_ref;
    _ = gguf_weights;
    _ = metal_executor;
    _ = pool_blocks;
    _ = rdna_hsaco_abi;
    _ = rdna_dflash2;
    _ = rdna_executor;
    _ = rdna_hint_executor;
    _ = rdna_hint_weights;
    _ = rdna_hint_policy;
    _ = rdna_contracts;
}
