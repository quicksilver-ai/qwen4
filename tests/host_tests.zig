// SPDX-License-Identifier: Apache-2.0
//! The host tests that may share a process, in one program: the engine is then compiled once for all of them.
//! A test file that claims the one-model slot of `engine_entry` (#140) or changes the environment stays a program
//! of its own; see `host_test_files` in build.zig.

comptime {
    _ = @import("checkpoint_loader_test.zig");
    _ = @import("config_refusal_test.zig");
    _ = @import("config_route_test.zig");
    _ = @import("engine_options_doc_test.zig");
    _ = @import("forward_plan_test.zig");
    _ = @import("host_no_device_test.zig");
    _ = @import("model_kernel_audit_test.zig");
    _ = @import("oq4e_pack_layout_test.zig");
    _ = @import("pack_fs_test.zig");
    _ = @import("pack_manifest_test.zig");
    _ = @import("recipe_contract_test.zig");
    _ = @import("route_plan_test.zig");
    _ = @import("spec_ple_test.zig");
    _ = @import("vision_weights_test.zig");
    _ = @import("vtable_abi_test.zig");
    _ = @import("dump_drafter_trace_test.zig");
    _ = @import("dump_base_trace_test.zig");
}
