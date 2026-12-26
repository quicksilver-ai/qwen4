// SPDX-License-Identifier: Apache-2.0
//! The GPU tests that may share a process, in one program: the engine is then compiled once for all of them.
//! A test file that claims the one-model slot of `engine_entry` (#140), changes the environment or needs Metal's shader
//! validation stays a program of its own; see `gpu_shared_test` in build.zig.

comptime {
    _ = @import("gpu_oq4e_decode_reference_test.zig");
    _ = @import("gpu_oq4e_gdn_attn_lm_reference_test.zig");
    _ = @import("gpu_row_invariance_test.zig");
    _ = @import("gpu_step_row_invariance_test.zig");
    _ = @import("gpu_issue1_chunk_parity_test.zig");
    _ = @import("gpu_issue51_coverage_test.zig");
    _ = @import("gpu_prefill_router_test.zig");
    _ = @import("gpu_numerics_apd_router_ple_test.zig");
    _ = @import("gpu_model_group_test.zig");
    _ = @import("gpu_executor_arena_test.zig");
    _ = @import("gpu_issue31_fused_router_parity_test.zig");
    _ = @import("gpu_lm_head_row_invariance_test.zig");
    _ = @import("gpu_dense_sdpa_tree_parity_test.zig");
}
