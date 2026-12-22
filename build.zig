// SPDX-License-Identifier: Apache-2.0
//! Build file for `quicksilver-ai/qwen4` reference `qpk` runner repository.
//!
//! Zero MLX, zero vendoring: consumes `davidtai/turbonax` and Quicksilver core
//! libraries/groups via `qpk` (`.quickpack/`).

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const qwen4_mod = b.addModule("qwen4", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const lib = b.addLibrary(.{
        .name = "qwen4",
        .linkage = .dynamic,
        .root_module = qwen4_mod,
    });
    b.installArtifact(lib);

    const test_step = b.step("test", "Run pure-Zig CPU unit tests for qwen4 config, routes, geometry, and recipes");

    const unit_tests = b.addTest(.{
        .name = "qwen4-unit-test",
        .root_module = qwen4_mod,
    });
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);

    const integ_mod = b.createModule(.{
        .root_source_file = b.path("tests/config_route_test.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qwen4", .module = qwen4_mod },
        },
    });
    const integ_test = b.addTest(.{
        .name = "qwen4-config-route-integ-test",
        .root_module = integ_mod,
    });
    const run_integ = b.addRunArtifact(integ_test);
    run_integ.setCwd(b.path("."));
    test_step.dependOn(&run_integ.step);

    const recipe_test = b.addTest(.{
        .name = "qwen4-recipe-contract-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/recipe_contract_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_recipe = b.addRunArtifact(recipe_test);
    run_recipe.setCwd(b.path("."));
    test_step.dependOn(&run_recipe.step);

    const route_plan_test = b.addTest(.{
        .name = "qwen4-route-plan-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/route_plan_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_route_plan = b.addRunArtifact(route_plan_test);
    run_route_plan.setCwd(b.path("."));
    test_step.dependOn(&run_route_plan.step);

    const kernel_audit_test = b.addTest(.{
        .name = "qwen4-model-kernel-audit-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/model_kernel_audit_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_kernel_audit = b.addRunArtifact(kernel_audit_test);
    run_kernel_audit.setCwd(b.path("."));
    test_step.dependOn(&run_kernel_audit.step);

    const engine_test = b.addTest(.{
        .name = "qwen4-engine-lifecycle-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/engine_lifecycle_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_engine = b.addRunArtifact(engine_test);
    run_engine.setCwd(b.path("."));
    test_step.dependOn(&run_engine.step);

    const vtable_test = b.addTest(.{
        .name = "qwen4-vtable-abi-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/vtable_abi_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_vtable = b.addRunArtifact(vtable_test);
    run_vtable.setCwd(b.path("."));
    test_step.dependOn(&run_vtable.step);

    const spec_ple_test = b.addTest(.{
        .name = "qwen4-spec-ple-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/spec_ple_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_spec_ple = b.addRunArtifact(spec_ple_test);
    run_spec_ple.setCwd(b.path("."));
    test_step.dependOn(&run_spec_ple.step);

    const ckpt_test = b.addTest(.{
        .name = "qwen4-checkpoint-loader-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/checkpoint_loader_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_ckpt = b.addRunArtifact(ckpt_test);
    run_ckpt.setCwd(b.path("."));
    test_step.dependOn(&run_ckpt.step);

    const fp_test = b.addTest(.{
        .name = "qwen4-forward-plan-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/forward_plan_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_fp = b.addRunArtifact(fp_test);
    run_fp.setCwd(b.path("."));
    test_step.dependOn(&run_fp.step);
}
