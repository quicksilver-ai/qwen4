// SPDX-License-Identifier: Apache-2.0
//! Build file for `quicksilver-ai/qwen4` reference `qpk` runner repository.
//!
//! Zero MLX, zero vendoring: consumes `davidtai/turbonax` (125 generic composable KGDAG
//! graphs + single-owner LUTs) and Quicksilver (`quickgroup_fusion`, `quicksilver` Metal runtime)
//! directly via pinned public GitHub packages, and compiles all Qwen4-only model kernels
//! (`groups/qwen4_model/`) via `qwen4-fusion-gen`.

const std = @import("std");

/// turbonax kernel files whose cores and hooks the kernels below use.
const turbonax_kernel_units = [_][]const u8{
    "groups/nax_bf16/kernels/nax_bf16_row_exact_qmv_core.qkh.hpp",
    "groups/qsa/kernels/qsa_oq4e_attn_decode_core.qkh.hpp",
};

const qwen4_model_kernel_units = [_][]const u8{
    "groups/qwen4_model/kernels/ple_gather.qkh.hpp",
    "groups/qwen4_model/kernels/ple_gate_sig.qkh.hpp",
    "groups/qwen4_model/kernels/ple_tree_conv_add.qkh.hpp",
    "groups/qwen4_model/kernels/dflash2_dyn_conv.qkh.hpp",
    "groups/qwen4_model/kernels/dflash2_target_tap.qkh.hpp",
    "groups/qwen4_model/kernels/moe_route_sort.qkh.hpp",
    "groups/qwen4_model/kernels/moe_router_topk_mlx.qkh.hpp",
    "groups/qwen4_model/kernels/gdn_prep.qkh.hpp",
    "groups/qwen4_model/kernels/qkvi_split.qkh.hpp",
    "groups/qwen4_model/kernels/hint4l_unpack_g16_u64.qkh.hpp",
    "groups/qwen4_model/kernels/gpu_prefault_pages.qkh.hpp",
    "groups/qwen4_model/kernels/quant_bf16_to_q4_g64.qkh.hpp",
    "groups/qwen4_model/kernels/q4_g64_moe_decode.qkh.hpp",
    "groups/qwen4_model/kernels/argmax_finite_f32.qkh.hpp",
    "groups/qwen4_model/kernels/topk_finite_f32.qkh.hpp",
    "groups/qwen4_model/kernels/argmax_finite_bf16.qkh.hpp",
    "groups/qwen4_model/kernels/topk_finite_bf16.qkh.hpp",
    "groups/qwen4_model/kernels/hint8_moe_decode.qkh.hpp",
    "groups/qwen4_model/kernels/spec_commit_gather.qkh.hpp",
    "groups/qwen4_model/kernels/qsa_pool_k_prep.qkh.hpp",
    "groups/qwen4_model/kernels/rope_inv_freq_f32.qkh.hpp",
    "groups/qwen4_model/kernels/dense_sdpa_tree.qkh.hpp",
    "groups/qwen4_model/kernels/q6_g64_to_q2_g64.qkh.hpp",
    "groups/qwen4_model/kernels/q2_top32_rerank_q6_g64.qkh.hpp",
    "groups/qwen4_model/kernels/mtp_oq4e_prep_qk.qkh.hpp",
    "groups/qwen4_model/kernels/mtp_lazy_verdict.qkh.hpp",
    "groups/qwen4_model/kernels/qsa_q_norm_rope_dev.qkh.hpp",
    "groups/qwen4_model/kernels/spec_verify_greedy.qkh.hpp",
};

const qwen4_cuda_kernel_units = [_][]const u8{
    "groups/qwen4_cuda/kernels/cuda_stream_broadcast.qkh.hpp",
    "groups/qwen4_cuda/kernels/cuda_row_scale.qkh.hpp",
    "groups/qwen4_cuda/kernels/cuda_moe_combine.qkh.hpp",
    "groups/qwen4_cuda/kernels/cuda_hc_post.qkh.hpp",
    "groups/qwen4_cuda/kernels/cuda_vocab_mask.qkh.hpp",
    "groups/qwen4_cuda/kernels/cuda_copy.qkh.hpp",
};

/// Every test binary is made here. The runner fails a run with no tests and a test that is skipped, because a gate
/// that measured nothing must not report a pass.
fn addStrictTest(
    b: *std.Build,
    runner: std.Build.Step.Compile.TestRunner,
    options: std.Build.TestOptions,
) *std.Build.Step.Compile {
    var opts = options;
    opts.test_runner = runner;
    return b.addTest(opts);
}

/// Always runs: its result also depends on the GPU, the driver and the environment, which the build cache does not know.
fn addGpuTestRun(t: *std.Build.Step.Compile) *std.Build.Step.Run {
    const run = t.step.owner.addRunArtifact(t);
    run.has_side_effects = true;
    return run;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const precompile_metal = b.option(
        bool,
        "precompile-metal",
        "Build-time AOT Metal precompilation for Quicksilver + qwen4 served kernels (default: true on macOS)",
    ) orelse (target.result.os.tag == .macos);
    const precompile_cuda = b.option(
        bool,
        "precompile-cuda",
        "Build-time AOT CUDA .cubin compilation via nvcc into zig-out/share/qwen4/cubin/ (default: false; enabled by quickpack.yaml cuda entrypoint)",
    ) orelse false;
    const cuda_arch = b.option(
        []const u8,
        "cuda-arch",
        "Target CUDA SM architecture for -Dprecompile-cuda / cuda-cubins (auto|sm_120a|sm_121a|all; default: auto)",
    ) orelse "auto";
    const precompile_rdna_opt = b.option(
        bool,
        "precompile-rdna",
        "Build-time AOT RDNA gfx1151/gfx1201 HSACO precompilation embedded in libqwen4.so (default: auto on Linux x86_64 when clang+lld are present)",
    );
    const kernel_debug_hook = b.option(
        bool,
        "kernel-debug-hook",
        "Enable debug-only per-kernel dispatch logging hook (default: true in Debug, false in Release*)",
    ) orelse (optimize == .debug);
    const build_opts = b.addOptions();
    build_opts.addOption(bool, "kernel_debug_hook", kernel_debug_hook);
    const qwen4_build_opts_mod = build_opts.createModule();
    const only = b.option([]const u8, "filter", "Run only tests whose names contain this text; a named step that runs tests fails when none has it");

    const qs_dep = b.dependency("quicksilver", .{
        .target = target,
        .optimize = optimize,
        .@"precompile-metal" = precompile_metal,
    });
    const qs_mod = qs_dep.module("quicksilver");
    const catalog_mod = qs_dep.module("quickgroup_catalog");
    const fusion_mod = qs_dep.module("quickgroup_fusion");
    const ops_host_mod = qs_dep.module("quickgroup_ops_host");
    const metal_cli_mod = qs_dep.module("metal_cli");
    const metal_verify_record_mod = qs_dep.module("metal_verify_record");

    // Shared support modules from the unified `quicksilver` pin (reusing `qs_dep`'s exact
    // `quickdraft`, `qslifecycle` [including KillableRef.release UAF fix 3eff3b084], and
    // `plugin_boundary` module instances for single-copy module identity).
    const quickdraft_mod = qs_dep.module("quickdraft");
    const qslifecycle_mod = quickdraft_mod.import_table.get("qslifecycle").?;
    const fsopen_mod = qs_mod.import_table.get("fsopen").?;
    const quickformats_mod = qs_mod.import_table.get("quickformats").?;
    const quickgroup_llm_mod = qs_dep.module("quickgroup_llm");
    const quickcache_mod = qs_dep.module("quickcache");
    const quickbatch_mod = qs_dep.module("quickbatch");
    const quickstream_mod = qs_dep.module("quickstream");
    const quickgroup_rdna_attn_mod = qs_dep.module("quickgroup_rdna_attn");
    const abi_pb_mod = qs_mod.import_table.get("plugin_boundary").?;
    const abi_wf = b.addWriteFiles();
    _ = abi_wf.addCopyFile(qs_dep.path("packages/quickengine/src/engine_abi.zig"), "engine_abi.zig");
    _ = abi_wf.addCopyFile(qs_dep.path("packages/quickengine/src/model_vtable.zig"), "model_vtable.zig");
    _ = abi_wf.addCopyFile(qs_dep.path("packages/quickengine/src/model_slot.zig"), "model_slot.zig");
    _ = abi_wf.addCopyFile(qs_dep.path("packages/quickengine/src/engine_handles.zig"), "engine_handles.zig");
    _ = abi_wf.addCopyFile(qs_dep.path("packages/quickengine/src/close_contract.zig"), "close_contract.zig");
    _ = abi_wf.addCopyFile(qs_dep.path("packages/quickengine/src/logits_dump.zig"), "logits_dump.zig");
    _ = abi_wf.addCopyFile(qs_dep.path("packages/quickengine/src/options_schema.zig"), "options_schema.zig");
    _ = abi_wf.addCopyFile(qs_dep.path("packages/quickengine/src/sampler.zig"), "sampler.zig");
    const abi_root = abi_wf.add("abi_root.zig",
        \\pub const engine_abi = @import("engine_abi.zig");
        \\pub const model_vtable = @import("model_vtable.zig");
        \\pub const ModelSlot = @import("model_slot.zig").ModelSlot;
        \\pub const EngineHandles = @import("engine_handles.zig").EngineHandles;
        \\pub const CloseContract = @import("close_contract.zig").CloseContract;
        \\pub const logits_dump = @import("logits_dump.zig");
        \\pub const options_schema = @import("options_schema.zig");
        \\pub const sampler = @import("sampler.zig");
        \\
    );
    const abi_qsyaml_mod = quickformats_mod.import_table.get("qsyaml").?;
    const quickengine_abi_mod = b.createModule(.{
        .root_source_file = abi_root,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = abi_pb_mod },
            .{ .name = "qsyaml", .module = abi_qsyaml_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
        },
    });

    const turbonax_dep = b.dependency("turbonax", .{
        .target = target,
        .optimize = optimize,
        .@"precompile-metal" = precompile_metal,
    });
    const runner: std.Build.Step.Compile.TestRunner = .{ .path = turbonax_dep.path("tools/strict_test_runner.zig"), .mode = .server };
    const turbonax_nax_int8_mod = turbonax_dep.module("turbonax_nax_int8");
    const turbonax_dense_int8_mod = turbonax_dep.module("turbonax_dense_int8");
    const turbonax_qsa_mod = turbonax_dep.module("turbonax_qsa");
    const turbonax_gdn_mod = turbonax_dep.module("turbonax_gdn");
    const turbonax_hc_mod = turbonax_dep.module("turbonax_hc");
    const turbonax_quant_mod = turbonax_dep.module("turbonax_quant");
    const turbonax_dflash2_mod = turbonax_dep.module("turbonax_dflash2");
    const turbonax_nax_bf16_mod = turbonax_dep.module("turbonax_nax_bf16");

    // Host build-time DAG -> Metal 4.0 shader generator for `groups/qwen4_model/`.
    const host_target = b.graph.host;
    const qs_host_dep = b.dependency("quicksilver", .{
        .target = host_target,
        .optimize = .ReleaseFast,
        .@"precompile-metal" = false,
    });
    const fusion_host_mod = qs_host_dep.module("quickgroup_fusion");
    const catalog_host_mod = qs_host_dep.module("quickgroup_catalog");
    const metal_cli_host_mod = qs_host_dep.module("metal_cli");
    const metal_verify_record_host_mod = qs_host_dep.module("metal_verify_record");

    const qwen4_model_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/qwen4_model/src/graphs.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = fusion_host_mod }},
    });

    const fusion_gen_exe = b.addExecutable(.{
        .name = "qwen4-fusion-gen",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/qwen4_fusion_gen.zig"),
            .target = host_target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "quickgroup_fusion", .module = fusion_host_mod },
                .{ .name = "qwen4_model_graphs", .module = qwen4_model_host_graphs },
            },
        }),
    });

    const gen_cmd = b.addRunArtifact(fusion_gen_exe);
    gen_cmd.setName("qwen4-fusion-gen");
    const gen_out_dir = gen_cmd.addOutputDirectoryArg("qwen4_fusion_generated");
    gen_cmd.addFileArg(qs_dep.namedLazyPath("qs_kernel_h"));
    gen_cmd.addFileArg(turbonax_dep.path("groups/nax_int8/kernels/nax_int8_luts.qkh.hpp"));
    for (turbonax_kernel_units) |rel| gen_cmd.addFileArg(turbonax_dep.path(rel));
    for (qwen4_model_kernel_units) |rel| gen_cmd.addFileArg(b.path(rel));

    const fusion_gen_mod = b.createModule(.{
        .root_source_file = gen_out_dir.path(b, "qwen4_fusion_generated.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
        },
    });

    const qwen4_model_mod = b.addModule("qwen4_model", .{
        .root_source_file = b.path("groups/qwen4_model/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "qwen4_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "qwen4_build_opts", .module = qwen4_build_opts_mod },
        },
    });

    const qwen4_cuda_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/qwen4_cuda/src/kgdag_graphs.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = fusion_host_mod }},
    });

    const cuda_fusion_gen_exe = b.addExecutable(.{
        .name = "qwen4-cuda-fusion-gen",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/qwen4_cuda_fusion_gen.zig"),
            .target = host_target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "quickgroup_fusion", .module = fusion_host_mod },
                .{ .name = "qwen4_cuda_kgdag_graphs", .module = qwen4_cuda_host_graphs },
            },
        }),
    });

    const cuda_gen_cmd = b.addRunArtifact(cuda_fusion_gen_exe);
    cuda_gen_cmd.setName("qwen4-cuda-fusion-gen");
    const cuda_gen_out_dir = cuda_gen_cmd.addOutputDirectoryArg("qwen4_cuda_fusion_generated");
    cuda_gen_cmd.addFileArg(qs_dep.namedLazyPath("qs_kernel_h"));
    for (qwen4_cuda_kernel_units) |rel| cuda_gen_cmd.addFileArg(b.path(rel));

    const install_cuda_kgdag_step = b.step("cuda-kgdag-gen", "Emit quickgroup_fusion CUDA KGDAG .cu shaders into zig-out/cuda_kgdag/");
    install_cuda_kgdag_step.dependOn(&b.addInstallDirectory(.{
        .source_dir = cuda_gen_out_dir,
        .install_dir = .prefix,
        .install_subdir = "cuda_kgdag",
    }).step);

    // Build-time AOT CUDA `.cubin` compilation (36 pinned Basalt v0.11.0 14a54d72 MIT units +
    // qwen4_cuda_kgdag.cubin + pinned SHA-256 cubin.manifest) into `zig-out/share/qwen4/cubin/`.
    // Consumes the hash-verified lazy `.basalt` tarball in `build.zig.zon` so `qpk` installs on
    // Linux CUDA require zero manual scripts and zero `QWEN4_CUDA_CUBIN_DIR` overrides.
    const cuda_cubins_step = b.step("cuda-cubins", "Compile pinned CUDA .cubin kernels + cubin.manifest into zig-out/share/qwen4/cubin/");
    const cuda_manifest_wf = b.addWriteFiles();
    const cuda_manifest_zig: std.Build.LazyPath = if (precompile_cuda) blk: {
        if (b.lazyDependency("basalt", .{})) |basalt_dep| {
            const cubin_cmd = b.addSystemCommand(&.{ "/bin/bash", "scripts/build-cuda-cubins.sh", "--verified-tarball", "--with-kgdag" });
            cubin_cmd.setName("qwen4-cuda-cubins");
            cubin_cmd.setCwd(b.path("."));
            // Track the builder script and every in-repo HINT CUDA kernel/header so edits invalidate the cubin cache.
            for ([_][]const u8{
                "scripts/build-cuda-cubins.sh",
                "groups/qwen4_cuda/kernels/hint_v2_decode.cuh",
                "groups/qwen4_cuda/kernels/hint_fwht256_quant.cu",
                "groups/qwen4_cuda/kernels/hint_dense.cu",
                "groups/qwen4_cuda/kernels/hint_moe.cu",
                "groups/qwen4_cuda/kernels/hint_ple_v2.cu",
                "groups/qwen4_cuda/kernels/hint_ops.cu",
            }) |rel| {
                cubin_cmd.addFileInput(b.path(rel));
            }
            cubin_cmd.addFileArg(cuda_gen_out_dir.path(b, "qwen4_cuda_kgdag_bundle.cu"));
            cubin_cmd.addArg("--with-dflash2");
            cubin_cmd.addFileArg(b.path("groups/qwen4_cuda/kernels/dflash2.cu"));
            cubin_cmd.addDirectoryArg(basalt_dep.path(""));
            const cubin_out_dir = cubin_cmd.addOutputDirectoryArg("qwen4_cuda_cubin");
            cubin_cmd.addArg(cuda_arch);
            const install_cubins = b.addInstallDirectory(.{
                .source_dir = cubin_out_dir,
                .install_dir = .prefix,
                .install_subdir = "share/qwen4/cubin",
            });
            const install_basalt_notice = b.addInstallFile(b.path("THIRD-PARTY-BASALT.txt"), "share/qwen4/THIRD-PARTY-BASALT.txt");
            cuda_cubins_step.dependOn(&install_cubins.step);
            cuda_cubins_step.dependOn(&install_basalt_notice.step);
            b.getInstallStep().dependOn(cuda_cubins_step);
            if (std.mem.eql(u8, cuda_arch, "all")) {
                _ = cuda_manifest_wf.addCopyFile(cubin_out_dir.path(b, "sm_120a/cubin.manifest"), "sm_120a.manifest");
                _ = cuda_manifest_wf.addCopyFile(cubin_out_dir.path(b, "sm_121a/cubin.manifest"), "sm_121a.manifest");
                break :blk cuda_manifest_wf.add("qwen4_cuda_cubin_manifest.zig",
                    \\// SPDX-License-Identifier: Apache-2.0
                    \\pub const embedded_manifests: []const []const u8 = &.{
                    \\    @embedFile("sm_120a.manifest"),
                    \\    @embedFile("sm_121a.manifest"),
                    \\};
                    \\
                );
            } else {
                _ = cuda_manifest_wf.addCopyFile(cubin_out_dir.path(b, "cubin.manifest"), "cubin.manifest");
                break :blk cuda_manifest_wf.add("qwen4_cuda_cubin_manifest.zig",
                    \\// SPDX-License-Identifier: Apache-2.0
                    \\pub const embedded_manifests: []const []const u8 = &.{
                    \\    @embedFile("cubin.manifest"),
                    \\};
                    \\
                );
            }
        }
        break :blk cuda_manifest_wf.add("qwen4_cuda_cubin_manifest.zig",
            \\// SPDX-License-Identifier: Apache-2.0
            \\pub const embedded_manifests: []const []const u8 = &.{};
            \\
        );
    } else blk: {
        cuda_cubins_step.dependOn(&b.addFail("cuda-cubins requires -Dprecompile-cuda=true (and CUDA 13.x nvcc on PATH)").step);
        break :blk cuda_manifest_wf.add("qwen4_cuda_cubin_manifest.zig",
            \\// SPDX-License-Identifier: Apache-2.0
            \\pub const embedded_manifests: []const []const u8 = &.{};
            \\
        );
    };
    const cuda_cubin_manifest_mod = b.createModule(.{
        .root_source_file = cuda_manifest_zig,
        .target = target,
        .optimize = optimize,
    });

    const cuda_fusion_gen_mod = b.createModule(.{
        .root_source_file = cuda_gen_out_dir.path(b, "qwen4_cuda_fusion_generated.zig"),
        .target = target,
        .optimize = optimize,
    });

    const qwen4_cuda_mod = b.addModule("qwen4_cuda", .{
        .root_source_file = b.path("groups/qwen4_cuda/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "qwen4_cuda_fusion_generated", .module = cuda_fusion_gen_mod },
            .{ .name = "qwen4_cuda_cubin_manifest", .module = cuda_cubin_manifest_mod },
        },
    });

    // ── Single-source build-time AOT `.metallib` covering ALL served qwen4 + turbonax kernels ──
    // Reuse the exact target modules on macOS hosts with matching CPU arch (including explicit
    // deployment targets like `-Dtarget=aarch64-macos.26.2` or `-Dtarget=aarch64-macos.15.0`!)
    // so there is zero duplicate dependency graph and 100% module identity across quicksilver,
    // turbonax, and qwen4_model. Non-macOS / cross-arch targets emit the exact empty stub module.
    const host_can_run_metal_aot = b.graph.host.result.os.tag == .macos and
        target.result.os.tag == .macos and
        target.result.cpu.arch == b.graph.host.result.cpu.arch;
    const aot_enabled = precompile_metal and host_can_run_metal_aot;
    const aot_outputs: struct {
        zig_src: std.Build.LazyPath,
        identity_json: std.Build.LazyPath,
    } = if (aot_enabled) blk: {
        // Debug: every program with the engine waits for this tool. It runs once per build, and building plus running it
        // takes 25% less processor time than with ReleaseFast. The metallib is the same, byte for byte.
        const served_capture_mod = b.createModule(.{
            .root_source_file = b.path("src/served_capture_entry.zig"),
            .target = target,
            .optimize = .Debug,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_catalog", .module = catalog_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "fsopen", .module = fsopen_mod },
                .{ .name = "quickengine_abi", .module = quickengine_abi_mod },
                .{ .name = "quickdraft", .module = quickdraft_mod },
                .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
                .{ .name = "turbonax_dense_int8", .module = turbonax_dense_int8_mod },
                .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
                .{ .name = "turbonax_gdn", .module = turbonax_gdn_mod },
                .{ .name = "turbonax_hc", .module = turbonax_hc_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
                .{ .name = "turbonax_dflash2", .module = turbonax_dflash2_mod },
                .{ .name = "turbonax_nax_bf16", .module = turbonax_nax_bf16_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
                .{ .name = "qwen4_cuda", .module = qwen4_cuda_mod },
            },
        });
        const aot_metallib_exe = b.addExecutable(.{
            .name = "qwen4-aot-metallib",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tools/qwen4_aot_metallib.zig"),
                .target = target,
                .optimize = .Debug,
                .imports = &.{
                    .{ .name = "quicksilver", .module = qs_mod },
                    .{ .name = "quickgroup_catalog", .module = catalog_mod },
                    .{ .name = "served_capture", .module = served_capture_mod },
                    .{ .name = "quickengine_abi", .module = quickengine_abi_mod },
                    .{ .name = "metal_cli", .module = metal_cli_mod },
                    .{ .name = "metal_verify_record", .module = metal_verify_record_mod },
                },
            }),
        });
        const aot_cmd = b.addRunArtifact(aot_metallib_exe);
        aot_cmd.setName("qwen4-aot-metallib");
        const aot_out_dir = aot_cmd.addOutputDirectoryArg("qwen4_served_metallib");
        aot_cmd.addArg("--fetch-pinned");
        aot_cmd.addFileArg(qs_dep.path("scripts/ci/fetch-pinned.sh"));
        aot_cmd.addFileInput(qs_dep.path("scripts/ci/pins.tsv"));
        break :blk .{
            .zig_src = aot_out_dir.path(b, "qwen4_served_metallib.zig"),
            .identity_json = aot_out_dir.path(b, "qwen4_aot_identity.json"),
        };
    } else blk: {
        // Without precompiled Metal the capture tool is not built at all: every program with the engine would wait for
        // it. `scripts/package-qwen4.sh` refuses this placeholder (`enabled` is false).
        const stub_wf = b.addWriteFiles();
        break :blk .{
            .zig_src = stub_wf.add("qwen4_served_metallib.zig",
                \\// SPDX-License-Identifier: Apache-2.0
                \\pub const Entry = extern struct {
                \\    source_sha256: [32]u8,
                \\    lang_ver: u32,
                \\    math_mode: i32,
                \\};
                \\pub const Archive = struct {
                \\    metallib: []const u8,
                \\    manifest: []const Entry,
                \\};
                \\pub const enabled: bool = false;
                \\pub const unit_count: usize = 0;
                \\pub const toolchain_admitted_version: []const u8 = "";
                \\pub const toolchain_full_version: []const u8 = "";
                \\pub const sdk_version: []const u8 = "";
                \\pub const sdk_build_version: []const u8 = "";
                \\pub const metal_bin_sha256: []const u8 = "";
                \\pub const metallib_bin_sha256: []const u8 = "";
                \\pub const archive_sha256s = [_][]const u8{};
                \\pub const archives = [_]Archive{};
                \\
            ),
            .identity_json = stub_wf.add("qwen4_aot_identity.json",
                \\{
                \\  "enabled": false,
                \\  "unit_count": 0,
                \\  "archives": []
                \\}
                \\
            ),
        };
    };
    const served_metallib_src = aot_outputs.zig_src;

    const aot_identity_step = b.step("aot-identity", "Install qwen4 AOT Metal toolchain identity JSON receipt and linked third-party notices");
    aot_identity_step.dependOn(&b.addInstallFile(aot_outputs.identity_json, "share/qwen4/aot-identity.json").step);
    aot_identity_step.dependOn(&b.addInstallFile(turbonax_dep.path("NOTICE"), "share/qwen4/THIRD-PARTY-TURBONAX-NOTICE.txt").step);
    aot_identity_step.dependOn(&b.addInstallFile(turbonax_dep.path("LICENSE-MIT"), "share/qwen4/LICENSE-MIT").step);

    const served_metallib_mod = b.createModule(.{
        .root_source_file = served_metallib_src,
        .target = target,
        .optimize = optimize,
    });

    // ── Build-time AOT RDNA HSACO embedding (`gfx1151` + `gfx1201`) for Linux x86_64 ──
    // Export Quicksilver's generated `qs_fus__llm_greedy_argmax_f32` portable C++14 unit
    // verbatim from the pinned `quicksilver` dependency for `scripts/build-rdna-hsaco.sh`.
    const rdna_export_argmax_exe = b.addExecutable(.{
        .name = "rdna-export-argmax",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/rdna_export_argmax.zig"),
            .target = host_target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_host_dep.module("quicksilver") },
                .{ .name = "quickgroup_catalog", .module = catalog_host_mod },
            },
        }),
    });
    const run_rdna_export_argmax = b.addRunArtifact(rdna_export_argmax_exe);
    const argmax_unit_lp = run_rdna_export_argmax.addOutputFileArg("qs_fus__llm_greedy_argmax_f32.qk.hpp");

    const host_is_linux_x86_64 = b.graph.host.result.os.tag == .linux and
        target.result.os.tag == .linux and
        target.result.cpu.arch == .x86_64;
    const rdna_clang_path: ?[]const u8 = if (host_is_linux_x86_64)
        b.findProgram(.{ .names = &.{ "clang-19", "/opt/rocm/llvm/bin/clang", "clang" } })
    else
        null;
    const host_has_rdna_llvm = host_is_linux_x86_64 and blk_llvm: {
        const has_clang = rdna_clang_path != null;
        const has_lld = b.findProgram(.{ .names = &.{ "ld.lld-19", "/opt/rocm/llvm/bin/ld.lld", "ld.lld" } }) != null;
        const has_mc = b.findProgram(.{ .names = &.{ "llvm-mc-19", "/opt/rocm/llvm/bin/llvm-mc", "llvm-mc" } }) != null;
        const has_readelf = b.findProgram(.{ .names = &.{ "llvm-readelf-19", "/opt/rocm/llvm/bin/llvm-readelf", "llvm-readelf" } }) != null;
        break :blk_llvm has_clang and has_lld and has_mc and has_readelf;
    };
    // S6: Explicit `-Dprecompile-rdna=true` MUST fail closed on non-Linux-x86_64 hosts or without LLVM.
    if (precompile_rdna_opt == true) {
        if (!host_is_linux_x86_64) {
            std.debug.print(
                "qwen4: -Dprecompile-rdna=true requires a Linux x86_64 host and target (got host={s}-{s}, target={s}-{s})\n",
                .{ @tagName(b.graph.host.result.os.tag), @tagName(b.graph.host.result.cpu.arch), @tagName(target.result.os.tag), @tagName(target.result.cpu.arch) },
            );
            std.process.exit(1);
        }
        if (!host_has_rdna_llvm) {
            std.debug.print(
                "qwen4: -Dprecompile-rdna=true requires clang, llvm-mc, ld.lld, and llvm-readelf (install LLVM 19+ or ROCm LLVM)\n",
                .{},
            );
            std.process.exit(1);
        }
    } else if (precompile_rdna_opt == null and host_is_linux_x86_64 and !host_has_rdna_llvm) {
        // S7: Warn clearly when Linux x86_64 builds skip embedded HSACOs due to missing LLVM tools.
        std.log.warn(
            "qwen4: LLVM AMDGPU tools (clang, llvm-mc, ld.lld, llvm-readelf) not found; building without embedded RDNA HSACOs (install clang/lld/llvm or ROCm LLVM and rebuild with -Dprecompile-rdna=true)",
            .{},
        );
    }
    const rdna_aot_enabled = if (precompile_rdna_opt) |req| req else host_has_rdna_llvm;

    const quickgroup_formats_msl_mod = catalog_mod.import_table.get("metal_units").?.import_table.get("quickgroup_formats_msl").?;

    const rdna_aot_outputs: struct {
        zig_src: std.Build.LazyPath,
        identity_json: std.Build.LazyPath,
    } = if (rdna_aot_enabled) blk_rdna: {
        const clang_bin = rdna_clang_path.?;
        const g11_cmd = b.addSystemCommand(&.{"/bin/bash"});
        g11_cmd.setName("qwen4-rdna-hsaco-gfx1151");
        g11_cmd.setEnvironmentVariable("CLANG", clang_bin);
        g11_cmd.addFileArg(b.path("scripts/build-rdna-hsaco.sh"));
        g11_cmd.addDirectoryArg(qs_dep.path("."));
        g11_cmd.addArg("gfx1151");
        const g11_hsaco = g11_cmd.addOutputFileArg("qwen4_rdna_gfx1151.hsaco");
        g11_cmd.addFileArg(argmax_unit_lp);

        const g12_cmd = b.addSystemCommand(&.{"/bin/bash"});
        g12_cmd.setName("qwen4-rdna-hsaco-gfx1201");
        g12_cmd.setEnvironmentVariable("CLANG", clang_bin);
        g12_cmd.addFileArg(b.path("scripts/build-rdna-hsaco.sh"));
        g12_cmd.addDirectoryArg(qs_dep.path("."));
        g12_cmd.addArg("gfx1201");
        const g12_hsaco = g12_cmd.addOutputFileArg("qwen4_rdna_gfx1201.hsaco");
        g12_cmd.addFileArg(argmax_unit_lp);

        // S9: Register every Form A unit, every shared/ABI header they include, and every
        // Form B `.s` kernel in `qs_dep` as explicit file inputs so any local edit invalidates
        // Zig's build cache immediately.
        const form_a_inputs = [_][]const u8{
            "packages/qs_nonfinite/qs_nonfinite.h",
            "packages/groups/common/include/qs_kernel.h",
            "packages/groups/formats/kernels/qs_formats_abi.h",
            "packages/groups/formats/kernels/qs_formats_quant.qk.hpp",
            "packages/groups/formats/kernels/qs_hint_v2_params.h",
            "packages/groups/formats/kernels/qs_hint_v2_decode.h",
            "packages/groups/formats/kernels/qs_rdna_hint_wmma.h",
            "packages/groups/formats/kernels/qs_rdna_hint_dec.h",
            "packages/groups/formats/kernels/qs_formats_hint_v2_unpack.qk.hpp",
            "packages/groups/formats/kernels/qs_formats_hint_rot.qk.hpp",
            "packages/groups/rdna_matmul/kernels/qs_rdna_hint_gemv.qk.hpp",
            "packages/groups/rdna_matmul/kernels/qs_rdna_hint_wmma_i8.qk.hpp",
            "packages/groups/rdna_moe/kernels/qs_rdna_hint_moe_dec.qk.hpp",
            "packages/groups/rdna_moe/kernels/qs_rdna_hint_moe_wmma_i8.qk.hpp",
            "packages/groups/llm/kernels/qs_llm_abi.h",
            "packages/groups/llm/kernels/qs_llm_argmax_partials.qk.hpp",
            "packages/groups/fusion/kernels/qs_routing_abi.h",
            "packages/groups/fusion/kernels/qs_fusion_moe_group_dedup.qk.hpp",
            "packages/groups/fusion/kernels/qs_fusion_head_pick.qk.hpp",
            "packages/groups/fusion/kernels/qs_rdna_decode_ops_abi.h",
            "packages/groups/fusion/kernels/qs_fusion_rdna_decode_ops.qk.hpp",
            "packages/groups/fusion/kernels/qs_rdna_qwen4_aux_abi.h",
            "packages/groups/fusion/kernels/qs_fusion_rdna_qwen4_aux.qk.hpp",
        };
        for (form_a_inputs) |rel| {
            g11_cmd.addFileInput(qs_dep.path(rel));
            g12_cmd.addFileInput(qs_dep.path(rel));
        }
        const rdna_asm_groups = [_][]const u8{
            "rdna_sampling",
            "rdna_attn",
            "rdna_recurrent",
            "rdna_drafter",
            "rdna_matmul",
            "rdna_moe",
        };
        const chip_cmds = [_]struct { chip: []const u8, cmd: *std.Build.Step.Run }{
            .{ .chip = "gfx1151", .cmd = g11_cmd },
            .{ .chip = "gfx1201", .cmd = g12_cmd },
        };
        for (chip_cmds) |cc| {
            for (rdna_asm_groups) |grp| {
                const dir_rel = b.fmt("packages/groups/{s}/kernels/{s}", .{ grp, cc.chip });
                const open_sub = if (qs_dep.builder.root.sub_path.len > 0)
                    b.pathJoin(&.{ qs_dep.builder.root.sub_path, dir_rel })
                else
                    dir_rel;
                var d = qs_dep.builder.root.root_dir.handle.openDir(b.graph.io, open_sub, .{ .iterate = true }) catch |err| {
                    std.debug.print(
                        "qwen4: failed to open Form B RDNA kernel directory '{s}' in quicksilver dependency: {s}\n",
                        .{ dir_rel, @errorName(err) },
                    );
                    std.process.exit(1);
                };
                defer d.close(b.graph.io);
                var it = d.iterate();
                var asm_count: usize = 0;
                while (true) {
                    const ent = it.next(b.graph.io) catch |err| {
                        std.debug.print(
                            "qwen4: failed to read Form B RDNA kernel directory '{s}': {s}\n",
                            .{ dir_rel, @errorName(err) },
                        );
                        std.process.exit(1);
                    } orelse break;
                    if (ent.kind == .file and std.mem.endsWith(u8, ent.name, ".s")) {
                        cc.cmd.addFileInput(qs_dep.path(b.fmt("{s}/{s}", .{ dir_rel, ent.name })));
                        asm_count += 1;
                    }
                }
                if (asm_count == 0) {
                    std.debug.print(
                        "qwen4: Form B RDNA kernel directory '{s}' contains no '.s' files\n",
                        .{dir_rel},
                    );
                    std.process.exit(1);
                }
            }
        }

        const host_qs_mod = qs_host_dep.module("quicksilver");
        const host_abi_mod = b.createModule(.{
            .root_source_file = abi_root,
            .target = host_target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "fsopen", .module = host_qs_mod.import_table.get("fsopen").? },
                .{ .name = "plugin_boundary", .module = host_qs_mod.import_table.get("plugin_boundary").? },
                .{ .name = "qsyaml", .module = host_qs_mod.import_table.get("quickformats").?.import_table.get("qsyaml").? },
            },
        });
        const rdna_aot_exe = b.addExecutable(.{
            .name = "qwen4-rdna-aot",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tools/qwen4_rdna_aot.zig"),
                .target = host_target,
                .optimize = .ReleaseFast,
                .imports = &.{
                    .{ .name = "quickengine_abi", .module = host_abi_mod },
                },
            }),
        });
        const rdna_aot_cmd = b.addRunArtifact(rdna_aot_exe);
        rdna_aot_cmd.setName("qwen4-rdna-aot");
        const rdna_out_dir = rdna_aot_cmd.addOutputDirectoryArg("qwen4_served_rdna_hsaco");
        rdna_aot_cmd.addFileArg(g11_hsaco);
        rdna_aot_cmd.addFileArg(g12_hsaco);
        rdna_aot_cmd.addArg(clang_bin);
        break :blk_rdna .{
            .zig_src = rdna_out_dir.path(b, "qwen4_served_rdna_hsaco.zig"),
            .identity_json = rdna_out_dir.path(b, "qwen4_rdna_aot_identity.json"),
        };
    } else blk_rdna_stub: {
        const stub_wf = b.addWriteFiles();
        break :blk_rdna_stub .{
            .zig_src = stub_wf.add("qwen4_served_rdna_hsaco.zig",
                \\// SPDX-License-Identifier: Apache-2.0
                \\pub const enabled: bool = false;
                \\pub const gfx1151_hsaco: []const u8 = &.{};
                \\pub const gfx1201_hsaco: []const u8 = &.{};
                \\pub const gfx1151_sha256: []const u8 = "";
                \\pub const gfx1201_sha256: []const u8 = "";
                \\pub const compiler_version: []const u8 = "";
                \\
            ),
            .identity_json = stub_wf.add("qwen4_rdna_aot_identity.json",
                \\{
                \\  "enabled": false,
                \\  "bundles": []
                \\}
                \\
            ),
        };
    };
    const rdna_aot_identity_step = b.step("rdna-aot-identity", "Install qwen4 AOT RDNA HSACO identity JSON receipt and linked third-party notices");
    rdna_aot_identity_step.dependOn(&b.addInstallFile(rdna_aot_outputs.identity_json, "share/qwen4/rdna-aot-identity.json").step);
    rdna_aot_identity_step.dependOn(&b.addInstallFile(turbonax_dep.path("NOTICE"), "share/qwen4/THIRD-PARTY-TURBONAX-NOTICE.txt").step);
    rdna_aot_identity_step.dependOn(&b.addInstallFile(turbonax_dep.path("LICENSE-MIT"), "share/qwen4/LICENSE-MIT").step);

    const served_rdna_hsaco_mod = b.createModule(.{
        .root_source_file = rdna_aot_outputs.zig_src,
        .target = target,
        .optimize = optimize,
    });

    const qwen4_mod = b.addModule("qwen4", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_catalog", .module = catalog_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "quickgroup_llm", .module = quickgroup_llm_mod },
            .{ .name = "quickgroup_rdna_attn", .module = quickgroup_rdna_attn_mod },
            .{ .name = "quickformats", .module = quickformats_mod },
            .{ .name = "quickcache", .module = quickcache_mod },
            .{ .name = "quickbatch", .module = quickbatch_mod },
            .{ .name = "quickdraft", .module = quickdraft_mod },
            .{ .name = "quickstream", .module = quickstream_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "quickengine_abi", .module = quickengine_abi_mod },
            .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
            .{ .name = "turbonax_dense_int8", .module = turbonax_dense_int8_mod },
            .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
            .{ .name = "turbonax_gdn", .module = turbonax_gdn_mod },
            .{ .name = "turbonax_hc", .module = turbonax_hc_mod },
            .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
            .{ .name = "turbonax_dflash2", .module = turbonax_dflash2_mod },
            .{ .name = "turbonax_nax_bf16", .module = turbonax_nax_bf16_mod },
            .{ .name = "qwen4_model", .module = qwen4_model_mod },
            .{ .name = "qwen4_cuda", .module = qwen4_cuda_mod },
            .{ .name = "qwen4_served_metallib", .module = served_metallib_mod },
            .{ .name = "qwen4_served_rdna_hsaco", .module = served_rdna_hsaco_mod },
            .{ .name = "quickgroup_formats_msl", .module = quickgroup_formats_msl_mod },
        },
    });

    // For the list of blocked tokens (`src/shared/suppress.zig`): the template that qsrv takes from this
    // package when a model folder has none.
    qwen4_mod.addAnonymousImport("chat_template.jinja", .{ .root_source_file = b.path("chat_template.jinja") });

    const lib = b.addLibrary(.{
        .name = "qwen4",
        .linkage = .dynamic,
        .root_module = qwen4_mod,
    });
    b.installArtifact(lib);
    b.getInstallStep().dependOn(&b.addInstallFile(b.path("LICENSE"), "LICENSE").step);
    b.getInstallStep().dependOn(&b.addInstallFile(b.path("NOTICE"), "NOTICE").step);
    b.getInstallStep().dependOn(&b.addInstallFile(b.path("THIRD-PARTY-MLX.txt"), "THIRD-PARTY-MLX.txt").step);

    // ── Host unit + KGDAG contract test step (opens no GPU device) ───────────
    // `QWEN4_HOST_TEST` makes `src/shared/gpu_device.zig` refuse every device, so this step can run
    // beside GPU work. `no_gpu_device.c` stops a test that opens a Metal device without that file.
    // A test that needs a device belongs in `tests/gpu_*.zig` and `gpu-test`.
    const test_step = b.step("test", "Run host unit, recipe, ABI, and KGDAG tests for qwen4 (opens no GPU device)");
    const host_test = struct {
        /// The root module of a host test must be its own: the guard is linked into it.
        fn guard(owner: *std.Build, m: *std.Build.Module, os: std.Target.Os.Tag) void {
            if (os != .macos) return;
            m.link_libc = true;
            m.addCSourceFile(.{ .file = owner.path("tests/support/no_gpu_device.c") });
        }

        /// A copy of a module that the engine also uses, so that the guard stays out of the engine.
        fn ownCopy(owner: *std.Build, m: *std.Build.Module, options: std.Build.Module.CreateOptions) *std.Build.Module {
            const copy = owner.createModule(options);
            for (m.import_table.keys(), m.import_table.values()) |name, import| copy.addImport(name, import);
            return copy;
        }
    };
    const addHostTest = struct {
        fn run(owner: *std.Build, step: *std.Build.Step, t: *std.Build.Step.Compile, os: std.Target.Os.Tag) void {
            host_test.guard(owner, t.root_module, os);
            const run_t = owner.addRunArtifact(t);
            run_t.setCwd(owner.path("."));
            run_t.setEnvironmentVariable("QWEN4_HOST_TEST", "1");
            run_t.has_side_effects = true; // the tests read recipes, sources and notices that the build cache does not know
            step.dependOn(&run_t.step);
        }
    }.run;
    const target_os = target.result.os.tag;

    if (host_can_run_metal_aot) {
        const probe = b.addExecutable(.{
            .name = "qwen4-open-device-probe",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tests/support/open_device_probe.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
            }),
        });
        host_test.guard(b, probe.root_module, target_os);
        const run_probe = b.addRunArtifact(probe);
        run_probe.expectStdErrMatch("a host test opens a GPU device");
        run_probe.expectExitCode(86);
        test_step.dependOn(&run_probe.step);
    }

    const unit_tests = addStrictTest(b, runner, .{
        .name = "qwen4-unit-test",
        .root_module = host_test.ownCopy(b, qwen4_mod, .{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    addHostTest(b, test_step, unit_tests, target_os);

    const model_group_test = addStrictTest(b, runner, .{
        .name = "qwen4-model-group-test",
        .root_module = host_test.ownCopy(b, qwen4_model_mod, .{
            .root_source_file = b.path("groups/qwen4_model/src/root.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    addHostTest(b, test_step, model_group_test, target_os);

    // The engine is compiled anew for every program here, so a test file gets its own only when it needs a
    // fresh process: it claims the one-model slot of `engine_entry` (#140) or changes the environment.
    // Every other host test file belongs in tests/host_tests.zig.
    const host_test_files = [_]struct { name: []const u8, path: []const u8 }{
        .{ .name = "qwen4-host-test", .path = "tests/host_tests.zig" },
        .{ .name = "qwen4-engine-lifecycle-test", .path = "tests/engine_lifecycle_test.zig" },
        .{ .name = "qwen4-plan-open-test", .path = "tests/plan_open_test.zig" },
        .{ .name = "qwen4-hint-family-open-test", .path = "tests/hint_family_open_test.zig" },
        .{ .name = "qwen4-issue14-rewind-contract-test", .path = "tests/issue14_rewind_contract_test.zig" },
    };
    const kernel_units_opts = b.addOptions();
    kernel_units_opts.addOption([]const []const u8, "kernel_units", &qwen4_model_kernel_units);
    kernel_units_opts.addOption([]const []const u8, "cuda_kernel_units", &qwen4_cuda_kernel_units);
    const kernel_units_mod = kernel_units_opts.createModule();
    for (host_test_files) |ht| {
        const t = addStrictTest(b, runner, .{
            .name = ht.name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(ht.path),
                .target = target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "qwen4", .module = qwen4_mod },
                    .{ .name = "quicksilver", .module = qs_mod },
                    .{ .name = "turbonax_hc", .module = turbonax_hc_mod },
                    .{ .name = "kernel_units", .module = kernel_units_mod },
                    .{ .name = "quickengine_abi", .module = quickengine_abi_mod },
                },
            }),
        });
        // `engine_options_doc_test.zig` compares the option list of the README with the engine.
        t.root_module.addAnonymousImport("README.md", .{ .root_source_file = b.path("README.md") });
        addHostTest(b, test_step, t, target_os);
    }

    // ── Metal 4.0 LLVM AIR Lint (all qwen4_model shaders, CPU-only, <1s) ──
    const air_check_unit_tests = addStrictTest(b, runner, .{
        .name = "qwen4-air-check-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/qwen4_air_check.zig"),
            .target = host_target,
            .optimize = optimize,
        }),
    });
    test_step.dependOn(&b.addRunArtifact(air_check_unit_tests).step);

    const aot_tool_stub_wf = b.addWriteFiles();
    const aot_tool_stub = aot_tool_stub_wf.add("stub.zig", "");
    const aot_tool_stub_mod = b.createModule(.{
        .root_source_file = aot_tool_stub,
        .target = host_target,
        .optimize = optimize,
    });
    const aot_abi_stub = aot_tool_stub_wf.add("abi_stub.zig",
        \\pub const engine_abi = struct {
        \\    pub const version: u32 = 2;
        \\    pub const Engine = extern struct {
        \\        size: u32 = 0,
        \\        version: u32 = 2,
        \\        reserved: [8]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        \\    };
        \\};
        \\pub const model_vtable = struct { pub const model_abi_version: u32 = 3; };
        \\
    );
    const aot_abi_stub_mod = b.createModule(.{
        .root_source_file = aot_abi_stub,
        .target = host_target,
        .optimize = optimize,
    });
    const aot_metallib_unit_tests = addStrictTest(b, runner, .{
        .name = "qwen4-aot-metallib-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/qwen4_aot_metallib.zig"),
            .target = host_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = aot_tool_stub_mod },
                .{ .name = "quickgroup_catalog", .module = aot_tool_stub_mod },
                .{ .name = "served_capture", .module = aot_tool_stub_mod },
                .{ .name = "quickengine_abi", .module = aot_abi_stub_mod },
                .{ .name = "metal_cli", .module = metal_cli_host_mod },
                .{ .name = "metal_verify_record", .module = metal_verify_record_host_mod },
            },
        }),
    });
    test_step.dependOn(&b.addRunArtifact(aot_metallib_unit_tests).step);

    // Always runs: it reads this file and every file in tests/.
    const run_gate_audit = b.addRunArtifact(addStrictTest(b, runner, .{
        .name = "qwen4-gate-audit-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gate_audit_test.zig"),
            .target = host_target,
            .optimize = optimize,
            .imports = &.{.{ .name = "gate_audit", .module = turbonax_dep.module("gate_audit") }},
        }),
    }));
    run_gate_audit.setCwd(b.path("."));
    run_gate_audit.has_side_effects = true;
    b.step("gate-audit-test", "Refuse test binaries without a strict runner and tests that pass without a measurement").dependOn(&run_gate_audit.step);
    test_step.dependOn(&run_gate_audit.step);

    const run_pkg_qwen4_unit = b.addSystemCommand(&.{ "/bin/bash", "scripts/test-package-qwen4.sh" });
    run_pkg_qwen4_unit.setCwd(b.path("."));
    test_step.dependOn(&run_pkg_qwen4_unit.step);

    // The quicksilver dependency cannot build qsrv here: qsrv needs the tokenizer adapter that a
    // quicksilver checkout fetches.
    const pkg_qwen4_native_step = b.step("package-qwen4-test", "Before a release: build the qwen4 archive, verify it, and test it with a real qsrv (-Dqsrv=<path>)");
    if (b.option([]const u8, "qsrv", "Path of the qsrv command for package-qwen4-test")) |qsrv_path| {
        const run_pkg_qwen4_native = b.addSystemCommand(&.{ "/bin/bash", "scripts/test-package-qwen4.sh", "--native", qsrv_path });
        run_pkg_qwen4_native.setCwd(b.path("."));
        run_pkg_qwen4_native.has_side_effects = true;
        pkg_qwen4_native_step.dependOn(&run_pkg_qwen4_native.step);
    } else {
        pkg_qwen4_native_step.dependOn(&b.addFail("package-qwen4-test needs -Dqsrv=<path of the qsrv command>").step);
    }

    const air_check_exe = b.addExecutable(.{
        .name = "qwen4-air-check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/qwen4_air_check.zig"),
            .target = host_target,
            .optimize = .ReleaseFast,
        }),
    });
    const run_air_check = b.addRunArtifact(air_check_exe);
    run_air_check.setName("qwen4-air-check");
    run_air_check.addDirectoryArg(gen_out_dir);
    _ = run_air_check.addOutputFileArg("qwen4_air_check.ok");
    const air_check_step = b.step("air-check", "Compile and lint Metal 4.0 LLVM AIR (0 allocas, 0 outlined helpers) for all qwen4_model shaders");
    air_check_step.dependOn(&run_air_check.step);
    if (host_target.result.os.tag == .macos) {
        test_step.dependOn(&run_air_check.step);
    }

    // ── Quickpack (`qpk scan`) supply-chain & fixture hygiene check ──────────
    // Runs Quickpack's real `scanner.zig` (`ScanMode.package`) across every tracked
    // source directory and root file so raw binary fixtures cannot break `qpk install`.
    const scan_qsgate_mod = b.createModule(.{
        .root_source_file = qs_host_dep.path("packages/qsgate/src/root.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
    });
    const scan_backend_catalog_mod = b.createModule(.{
        .root_source_file = qs_host_dep.path("packages/quickdevice/src/backend_catalog.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "qsgate", .module = scan_qsgate_mod }},
    });
    const scan_fsopen_mod = b.createModule(.{
        .root_source_file = qs_host_dep.path("packages/fsopen/src/fsopen.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
    });
    const scan_qsenv_mod = b.createModule(.{
        .root_source_file = qs_host_dep.path("packages/qsenv/src/qsenv.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
    });
    const scan_qsyaml_mod = b.createModule(.{
        .root_source_file = qs_host_dep.path("packages/qsyaml/src/qsyaml.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "qsgate", .module = scan_qsgate_mod }},
    });
    const scan_qpk_opts = b.addOptions();
    scan_qpk_opts.addOption([]const u8, "host_metal_backend_rev", "main");
    scan_qpk_opts.addOption([]const u8, "required_zig_version", "0.17.1");
    const scan_qpk_opts_mod = scan_qpk_opts.createModule();
    const qpk_scanner_mod = b.createModule(.{
        .root_source_file = qs_host_dep.path("packages/quickpack/src/scanner.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{
            .{ .name = "qsgate", .module = scan_qsgate_mod },
            .{ .name = "backend_catalog", .module = scan_backend_catalog_mod },
            .{ .name = "fsopen", .module = scan_fsopen_mod },
            .{ .name = "qsenv", .module = scan_qsenv_mod },
            .{ .name = "qsyaml", .module = scan_qsyaml_mod },
            .{ .name = "qpk_build_opts", .module = scan_qpk_opts_mod },
        },
    });
    const qpk_scan_exe = b.addExecutable(.{
        .name = "qwen4-qpk-scan",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/qpk_scan_check.zig"),
            .target = host_target,
            .optimize = .ReleaseFast,
            .imports = &.{.{ .name = "qpk_scanner", .module = qpk_scanner_mod }},
        }),
    });
    const run_qpk_scan = b.addRunArtifact(qpk_scan_exe);
    run_qpk_scan.setName("qwen4-qpk-scan");
    run_qpk_scan.setCwd(b.path("."));
    run_qpk_scan.addArg(".");
    run_qpk_scan.has_side_effects = true;
    const qpk_scan_step = b.step("qpk-scan", "Run Quickpack scanner across the repo tree (0 HIGH findings required)");
    qpk_scan_step.dependOn(&run_qpk_scan.step);
    test_step.dependOn(&run_qpk_scan.step);

    // ── Quickpack lock freshness check (exact `quickpack_lookup.checkLock` used by `qsrv`) ──
    const lock_devmatch_mod = b.createModule(.{
        .root_source_file = qs_host_dep.path("packages/quickdevice/src/devmatch.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
        .imports = &.{
            .{ .name = "qsyaml", .module = scan_qsyaml_mod },
            .{ .name = "backend_catalog", .module = scan_backend_catalog_mod },
            .{ .name = "qsenv", .module = scan_qsenv_mod },
        },
    });
    const lock_qd_wf = b.addWriteFiles();
    const lock_qd_root = lock_qd_wf.add("quickdevice_devmatch.zig",
        \\pub const devmatch = @import("devmatch");
        \\
    );
    const lock_quickdevice_mod = b.createModule(.{
        .root_source_file = lock_qd_root,
        .target = host_target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "devmatch", .module = lock_devmatch_mod }},
    });
    const qpk_lookup_mod = b.createModule(.{
        .root_source_file = qs_host_dep.path("packages/quickpack/src/lookup.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = lock_quickdevice_mod },
            .{ .name = "qsgate", .module = scan_qsgate_mod },
            .{ .name = "backend_catalog", .module = scan_backend_catalog_mod },
            .{ .name = "fsopen", .module = scan_fsopen_mod },
            .{ .name = "qsenv", .module = scan_qsenv_mod },
            .{ .name = "qsyaml", .module = scan_qsyaml_mod },
            .{ .name = "qpk_build_opts", .module = scan_qpk_opts_mod },
        },
    });
    qpk_lookup_mod.addAnonymousImport("qpk_paths_tsv", .{
        .root_source_file = qs_host_dep.path("packages/quickpack/qpk-paths.tsv"),
    });
    const qpk_lock_check_exe = b.addExecutable(.{
        .name = "qwen4-qpk-lock-check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/qpk_lock_check.zig"),
            .target = host_target,
            .optimize = .ReleaseFast,
            .imports = &.{.{ .name = "quickpack_lookup", .module = qpk_lookup_mod }},
        }),
    });
    const run_qpk_lock_check = b.addRunArtifact(qpk_lock_check_exe);
    run_qpk_lock_check.setName("qwen4-qpk-lock-check");
    run_qpk_lock_check.setCwd(b.path("."));
    run_qpk_lock_check.addArg(".");
    run_qpk_lock_check.has_side_effects = true;
    const qpk_lock_check_step = b.step("qpk-lock-check", "Verify quickpack.lock matches quickpack.yaml via quickpack_lookup.checkLock");
    qpk_lock_check_step.dependOn(&run_qpk_lock_check.step);
    test_step.dependOn(&run_qpk_lock_check.step);

    // ── Live Apple10 GPU 0-ULP Parity Test Step ──────────────────────────────
    const gpu_step = b.step("gpu-test", "Run live Apple10 GPU 0-ULP parity tests for the qwen4_model KGDAG graphs");
    const gpu_parity_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-model-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_qwen4_model_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_catalog", .module = catalog_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "quickdraft", .module = quickdraft_mod },
                .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
                .{ .name = "turbonax_dense_int8", .module = turbonax_dense_int8_mod },
                .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
                .{ .name = "turbonax_gdn", .module = turbonax_gdn_mod },
                .{ .name = "turbonax_hc", .module = turbonax_hc_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
                .{ .name = "turbonax_dflash2", .module = turbonax_dflash2_mod },
                .{ .name = "turbonax_nax_bf16", .module = turbonax_nax_bf16_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
            },
        }),
    });
    const run_gpu = addGpuTestRun(gpu_parity_test);
    run_gpu.setCwd(b.path("."));
    gpu_step.dependOn(&run_gpu.step);
    b.step("gpu-model-parity", "Run the qwen4_model GPU parity suite").dependOn(&run_gpu.step);

    // Stock's bits for the oQ4e decode steps (invented weights, no checkpoint).
    const oq4e_decode_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-oq4e-decode-reference-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_oq4e_decode_reference_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_oq4e_decode = addGpuTestRun(oq4e_decode_test);
    run_oq4e_decode.setCwd(b.path("."));
    gpu_step.dependOn(&run_oq4e_decode.step);
    b.step("gpu-oq4e-decode-parity", "Run oQ4e HC + MoE decode reference GPU parity test").dependOn(&run_oq4e_decode.step);

    // Stock's bits for the oQ4e GDN, full attention, and LM head decode blocks (1..16 rows).
    const oq4e_gdn_attn_lm_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-oq4e-gdn-attn-lm-reference-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_oq4e_gdn_attn_lm_reference_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
                .{ .name = "turbonax_gdn", .module = turbonax_gdn_mod },
                .{ .name = "turbonax_nax_bf16", .module = turbonax_nax_bf16_mod },
            },
        }),
    });
    oq4e_gdn_attn_lm_test.root_module.addAnonymousImport("oq4e_decode_gdn.bin", .{
        .root_source_file = turbonax_dep.path("tests/data/oq4e_decode_gdn.bin"),
    });
    const run_oq4e_gdn_attn_lm = addGpuTestRun(oq4e_gdn_attn_lm_test);
    run_oq4e_gdn_attn_lm.setCwd(b.path("."));
    gpu_step.dependOn(&run_oq4e_gdn_attn_lm.step);
    b.step("gpu-oq4e-gdn-attn-lm-parity", "Run oQ4e GDN (F32 gate + plain==drafts + chunk agreement), full-attn, and LM head GPU parity test").dependOn(&run_oq4e_gdn_attn_lm.step);

    // One row alone against the same row in a verify step (GDN, HINT8 projections, linear dense
    // attention) plus read-only branching-tree verify PLE & slot state immutability (#84).
    const row_invariance_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-row-invariance-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_row_invariance_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "turbonax_gdn", .module = turbonax_gdn_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
            },
        }),
    });
    const run_row_invariance = addGpuTestRun(row_invariance_test);
    run_row_invariance.setCwd(b.path("."));
    gpu_step.dependOn(&run_row_invariance.step);
    b.step("gpu-row-invariance", "One row alone against the same row in a verify step + branching-tree PLE slot state immutability").dependOn(&run_row_invariance.step);

    // The logits of a whole verify step against plain decode of the same tokens (#84).
    const step_row_invariance_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-step-row-invariance-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_step_row_invariance_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
            },
        }),
    });
    const run_step_row_invariance = addGpuTestRun(step_row_invariance_test);
    run_step_row_invariance.setCwd(b.path("."));
    gpu_step.dependOn(&run_step_row_invariance.step);
    b.step("gpu-step-row-invariance-parity", "The logits of a verify step against plain decode of the same tokens").dependOn(&run_step_row_invariance.step);

    const batched_decode_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-batched-decode-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_batched_decode_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
            },
        }),
    });
    const run_batched_decode = addGpuTestRun(batched_decode_test);
    run_batched_decode.setCwd(b.path("."));
    gpu_step.dependOn(&run_batched_decode.step);
    b.step("gpu-batched-decode-parity", "Batched Metal decode B=2..16 bit-for-bit parity vs M=1 across all 7 HINT packs and oQ4e").dependOn(&run_batched_decode.step);

    // Issue #1: chunk-size invariance across 1, 12, 16, 32, 64, 82, 128 on full-geometry HINT4L/HINT8.
    const issue1_chunk_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-issue1-chunk-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_issue1_chunk_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
                .{ .name = "turbonax_gdn", .module = turbonax_gdn_mod },
                .{ .name = "turbonax_hc", .module = turbonax_hc_mod },
                .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
                .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_issue1_chunk = addGpuTestRun(issue1_chunk_test);
    run_issue1_chunk.setCwd(b.path("."));
    gpu_step.dependOn(&run_issue1_chunk.step);
    const gpu_issue1_parity_step = b.step("gpu-issue1-parity", "Run Issue #1 chunk-size invariance GPU parity test");
    gpu_issue1_parity_step.dependOn(&run_issue1_chunk.step);
    const gpu_issue1_compile_step = b.step("gpu-issue1-compile", "Compile-check Issue #1 chunk-size invariance GPU test");
    gpu_issue1_compile_step.dependOn(&b.addInstallArtifact(issue1_chunk_test, .{}).step);

    // Issue #37 / #67 point 1: >8K tokens oQ4e with MTP drafting on (no OOM/crash, 0-ULP parity, rt_jit==0).
    const issue37_oq4e_mtp_8k_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-issue37-oq4e-mtp-8k-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_issue37_oq4e_mtp_8k_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
            },
        }),
    });
    const run_issue37_oq4e_mtp_8k = addGpuTestRun(issue37_oq4e_mtp_8k_test);
    run_issue37_oq4e_mtp_8k.setCwd(b.path("."));
    gpu_step.dependOn(&run_issue37_oq4e_mtp_8k.step);
    const gpu_issue37_parity_step = b.step("gpu-issue37-parity", "Run Issue #37 oQ4e >8K MTP drafting GPU parity test");
    gpu_issue37_parity_step.dependOn(&run_issue37_oq4e_mtp_8k.step);
    const gpu_issue37_compile_step = b.step("gpu-issue37-compile", "Compile-check Issue #37 oQ4e >8K MTP drafting GPU test");
    gpu_issue37_compile_step.dependOn(&b.addInstallArtifact(issue37_oq4e_mtp_8k_test, .{}).step);

    // Issue #80: a chat turn that reuses the state of the last conversation answers like a cold one.
    const issue80_prompt_reuse_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-issue80-prompt-reuse-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_issue80_prompt_reuse_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_issue80_prompt_reuse = addGpuTestRun(issue80_prompt_reuse_test);
    run_issue80_prompt_reuse.setCwd(b.path("."));
    gpu_step.dependOn(&run_issue80_prompt_reuse.step);
    b.step("gpu-issue80-parity", "Run the prompt reuse GPU test").dependOn(&run_issue80_prompt_reuse.step);
    b.step("gpu-issue80-compile", "Build the prompt reuse GPU test").dependOn(&b.addInstallArtifact(issue80_prompt_reuse_test, .{}).step);

    // Issue #51: Q2 LM-head x_rot_f16/Pass-1 check + encodeMoeM1 generic .hint8 and .bf16 branches.
    const issue51_coverage_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-issue51-coverage-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_issue51_coverage_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_issue51_coverage = addGpuTestRun(issue51_coverage_test);
    run_issue51_coverage.setCwd(b.path("."));
    gpu_step.dependOn(&run_issue51_coverage.step);
    const gpu_issue51_parity_step = b.step("gpu-issue51-parity", "Run Issue #51 missing-path GPU coverage tests");
    gpu_issue51_parity_step.dependOn(&run_issue51_coverage.step);
    const gpu_issue51_compile_step = b.step("gpu-issue51-compile", "Compile-check Issue #51 missing-path GPU coverage tests");
    gpu_issue51_compile_step.dependOn(&b.addInstallArtifact(issue51_coverage_test, .{}).step);

    // Issue #71 + turbonax#119/#130: 64K split QSA select + O(N) persistent qsa_k_pool_{q,s} GPU parity.
    const qsa_split_pool_parity_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-qsa-split-pool-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_qsa_split_pool_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_qsa_split_pool_parity = addGpuTestRun(qsa_split_pool_parity_test);
    run_qsa_split_pool_parity.setCwd(b.path("."));
    gpu_step.dependOn(&run_qsa_split_pool_parity.step);
    b.step("gpu-qsa-split-pool-parity", "Run #119/#130 64K split QSA select + #71 persistent pool_q GPU parity tests").dependOn(&run_qsa_split_pool_parity.step);
    b.step("gpu-qsa-split-pool-compile", "Compile-check #119/#130/#71 QSA split/pool GPU parity tests").dependOn(&b.addInstallArtifact(qsa_split_pool_parity_test, .{}).step);

    // Prefill router option (`prefill_router`: default BF16, override INT8) GPU parity on HINT4L & HINT8.
    const prefill_router_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-prefill-router-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_prefill_router_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_prefill_router = addGpuTestRun(prefill_router_test);
    run_prefill_router.setCwd(b.path("."));
    gpu_step.dependOn(&run_prefill_router.step);
    b.step("gpu-prefill-router-parity", "Run the prefill_router GPU parity tests").dependOn(&run_prefill_router.step);

    // Focused GPU numerics parity test (GDN linear prefill apd bf16 round).
    const gpu_numerics_apd_router_ple_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-numerics-apd-router-ple-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_numerics_apd_router_ple_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
            },
        }),
    });
    const run_gpu_numerics_apd_router_ple = addGpuTestRun(gpu_numerics_apd_router_ple_test);
    run_gpu_numerics_apd_router_ple.setCwd(b.path("."));
    gpu_step.dependOn(&run_gpu_numerics_apd_router_ple.step);
    b.step("gpu-numerics-apd-router-ple-parity", "Run focused GPU numerics parity test (GDN linear prefill apd bf16 round)").dependOn(&run_gpu_numerics_apd_router_ple.step);

    // Device tests of single kernels and of the executor's arenas (#107: `test` opens no device).
    const device_test_step = b.step("gpu-device-parity", "Run the kernel and arena tests that need a GPU device");
    const model_group_gpu_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-model-group-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_model_group_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
            },
        }),
    });
    const executor_arena_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-executor-arena-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_executor_arena_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const fc_prewarm_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-fc-prewarm-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_fc_prewarm_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_catalog", .module = catalog_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
                .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
                .{ .name = "turbonax_nax_bf16", .module = turbonax_nax_bf16_mod },
                .{ .name = "turbonax_gdn", .module = turbonax_gdn_mod },
                .{ .name = "turbonax_hc", .module = turbonax_hc_mod },
                .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
            },
        }),
    });
    const run_fc_prewarm = addGpuTestRun(fc_prewarm_test);
    run_fc_prewarm.setCwd(b.path("."));
    b.step("gpu-fc-prewarm-parity", "Run load-time FC prewarm and fail-closed 12-family GPU parity tests (#73/#82)").dependOn(&run_fc_prewarm.step);
    b.step("gpu-fc-prewarm-compile", "Build gpu-fc-prewarm-parity without running it").dependOn(&b.addInstallArtifact(fc_prewarm_test, .{}).step);
    const device_compile_step = b.step("gpu-device-compile", "Build gpu-device-parity without running it");
    device_compile_step.dependOn(&b.addInstallArtifact(fc_prewarm_test, .{}).step);
    device_test_step.dependOn(&run_fc_prewarm.step);
    gpu_step.dependOn(&run_fc_prewarm.step);
    for ([_]*std.Build.Step.Compile{ model_group_gpu_test, executor_arena_test }) |t| {
        const run_t = addGpuTestRun(t);
        run_t.setCwd(b.path("."));
        device_test_step.dependOn(&run_t.step);
        gpu_step.dependOn(&run_t.step);
        device_compile_step.dependOn(&b.addInstallArtifact(t, .{}).step);
    }

    // Issue #31: 0-of-500 stock MLX parity on both decode routers (softmax + fused), including
    // all 29 BF16-rounded probability tie rows (`turbonax#135`).
    const issue31_fused_router_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-issue31-fused-router-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_issue31_fused_router_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_issue31_fused_router = addGpuTestRun(issue31_fused_router_test);
    run_issue31_fused_router.setCwd(b.path("."));
    gpu_step.dependOn(&run_issue31_fused_router.step);
    b.step("gpu-issue31-parity", "Run Issue #31 0-of-500 fused & softmax decode router GPU parity test").dependOn(&run_issue31_fused_router.step);

    // Issue #70 core GPU parity test: fused Dflash2DynConvRmsNormCore vs unfused stage-1 DynConv + rmsNorm.
    const issue70_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-issue70-decode-dflash2-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_issue70_decode_dflash2_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
                .{ .name = "turbonax_dflash2", .module = turbonax_dflash2_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
            },
        }),
    });
    const run_issue70 = addGpuTestRun(issue70_test);
    run_issue70.setCwd(b.path("."));
    gpu_step.dependOn(&run_issue70.step);
    b.step("gpu-issue70-parity", "Run Issue #70 DFlash2 DynConv+RMSNorm GPU parity test").dependOn(&run_issue70.step);
    b.step("gpu-issue70-compile", "Compile-check Issue #70 DFlash2 DynConv+RMSNorm GPU parity test").dependOn(&b.addInstallArtifact(issue70_test, .{}).step);

    // Issue #70 polish GPU parity test: TopKFiniteF32 (k1 + warp bitonic) and RowGatherF32.
    const gpu_issue70_polish_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-issue70-polish-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_issue70_polish_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
            },
        }),
    });
    const run_gpu_issue70_polish = addGpuTestRun(gpu_issue70_polish_test);
    run_gpu_issue70_polish.setCwd(b.path("."));
    gpu_step.dependOn(&run_gpu_issue70_polish.step);
    b.step("gpu-issue70-polish-parity", "Run live GPU 0-ULP parity tests for issue #70 KGDAG polish").dependOn(&run_gpu_issue70_polish.step);
    b.step("gpu-issue70-polish-compile", "Compile-check issue #70 KGDAG polish GPU parity test binary").dependOn(&b.addInstallArtifact(gpu_issue70_polish_test, .{}).step);

    // Issue #84: LM-head BF16 rounding row invariance (M=1 vs M=2,3,4,8), lowest-index ties, and served verify path.
    const lm_head_row_invariance_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-lm-head-row-invariance-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_lm_head_row_invariance_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
            },
        }),
    });
    const run_lm_head_row_invariance = addGpuTestRun(lm_head_row_invariance_test);
    run_lm_head_row_invariance.setCwd(b.path("."));
    gpu_step.dependOn(&run_lm_head_row_invariance.step);
    b.step("gpu-lm-head-parity", "Run LM-head BF16 rounding row-invariance and served verify GPU parity tests (#84)").dependOn(&run_lm_head_row_invariance.step);

    // Issue #84: Tree-aware dense GQA SDPA (`DenseSdpaTreeD256Core`) 0-ULP parity vs sequential M=1 `qs.ops.sdpa(.mlx)`.
    const dense_sdpa_tree_parity_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-dense-sdpa-tree-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_dense_sdpa_tree_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
            },
        }),
    });
    const run_dense_sdpa_tree_parity = addGpuTestRun(dense_sdpa_tree_parity_test);
    run_dense_sdpa_tree_parity.setCwd(b.path("."));
    gpu_step.dependOn(&run_dense_sdpa_tree_parity.step);
    b.step("gpu-dense-sdpa-tree-parity", "Run DenseSdpaTreeD256 0-ULP linear/tree GPU parity and repeatability tests (#84)").dependOn(&run_dense_sdpa_tree_parity.step);

    // Issue #144: oQ4e MTP P0 wins (Q2 coarse LM-head + exact Q6-G64 rescore, zero-copy dense KV + fused prep/SDPA).
    const issue144_oq4e_mtp_speed_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-issue144-oq4e-mtp-speed-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_issue144_oq4e_mtp_speed_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
                .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_issue144_oq4e_mtp_speed = addGpuTestRun(issue144_oq4e_mtp_speed_test);
    run_issue144_oq4e_mtp_speed.setCwd(b.path("."));
    gpu_step.dependOn(&run_issue144_oq4e_mtp_speed.step);
    b.step("gpu-issue144-parity", "Run Issue #144 oQ4e MTP Q2 LM-head + zero-copy dense KV GPU parity tests").dependOn(&run_issue144_oq4e_mtp_speed.step);
    b.step("gpu-issue144-compile", "Compile-check Issue #144 oQ4e MTP GPU parity tests").dependOn(&b.addInstallArtifact(issue144_oq4e_mtp_speed_test, .{}).step);

    // Issue #3: Plain greedy decode 1-token-ahead GPU parity, drain, ToolGate, suppress mask, and NaN contracts.
    const plain_1ahead_parity_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-plain-1ahead-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_plain_1ahead_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_plain_1ahead_parity = addGpuTestRun(plain_1ahead_parity_test);
    run_plain_1ahead_parity.setCwd(b.path("."));
    gpu_step.dependOn(&run_plain_1ahead_parity.step);
    b.step("gpu-plain-1ahead-parity", "Run Issue #3 plain greedy decode 1-token-ahead GPU parity & contract tests").dependOn(&run_plain_1ahead_parity.step);
    b.step("gpu-plain-1ahead-compile", "Compile-check Issue #3 plain greedy decode 1-token-ahead GPU parity tests").dependOn(&b.addInstallArtifact(plain_1ahead_parity_test, .{}).step);

    // Issue #207: oQ4e sparse lazy MTP pre-draft GPU parity, boundary, discard & deterministic overlap tests.
    const mtp_lazy_parity_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-mtp-lazy-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_mtp_lazy_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_mtp_lazy_parity = addGpuTestRun(mtp_lazy_parity_test);
    run_mtp_lazy_parity.setCwd(b.path("."));
    gpu_step.dependOn(&run_mtp_lazy_parity.step);
    b.step("gpu-mtp-lazy-parity", "Run oQ4e sparse lazy MTP pre-draft GPU parity, boundary & gated overlap tests").dependOn(&run_mtp_lazy_parity.step);
    b.step("gpu-mtp-lazy-compile", "Compile-check oQ4e sparse lazy MTP pre-draft GPU parity tests").dependOn(&b.addInstallArtifact(mtp_lazy_parity_test, .{}).step);

    // Issue #207 item 2 Part 2: Single-sync greedy DFlash2 GPU parity, abort zero-write, ToolGate, and NaN contracts.
    const df2_1sync_parity_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-df2-1sync-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_df2_1sync_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "turbonax_quant", .module = turbonax_quant_mod },
                .{ .name = "turbonax_nax_int8", .module = turbonax_nax_int8_mod },
                .{ .name = "turbonax_qsa", .module = turbonax_qsa_mod },
            },
        }),
    });
    const run_df2_1sync_parity = addGpuTestRun(df2_1sync_parity_test);
    run_df2_1sync_parity.setCwd(b.path("."));
    gpu_step.dependOn(&run_df2_1sync_parity.step);
    b.step("gpu-df2-1sync-parity", "Run Issue #207 Part 2 single-sync greedy DFlash2 GPU parity & contract tests").dependOn(&run_df2_1sync_parity.step);
    b.step("gpu-df2-1sync-compile", "Compile-check Issue #207 Part 2 single-sync greedy DFlash2 GPU parity tests").dependOn(&b.addInstallArtifact(df2_1sync_parity_test, .{}).step);

    // Issue #146: PleGateSigCore F8 sigmoid parity (65536 BF16), PleDecodeQ4G32Store F12 NaN + vectorized parity,
    // and DenseSdpaTreeD256Core O4 NaN propagation + vectorized 0-ULP parity.
    const issue146_model_kernels_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-issue146-model-kernels-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_issue146_model_kernels_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
                .{ .name = "quickmlx", .module = qs_dep.module("quickmlx") },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
            },
        }),
    });
    const run_issue146_model_kernels = addGpuTestRun(issue146_model_kernels_test);
    run_issue146_model_kernels.setCwd(b.path("."));
    gpu_step.dependOn(&run_issue146_model_kernels.step);
    b.step("gpu-issue146-parity", "Run Issue #146 qwen4_model kernels GPU parity tests").dependOn(&run_issue146_model_kernels.step);
    b.step("gpu-issue146-compile", "Build gpu-issue146-parity without running it").dependOn(&b.addInstallArtifact(issue146_model_kernels_test, .{}).step);

    // Tight-buffer Metal Shader Validation reach test for all `qwen4_model` contracts.
    // Env vars are scoped strictly to this run step so validation does not leak into other GPU steps.
    const reach_validation_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-reach-validation-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_model_reach_validation_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
                .{ .name = "qwen4_model", .module = qwen4_model_mod },
            },
        }),
    });
    const run_reach_validation = addGpuTestRun(reach_validation_test);
    run_reach_validation.setCwd(b.path("."));
    run_reach_validation.setEnvironmentVariable("MTL_SHADER_VALIDATION", "1");
    run_reach_validation.setEnvironmentVariable("MTL_SHADER_VALIDATION_REPORT_TO_STDERR", "1");
    gpu_step.dependOn(&run_reach_validation.step);
    b.step("gpu-reach-validation", "Run tight-buffer Metal Shader Validation reach test for all qwen4_model contracts").dependOn(&run_reach_validation.step);

    // RDNA producer output-domain GPU test (closes the 36 data-dependent GPU-produced index rows on AMD HSA).
    const rdna_producer_domain_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-rdna-producer-domain-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_rdna_producer_domain_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_fusion", .module = fusion_mod },
                .{ .name = "quickgroup_llm", .module = quickgroup_llm_mod },
                .{ .name = "quickgroup_rdna_attn", .module = quickgroup_rdna_attn_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_rdna_producer_domain = addGpuTestRun(rdna_producer_domain_test);
    run_rdna_producer_domain.setCwd(b.path("."));
    b.step("gpu-rdna-producer-domain", "Run AMD RDNA producer output-domain GPU test (router/group/dedup/qsa_topk)").dependOn(&run_rdna_producer_domain.step);

    const install_argmax_unit = b.addInstallFile(argmax_unit_lp, "share/qs_fus__llm_greedy_argmax_f32.qk.hpp");
    b.step("rdna-argmax-unit", "Export pinned quicksilver's generated qs_fus__llm_greedy_argmax_f32.qk.hpp for build-rdna-hsaco.sh").dependOn(&install_argmax_unit.step);

    const rdna_row_invariance_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-rdna-row-invariance-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_rdna_row_invariance_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_fusion", .module = fusion_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_rdna_row_invariance = addGpuTestRun(rdna_row_invariance_test);
    run_rdna_row_invariance.setCwd(b.path("."));
    b.step("gpu-rdna-row-invariance", "Run AMD RDNA M=1 vs M=2..8 row-invariance GPU test (#204)").dependOn(&run_rdna_row_invariance.step);

    const cuda_batch_parity_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-cuda-batch-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_cuda_batch_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_cuda_batch_parity = addGpuTestRun(cuda_batch_parity_test);
    run_cuda_batch_parity.setCwd(b.path("."));
    b.step("gpu-cuda-batch-parity", "Run NVIDIA CUDA B=1..16 batched MTP & slot-isolation GPU parity test (#352 B4)").dependOn(&run_cuda_batch_parity.step);

    const cuda_standard_cell_parity_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-cuda-standard-cell-parity-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_cuda_standard_cell_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_cuda_standard_cell_parity = addGpuTestRun(cuda_standard_cell_parity_test);
    run_cuda_standard_cell_parity.setCwd(b.path("."));
    b.step("gpu-cuda-standard-cell-parity", "Run NVIDIA CUDA 16K/1024 standard-cell (p01/p14/p21) Basalt v0.11.0 parity test").dependOn(&run_cuda_standard_cell_parity.step);

    const rdna_hint_suppress_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-rdna-hint-suppress-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_rdna_hint_suppress_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_rdna_hint_suppress = addGpuTestRun(rdna_hint_suppress_test);
    run_rdna_hint_suppress.setCwd(b.path("."));
    b.step("gpu-rdna-hint-suppress", "Run AMD RDNA HINT2-8 suppress-mask verify+draft GPU parity test (#243)").dependOn(&run_rdna_hint_suppress.step);

    // CUDA HINT2-8 strict-IEEE kernel parity + determinism/race test (`nvcc`, no `--use_fast_math`, #358 B9).
    const cuda_hint_arch = if (std.mem.eql(u8, cuda_arch, "auto")) "sm_120a" else cuda_arch;
    const cuda_hint_parity_cmd = b.addSystemCommand(&.{
        "sh",
        "-c",
        "nvcc -std=c++20 -O3 -arch=\"$1\" -I groups/qwen4_cuda/kernels groups/qwen4_cuda/kernels/test_hint2_8_parity.cu -o \"$2\" && \"$2\"",
        "sh",
        cuda_hint_arch,
        "/tmp/qwen4_test_hint2_8_parity",
    });
    cuda_hint_parity_cmd.setCwd(b.path("."));
    b.step("gpu-cuda-hint-parity", "Compile & run NVIDIA CUDA HINT2-8 strict-IEEE 0-ULP kernel parity & race suite").dependOn(&cuda_hint_parity_cmd.step);

    // HINT8 and HINT4L packs with a DFlash2 drafter, opened and served by the engine.
    const dflash2_engine_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-dflash2-engine-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_dflash2_engine_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_dflash2_engine = addGpuTestRun(dflash2_engine_test);
    run_dflash2_engine.setCwd(b.path("."));
    gpu_step.dependOn(&run_dflash2_engine.step);

    // DFlash2 drafts of several requests, each with its state in its own place.
    const group_drafts_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-group-drafts-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_group_drafts_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_group_drafts = addGpuTestRun(group_drafts_test);
    run_group_drafts.setCwd(b.path("."));
    gpu_step.dependOn(&run_group_drafts.step);
    b.step("gpu-group-drafts-parity", "DFlash2 drafts in every place of a pool block against place 0 alone").dependOn(&run_group_drafts.step);
    b.step("gpu-group-drafts-compile", "Build gpu-group-drafts-parity without running it").dependOn(&b.addInstallArtifact(group_drafts_test, .{}).step);

    // The same through the engine: requests that come, draft together, end and are cancelled.
    const group_serve_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-group-serve-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_group_serve_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_group_serve = addGpuTestRun(group_serve_test);
    run_group_serve.setCwd(b.path("."));
    gpu_step.dependOn(&run_group_serve.step);
    b.step("gpu-group-serve-parity", "Serve several requests with DFlash2 drafts: each answer is the one the request gets alone").dependOn(&run_group_serve.step);
    b.step("gpu-group-serve-compile", "Build gpu-group-serve-parity without running it").dependOn(&b.addInstallArtifact(group_serve_test, .{}).step);

    // Issue #207 item 2: Single-wait greedy DFlash2 rounds with cached PLE (`ple_mode="cached"`).
    const df2_1sync_cached_ple_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-df2-1sync-cached-ple-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_df2_1sync_cached_ple_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "qwen4", .module = qwen4_mod },
            },
        }),
    });
    const run_df2_1sync_cached_ple = addGpuTestRun(df2_1sync_cached_ple_test);
    run_df2_1sync_cached_ple.setCwd(b.path("."));
    gpu_step.dependOn(&run_df2_1sync_cached_ple.step);
    b.step("gpu-df2-1sync-cached-ple-parity", "Run Issue #207 single-wait DFlash2 cached-PLE GPU parity tests").dependOn(&run_df2_1sync_cached_ple.step);
    b.step("gpu-df2-1sync-cached-ple-compile", "Compile-check Issue #207 single-wait DFlash2 cached-PLE GPU parity tests").dependOn(&b.addInstallArtifact(df2_1sync_cached_ple_test, .{}).step);
    b.step("gpu-dflash2-engine-parity", "Serve small HINT packs with a DFlash2 drafter: answers with drafts are the answers without").dependOn(&run_dflash2_engine.step);
    b.step("gpu-dflash2-engine-compile", "Build gpu-dflash2-engine-parity without running it").dependOn(&b.addInstallArtifact(dflash2_engine_test, .{}).step);

    // Served draft rounds against plain decode on a real pack; needs QWEN4_REAL_PACK, so it is not in gpu-test.
    const real_pack_rounds_test = addStrictTest(b, runner, .{
        .name = "qwen4-gpu-real-pack-rounds-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_real_pack_rounds_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "qwen4", .module = qwen4_mod }},
        }),
    });
    const run_real_pack_rounds = addGpuTestRun(real_pack_rounds_test);
    b.step("gpu-real-pack-rounds", "Compare served draft rounds with plain decode on the pack in QWEN4_REAL_PACK").dependOn(&run_real_pack_rounds.step);
    b.step("gpu-real-pack-rounds-compile", "Build gpu-real-pack-rounds without running it").dependOn(&b.addInstallArtifact(real_pack_rounds_test, .{}).step);

    const gpu_compile_step = b.step("gpu-compile", "Compile-check GPU parity test binary without touching GPU");
    gpu_compile_step.dependOn(&b.addInstallArtifact(dflash2_engine_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(group_drafts_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(group_serve_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(df2_1sync_cached_ple_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(real_pack_rounds_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(model_group_gpu_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(executor_arena_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(fc_prewarm_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(mtp_lazy_parity_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(df2_1sync_parity_test, .{}).step);
    b.step("gpu-rdna-producer-domain-compile", "Build gpu-rdna-producer-domain without running it").dependOn(&b.addInstallArtifact(rdna_producer_domain_test, .{}).step);
    b.step("gpu-rdna-row-invariance-compile", "Build gpu-rdna-row-invariance without running it").dependOn(&b.addInstallArtifact(rdna_row_invariance_test, .{}).step);
    b.step("gpu-cuda-batch-parity-compile", "Build gpu-cuda-batch-parity without running it").dependOn(&b.addInstallArtifact(cuda_batch_parity_test, .{}).step);
    b.step("gpu-cuda-standard-cell-parity-compile", "Build gpu-cuda-standard-cell-parity without running it").dependOn(&b.addInstallArtifact(cuda_standard_cell_parity_test, .{}).step);
    b.step("gpu-rdna-hint-suppress-compile", "Build gpu-rdna-hint-suppress without running it").dependOn(&b.addInstallArtifact(rdna_hint_suppress_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(rdna_producer_domain_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(rdna_row_invariance_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(rdna_hint_suppress_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(cuda_batch_parity_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(cuda_standard_cell_parity_test, .{}).step);
    b.step("gpu-model-compile", "Build gpu-model-parity without running it").dependOn(&b.addInstallArtifact(gpu_parity_test, .{}).step);
    b.step("gpu-prefill-router-compile", "Build gpu-prefill-router-parity without running it").dependOn(&b.addInstallArtifact(prefill_router_test, .{}).step);
    b.step("gpu-issue31-compile", "Build gpu-issue31-parity without running it").dependOn(&b.addInstallArtifact(issue31_fused_router_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(gpu_parity_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(prefill_router_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(issue31_fused_router_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(issue70_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(gpu_issue70_polish_test, .{}).step);
    b.step("gpu-lm-head-compile", "Build gpu-lm-head-parity without running it").dependOn(&b.addInstallArtifact(lm_head_row_invariance_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(lm_head_row_invariance_test, .{}).step);
    b.step("gpu-dense-sdpa-tree-compile", "Build gpu-dense-sdpa-tree-parity without running it").dependOn(&b.addInstallArtifact(dense_sdpa_tree_parity_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(dense_sdpa_tree_parity_test, .{}).step);
    b.step("gpu-reach-validation-compile", "Build gpu-reach-validation without running it").dependOn(&b.addInstallArtifact(reach_validation_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(reach_validation_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(oq4e_decode_test, .{}).step);
    b.step("gpu-oq4e-gdn-attn-lm-compile", "Build oQ4e GDN/Attn/LM reference GPU test without running it").dependOn(&b.addInstallArtifact(oq4e_gdn_attn_lm_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(oq4e_gdn_attn_lm_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(row_invariance_test, .{}).step);
    b.step("gpu-step-row-invariance-compile", "Build gpu-step-row-invariance-parity without running it").dependOn(&b.addInstallArtifact(step_row_invariance_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(step_row_invariance_test, .{}).step);
    b.step("gpu-batched-decode-compile", "Build gpu-batched-decode-parity without running it").dependOn(&b.addInstallArtifact(batched_decode_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(batched_decode_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(issue37_oq4e_mtp_8k_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(issue80_prompt_reuse_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(issue1_chunk_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(issue51_coverage_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(issue144_oq4e_mtp_speed_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(plain_1ahead_parity_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(gpu_numerics_apd_router_ple_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(issue146_model_kernels_test, .{}).step);
    gpu_compile_step.dependOn(&b.addInstallArtifact(qsa_split_pool_parity_test, .{}).step);

    if (only) |filter| @import("turbonax").requireFilterMatch(b, filter);
}
