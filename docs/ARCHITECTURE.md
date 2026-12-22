# `quicksilver-ai/qwen4` — Reference QuickPack (`qpk`) Runner Architecture

This repository is the canonical reference implementation for standalone Quicksilver `qpk` model runner repositories.

## Design Principles

1. **Zero MLX, Zero Vendoring**
   - `libqwen4.dylib` exports pure C-ABI `QsModelVtable` (`qs_model_vtable_v1`) with zero `libmlx` / `libmlxc` symbols.
   - All shared runtime libraries (`quickengine`, `quickdraft`, `quickbatch`), core kernel groups (`quickgroup-*`), and TurboNAX v2 composable NAX/FWHT/attention cores (`davidtai/turbonax`) are declared in `quickpack.yaml` and installed via `qpk`.
   - Model-specific kernels live strictly in `groups/qwen4_model/kernels/*.qkh.hpp` as 100% composable `quickgroup_fusion` cores (`PleGatherCore`, `Dflash2DynConvCore`, `Dflash2DynConvRmsNormCore`, `Dflash2TargetTapCore`, `MoeRouteSortCore`, `GdnConvQkNormCore`, `GdnDecayBetaCore` — 16 graphs total), verified by the anti-stub-hook audit (`tests/model_kernel_audit_test.zig`).

2. **Two First-Class Execution Routes (`routes/hint8` & `routes/oq4e`)**
   - **`routes/hint8`** (Fast 8-bit INT8 NAX + HINT4L MoE):
     - Consumes `turbonax_nax_int8`, `turbonax_attn` (INT8 QSA), `turbonax_qwen4` (FWHT-256 epilogues `EPI=1/2/3/4/9`, GDN chunk WY, HC mix, PLE conv), `turbonax_nax_bf16` (row-invariant Q4 draft head), and `groups/qwen4_model`.
     - Supports `hint8-rf`, `hint4l-g16-b256f`, and `hint4xl-g16m8` checkpoints with 1-launch fused MoE routers, HINT8 / Q4-G64 LM-head linear projections, and zero-copy `uint64 [pages, 512]` resident PLE tables.
   - **`routes/oq4e`** (Standard BF16 Affine, based on non-INT8 Qwen4 affine checkpoints):
     - Consumes `turbonax_nax_bf16` (`Q4G64RowInvariantGemvCore`, `sigtab[65536]` exact BF16 gates/SwiGLU, dense/narrow/MoE affine loaders), `turbonax_attn` (BF16 NAX/Lane/QSA), `turbonax_qwen4`, and `groups/qwen4_model`.
     - Zero INT8 quantization, zero FWHT-256 rotation; strict row-invariant Q4-G64 GEMV for decode/verify (`M <= 16`) and in-checkpoint Lightning MTP / DFlash2.
   - **Fail-Closed Route Resolution (`src/route.zig`):**
     - `route: auto` selects `hint8` or `oq4e` from `config.json`.
     - Pinning `route: hint8` on an `oq4e` checkpoint (or vice versa) refuses loudly at `open()` before allocating GPU memory.

3. **Single-CommandBuffer Execution & Telemetry Invariants**
   - Every forward step (`prefill`, `decode_batch`, `tree_verify`) encodes into ONE active Quicksilver `CommandBuffer` (`command_buffers == 1`, `host_sync_drains == 0`) — never issuing mid-layer `commitAndWait()` drains or hot-path weight copies.
   - Native weight layouts (`row_major` `[N, K]` and `col_major_transposed` `[K, N]`), full scale/bias shapes, strict F32 router logits, and PLE `uint64 [pages, 512]` index limits are validated fail-closed before dispatch (`src/routes/weights.zig`, `src/shared/checkpoint_loader.zig`).
   - `CallTelemetry` (`src/shared/call_telemetry.zig`) records atomic per-op hot-path call counts and verifies fail-closed minimum floors (`src/routes/forward_plan.zig`) so no kernel swap can silently bypass.

4. **Unified Speculative Tree & PLE Rewind**
   - `SpecTree` (`src/shared/spec_tree.zig`) represents both branching DFlash2 verify trees and linear Lightning MTP / ParallelDraft chains (branching factor 1) under one topological tree contract.
   - `PleHistoryTracker` (`src/shared/ple_storage.zig`) snapshots and restores exact EOS-cut n-gram windows across partial-accept verify rewinds, and resolves `auto` PLE residency (`mmap` when checkpoint > 70% physical RAM, else `resident`).

5. **Schema-2 Serving Recipes (`recipes/metal/`)**

```
recipes/metal/default.yaml                  (Apple Silicon base: context=16384, route=auto)
 └── recipes/metal/apple10.yaml             (extends: default — M5 Metal 4 NAX: context=32768)
      ├── recipes/metal/apple10-m5-ultra-512.yaml
      ├── recipes/metal/apple10@hint8.yaml  (pins route: hint8)
      └── recipes/metal/apple10@oq4e.yaml   (pins route: oq4e)
```

## Directory Layout

```
qwen4/
├── quickpack.yaml                     # Package manifest & qpk dependencies (zero vendoring)
├── build.zig                          # Builds libqwen4.dylib + 100% host/audit/ABI test suites
├── recipes/metal/*.yaml               # Schema-2 serving recipes & route-pin variants
├── groups/qwen4_model/                # Qwen4-only composable KGDAG cores (16 graphs)
│   ├── quickpack.yaml
│   ├── backends.tsv
│   └── kernels/
│       ├── ple_gather.qkh.hpp
│       ├── dflash2_dyn_conv.qkh.hpp
│       ├── dflash2_target_tap.qkh.hpp
│       ├── moe_route_sort.qkh.hpp
│       └── gdn_prep.qkh.hpp
├── src/
│   ├── config.zig                     # Dual-pack config.json parser
│   ├── route.zig                      # Fail-closed route resolver (auto / hint8 / oq4e)
│   ├── engine.zig                     # Engine lifecycle, slot pool & memory budget enforcement
│   ├── metal_executor.zig             # Single-CB live Metal 4.0 executor & per-slot state
│   ├── vtable.zig                     # Exported C-ABI QsModelVtable (`qs_model_vtable_v1`)
│   ├── kv_cache.zig                   # Exact per-slot KV / GDN / QSA byte accounting
│   ├── routes/
│   │   ├── hint8/plan.zig             # HINT8 / HINT4L composable KGDAG layer bindings
│   │   ├── oq4e/plan.zig              # BF16 affine composable KGDAG layer bindings
│   │   ├── weights.zig                # Native layout, Q4/HINT8/HINT4L, F32-router, PLE validators
│   │   ├── forward_plan.zig           # Single-CB step planner, F32 scratch sizer, telemetry floors
│   │   ├── forward_dataflow.zig       # Real tensor-to-tensor single-CB forward pass (hint8 & oq4e)
│   │   ├── gpu_step.zig               # Low-level single-CB KGDAG step runner
│   │   ├── types.zig
│   │   └── root.zig
│   └── shared/
│       ├── checkpoint_loader.zig      # Multi-shard SafeTensors indexer & route validator
│       ├── model_weights.zig          # Zero-MLX SafeTensors loader (+1 delta norm, inv_hc, sigtab)
│       ├── linear_dispatch.zig        # Unified single-encoder BF16 / HINT8 / Q4-G64 linear dispatch
│       ├── qwen4_math_ref.zig         # Independent pure-Zig f64 mathematical reference oracle
│       ├── safetensors_manifest.zig   # Binary SafeTensors header parser
│       ├── ple_hash.zig               # Prime-vocab SplitMix64 NgramHash + EOS cut
│       ├── ple_storage.zig            # 70% RAM auto residency + speculative history rewind
│       ├── spec_tree.zig              # Unified MTP chain & DFlash2 tree + greedy verify
│       ├── qsa_geom.zig               # QSA pooled-K / top-K block geometry
│       ├── rope.zig                   # Partial RoPE inverse-frequency math
│       ├── suppress.zig               # Token suppression mask
│       └── call_telemetry.zig         # Atomic per-op call counters & fail-closed min-call gate
└── tests/                             # 100% coverage unit, audit, recipe, ABI & loader tests
```
