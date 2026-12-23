# `quicksilver-ai/qwen4` — Reference QuickPack (`qpk`) Runner Architecture

This repository is the canonical reference implementation for standalone Quicksilver `qpk` model runner repositories.

## Design Principles

1. **Zero MLX, Zero Vendoring**
   - `libqwen4.dylib` exports `qs_engine_v1` (direct `qsrv --engine qwen4` ABI) and `qs_model_vtable_v1` with zero `libmlx` / `libmlxc` symbols.
   - All shared runtime libraries (`quicksilver`, `quickdraft`, `quickgroup_fusion`) and generic composable NAX/FWHT/attention/GDN/HC/QSA kernel groups (`davidtai/turbonax`) are consumed via pinned package dependencies (`quickpack.yaml` + `build.zig.zon`).
   - Model-specific kernels live strictly in `groups/qwen4_model/kernels/*.qkh.hpp` as 100% composable `quickgroup_fusion` cores (`PleGatherCore`, `PleGateSigCore`, `Dflash2DynConvCore`, `Dflash2DynConvRmsNormCore`, `Dflash2TargetTapCore`, `MoeRouteSortCore`, `GdnConvQkNormCore`, `GdnDecayBetaCore`, `QkviSplitCore`, `Hint4lUnpackG16U64Core`, `GpuPrefaultPagesCore`), linted by LLVM Metal 4.0 AIR checks (`qwen4-air-check`: 0 stack allocas, 0 outlined helpers) and the anti-stub-hook audit (`tests/model_kernel_audit_test.zig`).

2. **Build-Time Single-Source AOT `.metallib` (`rt_jit == 0`)**
   - `src/shared/served_capture.zig` is the single source of truth for both build-time `.metallib` generation (`tools/qwen4_aot_metallib.zig`) and load-time pipeline pre-creation (`MetalExecutor.init`).
   - It drives the real `forward_dataflow`, `drafter_mtp`, and `commitSpeculativeRound` paths across every served regime (`routes/hint8` & `routes/oq4e`, decode/verify/prefill, dense SDPA & sparse QSA, PLE formats) over a zero-GPU demand-paged mock backend.
   - Every served shader compiles at build time into ONE `qwen4_served.metallib`; any unexpected runtime MSL JIT compile fails tests and logs the exact kernel name.

3. **Two First-Class Execution Routes (`routes/hint8` & `routes/oq4e`)**
   - **`routes/hint8`** (Fast 8-bit INT8 NAX + HINT4L-G16 MoE):
     - Consumes `turbonax_nax_int8`, `turbonax_dense_int8`, `turbonax_qsa`, `turbonax_gdn`, `turbonax_hc`, `turbonax_quant`, and `groups/qwen4_model`.
     - Single B+ transient-unpack memory path (~34.9 GiB peak on 35B-A3B, zero +30.7 GiB cached INT8 copy): decode (`M <= 3`) reads packed 4-bit HINT4L directly via fused `#54/#55` inline-shared kernels; large prefill (`M >= 512`) overlaps transient unpack into reusable `BufferPlan` scratch.
   - **`routes/oq4e`** (Standard BF16 Affine, based on non-INT8 Qwen4 affine checkpoints):
     - Consumes `turbonax` BF16 NAX (`Q4G64RowInvariantGemvCore`, `sigtab[65536]` exact BF16 gates/SwiGLU, dense/narrow/MoE affine loaders), BF16 attention/QSA, GDN, HC, and `groups/qwen4_model`.
     - Zero INT8 quantization, zero FWHT-256 rotation; in-place F16→BF16 coercion on weights, norms, and Q4-G64 scales/biases; supports `quickdraft` MTP speculative decoding on the same shared interface.
   - **Fail-Closed Route Resolution (`src/route.zig`):**
     - `route: auto` selects `hint8` or `oq4e` from `config.json`.
     - Pinning `route: hint8` on an `oq4e` checkpoint (or vice versa) refuses loudly at `open()` before allocating GPU memory.

4. **Single-CommandBuffer Execution, `BufferPlan`, & Cold-Start Prefault**
   - Every forward step (`prefill`, `decode_batch`, `tree_verify`) and atomic speculative commit encodes into ONE active Quicksilver `CommandBuffer` (`cmd_bufs == 1`, `drains == 0`).
   - `StepScratchPlan` (`BufferPlan`, `src/routes/forward_dataflow.zig`) overlays strictly sequential phases (`PHASE_PERSISTENT` + overlaid `PHASE_PLE`, `PHASE_HC`, `PHASE_ATTN`, `PHASE_MOE`), verified in lockstep with real allocations.
   - All-arena GPU page-table prefault (`qwen4_gpu_prefault_pages_u32` + scratch/KV zeroing at end of `MetalExecutor.init`) flushes `MTLResidencySet` and eliminates first-request GPU page-fault latency (`~+18 ms` cold-warm delta).
   - `quickweights` (`src/shared/quickweights.zig`) enforces comptime-typed layouts and single-owner arena planning (`planWeightsArenaBytes` in lockstep with `loadModelWeights`).

5. **Drafter-Agnostic `2..8`-Row Speculative Decoding on `quickdraft`**
   - `src/shared/spec_decode.zig` (`QuickDraftSession`) delegates all speculative tree construction, slot lifecycle, verification, EOS/budget capping, and acceptance tracking directly to `quicksilver`'s `quickdraft` package (`BatchDraftPool`, `MtpController`, `DFlash2Controller`, `TreeDraft`, `verifyGreedyWithOptions`, `AcceptanceTracker`).
   - `draftStep` and `verifyLinearChain` (`2..8` rows) are **strictly read-only** on all live GPU slot state (GDN, Full-Attention KV/QSA, PLE, and drafter state).
   - **ONE single-owner `commitSpeculativeRound(slot, accepted, verified_tokens)`** moves all 4 GPU subsystems forward atomically in ONE CommandBuffer (GDN zero-cost ping-pong flip on full accept or `encodeDecodeReplay` on partial accept; Full-Attn KV append + shared `encodeQsaAppendRawKeys`; PLE rolling conv slice; active drafter commit reusing `draft_k0/v0/kraw0`) — zero per-subsystem rollback/rewind paths and zero depth-2 assumptions.

6. **Schema-2 Serving Recipes (`recipes/metal/`)**

```
recipes/metal/default.yaml                  (Apple Silicon base: context=16384, route=auto)
 └── recipes/metal/apple10.yaml             (extends: default — M5 Metal 4 NAX: context=32768)
      ├── recipes/metal/apple10-m5-ultra-512.yaml  (prefill_chunk: 18432)
      ├── recipes/metal/apple10@hint8.yaml         (pins route: hint8)
      └── recipes/metal/apple10@oq4e.yaml          (pins route: oq4e)
```

## Directory Layout

```
qwen4/
├── quickpack.yaml                     # Package manifest & qpk entrypoints (`qs_engine_v1`)
├── build.zig                          # Builds libqwen4.dylib, AOT .metallib, AIR lint, host & GPU tests
├── recipes/metal/*.yaml               # Schema-2 serving recipes & fail-closed route-pin variants
├── tools/
│   ├── qwen4_fusion_gen.zig           # Build-time KGDAG -> Metal 4.0 shader generator
│   ├── qwen4_aot_metallib.zig         # Single-source build-time AOT qwen4_served.metallib builder
│   └── qwen4_air_check.zig            # LLVM Metal 4.0 AIR linter (0 allocas, 0 outlined helpers)
├── groups/qwen4_model/                # Qwen4-only composable KGDAG cores
│   ├── quickpack.yaml
│   ├── backends.tsv
│   └── kernels/*.qkh.hpp
├── src/
│   ├── config.zig                     # Dual-pack config.json parser
│   ├── route.zig                      # Fail-closed route resolver (auto / hint8 / oq4e)
│   ├── engine.zig                     # Engine lifecycle, slot pool & memory budget enforcement
│   ├── engine_entry.zig               # Exported `qs_engine_v1` own-thread runtime + quickdraft loop
│   ├── metal_executor.zig             # Single-CB live Metal 4.0 executor, prefault & atomic 4-subsystem commit
│   ├── vtable.zig                     # Exported C-ABI QsModelVtable (`qs_model_vtable_v1`)
│   ├── kv_cache.zig                   # Exact per-slot KV / GDN / QSA byte accounting
│   ├── routes/
│   │   ├── hint8/plan.zig             # HINT8 / HINT4L composable KGDAG layer bindings
│   │   ├── oq4e/plan.zig              # BF16 affine composable KGDAG layer bindings
│   │   ├── weights.zig                # Native layout, Q4/HINT8/HINT4L, F32-router, PLE validators
│   │   ├── forward_plan.zig           # Single-CB step planner & telemetry floors
│   │   ├── forward_dataflow.zig       # BufferPlan + real single-CB forward pass (hint8 & oq4e + read-only verify)
│   │   └── gpu_step.zig               # Low-level single-CB KGDAG step runner
│   └── shared/
│       ├── checkpoint_loader.zig      # Multi-shard SafeTensors indexer & route validator
│       ├── model_weights.zig          # Zero-MLX SafeTensors loader (trunk + MTP, +1 delta norm, inv_hc, sigtab)
│       ├── quickweights.zig           # Comptime-typed weight/state layout contracts
│       ├── served_capture.zig         # Single-source AOT .metallib capture & load-time PSO warmer
│       ├── spec_decode.zig            # `quickdraft`-backed QuickDraftSession + verify capture state
│       ├── drafter_mtp.zig            # In-checkpoint MTP drafter + shared QSA raw-key commit
│       ├── linear_dispatch.zig        # Unified single-encoder BF16 / HINT8 / Q4-G64 linear dispatch
│       ├── qwen4_math_ref.zig         # Independent pure-Zig f64 mathematical reference oracle
│       ├── safetensors_manifest.zig   # Binary SafeTensors header parser
│       ├── ple_hash.zig               # Prime-vocab SplitMix64 NgramHash + EOS cut
│       └── ple_storage.zig            # PLE table storage & rolling history
└── tests/                             # Host unit, ABI, recipe, audit, and live Apple10 GPU parity suites
```
