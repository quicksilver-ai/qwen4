# `quicksilver-ai/qwen4` — Reference QuickPack (`qpk`) Runner Architecture

This repository is the canonical reference implementation for standalone Quicksilver `qpk` model runner repositories.

## Design Principles

1. **Zero MLX, Zero Vendoring**
   - `libqwen4.dylib` exports `qs_engine_plugin_init_v2` (direct `qsrv --engine qwen4` copy-out ABI v2) and `qs_model_vtable_v3` with zero `libmlx` / `libmlxc` symbols.
   - All shared runtime libraries (`quicksilver`, `quickdraft`, `quickgroup_fusion`) and generic composable NAX/FWHT/attention/GDN/HC/QSA/DFlash2 kernel groups (`davidtai/turbonax`) come as single packages: `quickpack.yaml` names them, and `quickpack.lock` has their exact versions.
   - Model-specific kernels live strictly in `groups/qwen4_model/kernels/*.qkh.hpp` as 100% composable `quickgroup_fusion` cores (`PleGatherCore` with `PleDecodeQ4G32Store`, `PleGateSigCore`, `PleTreeConvAddCore`, `Dflash2DynConvCore`, `Dflash2DynConvRmsNormCore`, `Dflash2TargetTapCore`, `MoeRouteSortCore`, `GdnConvQkNormCore`, `GdnDecayBetaCore`, `QkviSplitCore`, `Hint4lUnpackG16U64Core`, `Hint8MoeDecode`, `Q4G64MoeDecode`, `QuantBf16ToQ4G64`, `ArgmaxFiniteF32`, `GpuPrefaultPagesCore`).
   - All generated `qwen4_model` Metal 4.0 KGDAG shaders are audited via LLVM Metal 4.0 AIR checks (`tools/qwen4_air_check.zig`: **0 stack allocas, 0 outlined helpers**) and the anti-stub-hook audit (`tests/model_kernel_audit_test.zig`).

2. **Build-Time Single-Source AOT `.metallib` (`rt_jit == 0`)**
   - `src/shared/served_capture.zig` is the single source of truth for both build-time `.metallib` generation (`tools/qwen4_aot_metallib.zig`) and load-time pipeline pre-creation (`MetalExecutor.init`).
   - It drives the real `forward_dataflow`, `drafter_mtp`, `drafter_dflash2`, and `commitSpeculativeRound` paths across every served regime (`routes/hint8` & `routes/oq4e`, decode, linear/branching-tree verify `W=2..8`, prefill, dense masked SDPA & sparse QSA, all PLE formats) over a zero-GPU demand-paged mock backend.
   - Every served KGDAG variant is static and compiles at build time into ONE `qwen4_served.metallib`; any unexpected runtime MSL JIT compile fails tests and logs the exact kernel name.

3. **Two First-Class Execution Routes (`routes/hint8` & `routes/oq4e`)**
   - **`routes/hint8`** (Fast 8-bit INT8 NAX + HINT4L-G16 or HINT4v2 MoE):
     - Packs: HINT8, HINT4L (`expert_format` `hint4l-g16`) and the six P4 packs of the HINT family: HINT8-E4-P4, HINT8-E5-P4 and HINT8-E6-P4 (`trunk_format` `hint8`), HINT6-E4-P4, HINT5-E3-P4 and HINT4-E2-P4 (`trunk_format` `hint6v2-g16-m8`, `hint5v2-g16-m8`, `hint4v2-g16-m8`). `src/config.zig` refuses every other `expert_format` and `trunk_format` (`EXPERT_FORMATS`, `TRUNK_FORMATS`); `tests/hint_family_open_test.zig` checks that every pair either opens or is refused by the name of a format. The P4 packs read the shared PLE table that `config.json` names in `ple_ngram_table.dir` (`Qwen4-35B-A3B-NGRAM-HINT4`), inside and then beside the model folder (`src/shared/pack_fs.zig`), and check `ple_ngram_table.sha256` against the table's `ple_ngram_table.json`.
     - Consumes `turbonax_nax_int8`, `turbonax_dense_int8`, `turbonax_qsa`, `turbonax_gdn`, `turbonax_hc`, `turbonax_quant`, `turbonax_dflash2`, and `groups/qwen4_model`.
     - Single B+ transient-unpack memory path (~35.9–36.3 GiB peak memory budget on 35B-A3B, zero permanently unpacked experts / zero +30.7 GiB cached INT8 copy): decode (`M <= 3`) reads packed 4-bit HINT4L directly via fused inline-shared kernels; medium/large prefill overlaps transient unpack into reusable `BufferPlan` scratch.
   - **`routes/oq4e`** (Standard BF16 / oQ4e Affine):
     - Consumes `turbonax` BF16 NAX (`Q4G64RowInvariantGemvCore`, `sigtab[65536]` exact BF16 gates/SwiGLU, dense/narrow/MoE affine loaders), BF16 attention/QSA, GDN, HC, and `groups/qwen4_model`.
     - INT8 only in the sparse attention of prompt steps, once the context passes 2,051 tokens; decode scores the blocks in BF16 up to the largest context (1,048,576 tokens); zero FWHT-256 rotation; F16 weights and norms are rounded to BF16 in place, F16 scales or biases are refused, also in a drafter or PLE folder (a Q4-G64 embedding reads them exactly); composable `PleDecodeQ4G32Store` (`groups/qwen4_model/kernels/ple_gather.qkh.hpp`) paired with streaming sharded Q4-G32/G64 PLE loading (`src/shared/model_weights.zig`); supports `quickdraft` speculative decoding on the same shared interface.
   - **Fail-Closed Route-Pack Matching (`src/route.zig`):**
     - `route: auto` selects `hint8` or `oq4e` from `config.json`.
     - Pinning `route: hint8` (`--variant hint8`) on an `oQ4e` checkpoint (or `route: oq4e` / `--variant oq4e` on a `HINT8`/`HINT4L` checkpoint) refuses loudly (`error.RoutePackMismatch`) at `open()` before allocating GPU memory.

4. **Single-CommandBuffer Execution, `BufferPlan`, & Cold-Start Prefault**
   - Every forward step (`prefill`, `decode_batch`, `tree_verify`) and atomic speculative commit encodes into ONE active Quicksilver `CommandBuffer` (`cmd_bufs == 1`, `drains == 0`).
   - `StepScratchPlan` (`BufferPlan`, `src/routes/forward_dataflow.zig`) overlays strictly sequential phases (`PHASE_PERSISTENT` + overlaid `PHASE_PLE`, `PHASE_HC`, `PHASE_ATTN`, `PHASE_MOE`), verified in lockstep with real allocations.
   - All-arena GPU page-table prefault (`qwen4_gpu_prefault_pages_u32` + scratch/KV zeroing at end of `MetalExecutor.init`) flushes `MTLResidencySet` and eliminates first-request GPU page-fault latency.
   - `quickweights` (`src/shared/quickweights.zig`) enforces comptime-typed layouts and single-owner arena planning (`planWeightsArenaBytes` in lockstep with `loadModelWeights`).
   - The memory plan (`src/memory_plan.zig`) does not count the memory of single requests, because it is small. Each running or waiting request holds a prompt shorter than the context (4 bytes per token, so one running and 16 waiting requests need at most 17 MiB at 262,144 tokens) and at most 1,024 `eos` tokens. The engine has no fixed limit for waiting requests; `--max-connections` of `qsrv` bounds them. There is also one sampler buffer of 16 bytes per vocabulary token (4 MB). In one measurement on an M5 Ultra the process needed about 0.5 GiB more than the plan: after one request with a 16K-token prompt, HINT4L with DFlash2 had a footprint of 36.4 GiB (35.87 planned) and oQ4e with MTP 35.8 GiB (35.29 planned). The peak while the model opened was not higher. The GPU memory mapped in the process was the planned size. The rest was 240 to 272 MiB (tool `footprint`) of GPU memory that is not mapped in the process, about 200 MiB of `malloc` memory of the whole server, half of it free, and page tables, stacks and other small parts.

5. **Unified `quickdraft` Speculative Drafting & Branching-Tree Verification (MTP + DFlash2)**
   - **Single Tree Representation (`src/shared/spec_tree.zig`):** `SpecTree` represents both in-checkpoint MTP linear chains (`parent[i] = i - 1`, depth `1..7`) and DFlash2 branching trees (`W=3..8`, arbitrary topological parent array, per-node `anc_masks` bitmask, and `[6 * TL]` i32 packed table `fillGdnTreeTable` matching `gdn_step_split4_core.qkh.hpp` bit-for-bit).
   - **Unified Session Coordinator (`src/shared/spec_decode.zig`):** `QuickDraftSession` delegates all tree construction, slot round lifecycle, verification, EOS/budget capping, and acceptance tracking directly to `quicksilver`'s `quickdraft` package (`BatchDraftPool`, `MtpController`, `DFlash2Controller`, `TreeDraft`, `verifyGreedyWithOptions`, `AcceptanceTracker`).
   - **Two Drafters Behind One Interface:**
     - **MTP (`src/shared/drafter_mtp.zig`, `MtpController`):** In-checkpoint Lightning MTP drafter supporting depth `1..7`.
     - **DFlash2 (`src/shared/drafter_dflash2.zig`, `DFlash2Controller`):** Zero-MLX 5-layer sliding-window GQA block-parallel drafter (`turbonax_dflash2` `DynConv`, `KvNormRope`, `QkvNormRope`, `AttnPartSp`/`AttnPart` + `AttnMerge`, `Swiglu`), optional load-time Q4-G64 heavy-projection quantization (`MLX_SERVE_QWEN4_DFLASH2_BITS=4`, keeping `dyn_conv.kernel_projection` and `candidate_selector.hidden_projection` in BF16), plus `candidate_selector` + `buildBestFirstTreeEv` branching-tree construction (`W=3..8`) mirroring the `mlx-serve` reference implementation.
   - **Strictly Read-Only Branching-Tree Verify:**
     - `draftStep` and the verify steps (`verifyLinearChain`, `verifySpeculativeTree`; `W=2..8`) never mutate live GPU slot state.
     - **PLE:** Composable 0-alloca `PleTreeConvAddCore` (`groups/qwen4_model/kernels/ple_tree_conv_add.qkh.hpp`: `PleTreeConvTapDotLoader` → `PleTreeConvAddCore` → `PleTreeConvResidualStore`).
     - **GDN:** `turbonax_gdn.encodeStepSplit4VerifyTree2Disp` (unified split-4 branching-tree verify + per-layer replay prework `pk`, `pv`, `pg`, `conv_in`).
     - **Full Attention / QSA:** `turbonax_qsa.encodeDecodePartsTree` (ancestor bitmasks `ancb`, split plan `QsaDecodeTreeSplitPlan`) for sparse QSA. Dense masked tree SDPA uses `fc_dispatch.encodeQsaDenseSdpaUnified` (`tree_mask`) or `qwen4_model.dispatch.encodeDenseSdpaTreeD256` (`anc_masks`), as `QsaServingPolicy` selects (`src/routes/forward_dataflow.zig`).
   - **Single-CB 4-Subsystem Atomic Path-Gather Commit:**
     - ONE single-owner `commitSpeculativeRound` advances **GDN + Full-Attn KV/QSA + PLE + Drafter** atomically along any accepted tree path inside ONE CommandBuffer:
       1. **GDN:** Zero-cost ping-pong flip on full-accept linear chains or `encodeDecodeReplay` path-gather along accepted tree nodes.
       2. **Full-Attn KV/QSA:** Path-gather KV append + shared `encodeQsaAppendRawKeys`.
       3. **PLE:** Rolling conv-state path-gather slice from `ple_conv_cat`.
       4. **Drafter:** Atomic MTP or DFlash2 KV-ring context commit along accepted path.
     - Zero per-subsystem rollback/rewind paths and zero depth-2 assumptions.

6. **Purely Declarative Schema-2 Serving Recipes (`recipes/metal/`)**
   - Recipes are strictly declarative YAML serving manifests (`schema: 2`, `target:` hardware predicates, `serve:` / `serve.engine_options`) validated against real `quickdevice.recipes.loadRecipes` + `seal` + `selectChain` (`tests/recipe_contract_test.zig`).
   - Recipes **never overwrite KGDAGs** (`math_order`, shader overrides, and `min_*`/`max_*` predicates are explicitly forbidden and mutant-tested). Every KGDAG variant is static and build-time AOT-compiled into `qwen4_served.metallib` (`rt_jit == 0`).

```
recipes/metal/default.yaml                  (Apple Silicon base: context=0 (automatic), route: auto)
 ├── recipes/metal/apple10.yaml             (extends: default — M5 Metal 4 NAX: context=0 (automatic), hint8 group options)
 │    ├── recipes/metal/apple10-m5-ultra-512.yaml         (prefill_chunk: 18432)
 │    └── recipes/metal/apple10@hint8.yaml                (pins route: hint8)
 │         └── recipes/metal/apple10-m5-ultra-512@hint8.yaml (prefill_chunk: 18432 + route: hint8)
 └── recipes/metal/apple10@oq4e.yaml        (extends: default — pins route: oq4e; zero hint8 options)
      └── recipes/metal/apple10-m5-ultra-512@oq4e.yaml    (prefill_chunk: 18432 + route: oq4e)
```

7. **Diagnostics & Runtime Safety**
   - **`MLX_SERVE_QWEN4_FALLBACK_DEBUG=warn|strict|off` (`src/shared/fallback_guard.zig`):** Zero overhead on fast paths; invoked only if real-model (`H >= 2048`) execution enters a slow/generic fallback site (`moe_m1_generic`, `moe_trunk_generic`, `gdn_scalar_fallback`, `attn_unfused_prep`, `lm_head_spec_no_q2`, `dflash2_lm_head_no_q2`, etc.). `warn` (default) emits `qwen4[SLOW_FALLBACK]` once per site; `strict` fails closed with `error.SlowFallbackRefused`.
   - **`-Dkernel-debug-hook` (`groups/qwen4_model/src/kernel_hook.zig`):** Compile-time gated per-kernel dispatch observer (`false` by default in `Release*` → `inline fn emit` compiles to zero instructions and zero branches in `ReleaseFast`; when enabled, supports custom test hooks or `MLX_SERVE_QWEN4_KERNEL_LOG=1|fallback`).

## Directory Layout

```
qwen4/
├── quickpack.yaml                     # Package manifest & qpk entrypoints (`qs_engine_plugin_init_v2`)
├── build.zig                          # Builds libqwen4.dylib, AOT .metallib, AIR lint, host & GPU tests
├── recipes/metal/*.yaml               # Purely declarative Schema-2 serving recipes & fail-closed route pins
├── tools/
│   ├── qwen4_fusion_gen.zig           # Build-time KGDAG -> Metal 4.0 shader generator
│   ├── qwen4_aot_metallib.zig         # Single-source build-time AOT qwen4_served.metallib builder
│   └── qwen4_air_check.zig            # LLVM Metal 4.0 AIR linter (all shaders: 0 allocas, 0 outlined helpers)
├── groups/qwen4_model/                # Qwen4-only composable KGDAG cores
│   ├── quickpack.yaml
│   ├── backends.tsv
│   ├── src/
│   │   ├── graphs.zig                 # Static KGDAG graph definitions
│   │   ├── dispatch.zig               # Comptime-typed op_contract dispatch wrappers
│   │   └── kernel_hook.zig            # Compile-time gated `-Dkernel-debug-hook` (0 overhead in ReleaseFast)
│   └── kernels/
│       ├── ple_gather.qkh.hpp         # `PleGatherCore` + BF16 / HINT4L / HINT4XL / `PleDecodeQ4G32Store`
│       ├── ple_gate_sig.qkh.hpp       # `PleGateSigCore`
│       ├── ple_tree_conv_add.qkh.hpp  # 0-alloca branching-tree `PleTreeConvAddCore`
│       ├── dflash2_dyn_conv.qkh.hpp   # `Dflash2DynConvCore` + `Dflash2DynConvRmsNormCore`
│       ├── dflash2_target_tap.qkh.hpp # `Dflash2TargetTapCore`
│       ├── gdn_prep.qkh.hpp           # GDN conv/QK-norm/decay-beta/stock cores
│       ├── hint4l_unpack_g16_u64.qkh.hpp
│       ├── hint8_moe_decode.qkh.hpp   # Fused HINT8/HINT4L decode MoE S1/S2
│       ├── q4_g64_moe_decode.qkh.hpp  # Fused BF16 Q4-G64 decode MoE S1/S2
│       ├── moe_route_sort.qkh.hpp     # F32/BF16 router top-k & expert sort
│       ├── qkvi_split.qkh.hpp         # Fused Q/K/V/indexer split
│       ├── quant_bf16_to_q4_g64.qkh.hpp
│       ├── argmax_finite_f32.qkh.hpp  # 2-stage finite greedy argmax
│       └── gpu_prefault_pages.qkh.hpp # All-arena GPU page-table prefault
├── src/
│   ├── config.zig                     # Dual-pack config.json parser
│   ├── route.zig                      # Fail-closed route resolver (auto / hint8 / oq4e)
│   ├── engine.zig                     # Engine lifecycle & slot pool
│   ├── memory_plan.zig                # One list of all memory: load_bytes, budget check, arena sizes, memory_stats, context length
│   ├── engine_entry.zig               # Exported `qs_engine_plugin_init_v2` own-thread runtime + quickdraft loop
│   ├── metal_executor.zig             # Single-CB live Metal 4.0 executor, prefault & atomic 4-subsystem commit
│   ├── vtable.zig                     # Exported copy-out C-ABI QsModelVtable (`qs_model_vtable_v3`)
│   ├── kv_cache.zig                   # Counts of the GDN and full-attention layers
│   ├── routes/
│   │   ├── hint8/plan.zig             # HINT8 / HINT4L composable KGDAG layer bindings
│   │   ├── oq4e/plan.zig              # BF16 affine composable KGDAG layer bindings
│   │   ├── weights.zig                # Native layout, Q4/HINT8/HINT4L, F32-router, PLE validators
│   │   ├── forward_plan.zig           # Single-CB step planner & telemetry floors
│   │   ├── forward_dataflow.zig       # BufferPlan + single-CB forward pass (hint8 & oq4e + tree verify)
│   │   └── gpu_step.zig               # Low-level single-CB KGDAG step runner
│   └── shared/
│       ├── checkpoint_loader.zig      # Multi-shard SafeTensors indexer & route validator
│       ├── model_weights.zig          # Zero-MLX SafeTensors loader (trunk + MTP + sharded Q4-G32 PLE)
│       ├── metal_weights.zig          # GPU weight upload & residency helpers
│       ├── quickweights.zig           # Comptime-typed weight/state layout contracts
│       ├── served_capture.zig         # Single-source AOT .metallib capture & load-time PSO warmer
│       ├── spec_tree.zig              # Unified `SpecTree` (linear MTP + branching DFlash2 trees)
│       ├── spec_decode.zig            # `quickdraft`-backed `QuickDraftSession` + `VerifyCaptureState`
│       ├── drafter_mtp.zig            # In-checkpoint Lightning MTP drafter + shared QSA raw-key commit
│       ├── drafter_dflash2.zig        # Zero-MLX DFlash2 drafter + `candidate_selector` + `buildBestFirstTreeEv`
│       ├── fallback_guard.zig         # `MLX_SERVE_QWEN4_FALLBACK_DEBUG=warn|strict|off`
│       ├── linear_dispatch.zig        # Unified single-encoder BF16 / HINT8 / Q4-G64 linear dispatch
│       ├── qwen4_math_ref.zig         # Independent pure-Zig f64 mathematical reference oracle
│       ├── safetensors_manifest.zig   # Binary SafeTensors header parser
│       ├── ple_hash.zig               # Prime-vocab SplitMix64 NgramHash + EOS cut
│       └── ple_storage.zig            # PLE table storage & rolling history
└── tests/                             # Host unit, ABI, Schema-2 recipe, AIR/hook audit & live Apple10 GPU suites
```
