# `quicksilver-ai/qwen4` — Reference QuickPack (`qpk`) Model Runner

Canonical reference implementation of a standalone Quicksilver `qpk` model runner repository for **Qwen4 (`qwen4_moe`, `qwen4_moe_text`, `qwen4_dense`)** on Apple Silicon Metal 4 (NAX).

## Package Ownership & Zero-Vendoring Architecture

- **Zero MLX:** `libqwen4.dylib` exports `qs_engine_plugin_init_v2` (direct `qsrv` copy-out ABI v2) and `qs_model_vtable_v3` with zero `libmlx` / `libmlxc` symbols.
- **Zero Vendoring:** Quicksilver runtime (`quicksilver`, `quickdraft`, `quickgroup_fusion`) and TurboNAX v2 composable NAX/FWHT/attention/GDN/HC/QSA/DFlash2 cores (`davidtai/turbonax`) are consumed via pinned dependencies (`quickpack.yaml` + `build.zig.zon`).
- **Build-Time AOT `.metallib` (`rt_jit == 0`):** Every served KGDAG variant is static and build-time AOT-compiled into ONE `qwen4_served.metallib` from a single capture source (`src/shared/served_capture.zig`); all GPU arenas are prefaulted at load (`qwen4_gpu_prefault_pages_u32`).
- **Two Clean First-Class Execution Routes (Fail-Closed Route-Pack Matching):**
  - **`routes/hint8` (INT8 NAX + HINT4L-G16 MoE):** Hadamard-rotated HINT8 trunk + B+ transient-unpack 4-bit HINT4L MoE (~35.9–36.3 GiB peak memory budget on 35B-A3B, zero permanently unpacked experts / zero +30.7 GiB cached INT8 copy) + INT8/BF16 QSA + GDN WY prefill & 1-dispatch decode/verify + PLE (`uint64 [pages, 512]`).
  - **`routes/oq4e` (BF16 / oQ4e Affine):** Non-INT8 MLX affine (`q4_g64`/BF16, automatic in-place F16→BF16 coercion) checkpoints with **zero INT8 calls** and zero FWHT-256 + row-invariant Q4-G64 GEMV + composable `PleDecodeQ4G32Store` (`groups/qwen4_model/kernels/ple_gather.qkh.hpp`) streaming sharded Q4-G32/G64 PLE + BF16 attention/QSA/GDN/HC.
  - `src/route.zig` enforces fail-closed route-pack matching: pinning `--variant hint8` on an `oQ4e` pack (or `--variant oq4e` on a `HINT8`/`HINT4L` pack) refuses cleanly at `open()` before allocating GPU memory.

## Unified `quickdraft` Speculative Drafting & Branching-Tree Verification

Both in-checkpoint **MTP** (`MtpController`, depth `1..7`) and block-parallel **DFlash2** (`DFlash2Controller`, `candidate_selector` + `buildBestFirstTreeEv`, branching trees `W=3..8` mirroring the `mlx-serve` reference implementation) share ONE unified speculative pipeline:

- **Tree & Session Layer:** `SpecTree` (`src/shared/spec_tree.zig`) unifies linear MTP chains (`parent[i] = i - 1`) and arbitrary DFlash2 branching trees (`anc_masks`, `[6 * TL]` GDN tree table); `QuickDraftSession` (`src/shared/spec_decode.zig`) delegates round lifecycle, greedy verification, EOS/budget capping, and acceptance tracking to `quickdraft` (`BatchDraftPool`, `MtpController`, `DFlash2Controller`, `TreeDraft`, `verifyGreedyWithOptions`, `AcceptanceTracker`).
- **Read-Only Tree Verify Kernels:**
  - `PleTreeConvAddCore` (`groups/qwen4_model/kernels/ple_tree_conv_add.qkh.hpp`) — composable 0-alloca branching-tree PLE dilated conv + SiLU + residual add.
  - `turbonax_gdn.encodeVerify1DispTree` — 1-dispatch branching-tree GDN verify + replay prework.
  - `turbonax_qsa.encodeTreeDecSoloMultiq` (`tree_mode=true` with `anc_masks`) for sparse QSA + `qs.ops.sdpaMlxBf16Masked(.full_nax_stock)` for dense masked tree SDPA.
- **Single-CB 4-Subsystem Atomic Path-Gather Commit:** `draftStep` and `verifyStep` are strictly read-only on live slot state; ONE `commitSpeculativeRound` commits **GDN + Full-Attn KV/QSA + PLE + Drafter** atomically along any accepted tree path inside ONE CommandBuffer with zero per-subsystem rewind.

## Purely Declarative Schema-2 Serving Recipes (`recipes/metal/`)

Recipes are purely declarative serving manifests (`target:` predicates + `serve:` / `serve.engine_options`, verified via `quickdevice.recipes.loadRecipes` + `seal` + `selectChain` in `tests/recipe_contract_test.zig`). **Recipes NEVER overwrite KGDAGs** — every KGDAG variant is static and build-time AOT-compiled into `qwen4_served.metallib` (`rt_jit == 0`).

`qsrv` auto-discovers `<engine_pkg>/recipes/metal/*.yaml` when invoked with `--engine qwen4`:

```
recipes/metal/default.yaml                      (Apple Silicon base: context=16384, max_concurrent=1; route=auto)
 └── recipes/metal/apple10.yaml                 (extends: default — M5 Metal 4 NAX: context=32768)
      ├── recipes/metal/apple10-m5-ultra-512.yaml         (extends: apple10 — M5 Ultra 512 GiB, prefill_chunk: 18432)
      ├── recipes/metal/apple10@hint8.yaml                (extends: apple10 — --variant hint8, pins route: hint8)
      │    └── recipes/metal/apple10-m5-ultra-512@hint8.yaml (extends: apple10@hint8 — M5 Ultra 512: prefill_chunk=18432 + route=hint8)
      └── recipes/metal/apple10@oq4e.yaml                 (extends: apple10 — --variant oq4e, pins route: oq4e)
           └── recipes/metal/apple10-m5-ultra-512@oq4e.yaml  (extends: apple10@oq4e — M5 Ultra 512: prefill_chunk=18432 + route=oq4e)
```

### Engine Options (`serve.engine_options` / `--engine-options`)

- `route` (`"auto"` | `"hint8"` | `"oq4e"`, default `"auto"`): selects or pins the execution route; refuses mismatched packs fail-closed.
- `prefill_chunk` (integer `>= 1`, default `512`): maximum tokens processed per prefill chunk. Values larger than the active `context` are clamped to `context`. `BufferPlan` sizes the scratch arena from `(context, prefill_chunk)` at load and refuses fail-closed if the memory budget is insufficient.
- `prefill_router` (`"bf16"` | `"int8"`, default `"bf16"`): expert selection scores while reading the prompt. `int8` is faster with several requests; `bf16` is closer to the unquantized model. Applies to HINT8 and HINT4L packs; other packs start normally and always use `bf16`. The startup line shows the scores in use (`router=...`).
- `ple_mode` (`"auto"` | `"resident"` | `"cached"`, default `"auto"`): where the per-layer embedding (PLE) table lives. `resident` loads all of it into GPU memory; `cached` leaves it on disk and reads the rows that a prompt needs, which uses less memory but reads long prompts more slowly. `auto` is `resident` if the whole load plan with the table fits the memory budget, otherwise `cached`; without a budget it uses the device's memory limit. The log line `qwen4[ple]` shows the mode and the reason. The `rdna_gguf` route always loads the table and refuses `cached`.
- `ple_cache_mb` (integer `>= 0`, default `256`): most memory, in MiB, for PLE rows kept in `cached` mode. `0` keeps none.

## Diagnostics, AIR Verification & Safety

- **Slow-Fallback Guard (`src/shared/fallback_guard.zig`):** `MLX_SERVE_QWEN4_FALLBACK_DEBUG=warn|strict|off` (default `warn`). Zero overhead on fast paths; on real-model (`H >= 2048`) slow/generic fallback paths, `warn` logs `qwen4[SLOW_FALLBACK]` once per site and `strict` fails closed with `error.SlowFallbackRefused`.
- **Zero-Overhead Kernel Dispatch Hook (`groups/qwen4_model/src/kernel_hook.zig`):** Compile-time gated via `-Dkernel-debug-hook` (default `false` in `ReleaseFast` → 0 instructions, 0 branches, 0 runtime overhead; when enabled, supports custom test callbacks or `MLX_SERVE_QWEN4_KERNEL_LOG=1|fallback`).
- **Metal 4.0 LLVM AIR Audit (`tools/qwen4_air_check.zig`):** All **33** `qwen4_model` KGDAG shaders compile to Metal 4.0 LLVM AIR with **0 stack allocas** and **0 outlined helpers**, paired with the anti-stub-hook audit (`tests/model_kernel_audit_test.zig`).

## Usage

From a local checkout (built with `zig build -Doptimize=ReleaseFast install`):

```bash
zig build -Doptimize=ReleaseFast install
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib --variant hint8
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib --variant oq4e
qsrv --engine ./zig-out/lib/libqwen4.dylib --variant hint8 --model /path/to/Qwen4-35B-A3B-HINT4L
qsrv --engine ./zig-out/lib/libqwen4.dylib --variant oq4e  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp
```

Enable DFlash2 branching-tree drafting or in-checkpoint MTP drafting (supported on `routes/hint8` verify-ready packs; on formats that cannot verify such as `routes/oq4e`, a valid `draft_model` folder opens cleanly without DFlash2 and reports the reason in the startup line, while broken or unreadable draft folders still refuse naming the path). Relative `draft_model` paths are resolved lexically against `model_dir` (through a symlinked model directory, `../` refers to the sibling beside the symlink, not its target):

```bash
qsrv --engine ./zig-out/lib/libqwen4.dylib --variant hint8 \
  --model /path/to/Qwen4-35B-A3B-HINT4L \
  --engine-options '{"draft_model":"/path/to/Qwen4-35B-A3B-Dflash2"}'

MLX_SERVE_QWEN4_MTP_DEPTH=2 \
  qsrv --engine ./zig-out/lib/libqwen4.dylib --variant hint8 --model /path/to/Qwen4-35B-A3B-HINT4L
```

When installed into a QuickPack (`qpk`) project store (`qpk install --frozen && qpk verify`), `--engine qwen4` resolves the installed dylib and its bundled `recipes/metal/` directory:

```bash
qpk install --frozen && qpk verify
qsrv recipe show --engine qwen4
qsrv --engine qwen4 --model /path/to/Qwen4-35B-A3B-HINT4L
```
