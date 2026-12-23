# `quicksilver-ai/qwen4` — Reference QuickPack (`qpk`) Model Runner

Canonical reference implementation of a standalone Quicksilver `qpk` model runner repository for **Qwen4 (`qwen4_moe`, `qwen4_moe_text`, `qwen4_dense`)** on Apple Silicon Metal 4 (NAX).

## Package Ownership & Zero-Vendoring Architecture

- **Zero MLX:** `libqwen4.dylib` exports `qs_engine_v1` (direct `qsrv` ABI) and `qs_model_vtable_v1` with zero `libmlx` / `libmlxc` symbols.
- **Zero Vendoring:** Quicksilver runtime (`quicksilver`, `quickdraft`, `quickgroup_fusion`) and TurboNAX v2 composable NAX/FWHT/attention/GDN/HC/QSA cores (`davidtai/turbonax`) are consumed via pinned dependencies (`quickpack.yaml` + `build.zig.zon`).
- **Build-Time AOT `.metallib` (`rt_jit == 0`):** Every served kernel compiles at build time into ONE `qwen4_served.metallib` from a single capture source (`src/shared/served_capture.zig`); all arenas are GPU-prefaulted at load.
- **Two First-Class Execution Routes:**
  - **`routes/hint8` (INT8 NAX + HINT4L-G16 MoE):** Hadamard-rotated HINT8 trunk + B+ transient-unpack 4-bit HINT4L MoE (~34.9 GiB peak on 35B-A3B, zero +30.7 GiB cached INT8 copy) + INT8/BF16 QSA + GDN WY prefill & 1-dispatch decode/verify + PLE (`uint64 [pages, 512]`).
  - **`routes/oq4e` (BF16 Affine):** Non-INT8 MLX affine (`q4_g64`/BF16, automatic in-place F16→BF16 coercion) checkpoints + row-invariant Q4-G64 GEMV + BF16 attention/QSA/GDN/HC/PLE.
- **Drafter-Agnostic Speculative Decoding via `quickdraft`:** `2..8`-row strictly read-only verify + ONE single-owner atomic 4-subsystem commit coordinated by `quickdraft` (`BatchDraftPool`, `MtpController`, `TreeDraft`, `verifyGreedyWithOptions`, `AcceptanceTracker`; `DFlash2Controller` plugs into the same pool).

## Schema-2 Serving Recipes (`recipes/metal/`)

`qsrv` auto-discovers `<engine_pkg>/recipes/metal/*.yaml` when invoked with `--engine qwen4`:

```
metal/default.yaml                      (Apple Silicon base: context=16384, max_concurrent=1; route=auto)
 └── metal/apple10.yaml                 (extends: default — M5 Metal 4 NAX: context=32768)
      ├── metal/apple10-m5-ultra-512.yaml  (extends: apple10 — M5 Ultra 512 GiB, prefill_chunk: 18432)
      ├── metal/apple10@hint8.yaml         (extends: apple10 — pins route: hint8, refuses non-HINT8 packs)
      └── metal/apple10@oq4e.yaml          (extends: apple10 — pins route: oq4e, refuses HINT8 packs)
```

### Engine Options (`serve.engine_options` / `--engine-options`)

- `route` (`"auto"` | `"hint8"` | `"oq4e"`, default `"auto"`): selects or pins the execution route; refuses mismatched packs fail-closed.
- `prefill_chunk` (integer `>= 1`, default `512`): maximum tokens processed per prefill chunk. Values larger than the active `context` are clamped to `context`. `BufferPlan` sizes the scratch arena from `(context, prefill_chunk)` at load and refuses fail-closed if the memory budget is insufficient.

### Usage

From a local checkout (built with `zig build -Doptimize=ReleaseFast install`):

```bash
zig build -Doptimize=ReleaseFast install
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib --variant hint8
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib --variant oq4e
qsrv --engine ./zig-out/lib/libqwen4.dylib --model /path/to/Qwen4-35B-A3B-HINT4L
qsrv --engine ./zig-out/lib/libqwen4.dylib --model /path/to/Qwen4-35B-A3B-oQ4e-mtp
```

When installed into a QuickPack (`qpk`) project store (`qpk install --frozen && qpk verify`), `--engine qwen4` resolves the installed dylib and its bundled `recipes/metal/` directory:

```bash
qpk install --frozen && qpk verify
qsrv recipe show --engine qwen4
qsrv --engine qwen4 --model /path/to/Qwen4-35B-A3B-HINT4L
```
