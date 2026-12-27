<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/quicksilver-ai/style-guide/main/marks/qwen4-on-dark.png">
    <img src="https://raw.githubusercontent.com/quicksilver-ai/style-guide/main/marks/qwen4-on-light.png" width="320" alt="Qwen + Quicksilver">
  </picture>
</p>

# `quicksilver-ai/qwen4` — Reference QuickPack (`qpk`) Model Runner

Canonical reference implementation of a standalone Quicksilver `qpk` model runner repository for **Qwen4 (`qwen4_moe`, `qwen4_moe_text`, `qwen4_dense`)** on Apple Silicon Metal 4 (NAX).

## Package Ownership & Zero-Vendoring Architecture

- **Zero MLX:** `libqwen4.dylib` links zero `libmlx` / `libmlxc` symbols and zero `mlx-serve-kit`.
- **Zero Vendoring:** All Quicksilver runtime (`quickengine`, `quickdraft`), core kernel groups (`quickgroup-*`), and TurboNAX v2 composable NAX/FWHT/attention cores (`davidtai/turbonax`) are installed via `quickpack.yaml` + `quickpack.lock` (`qpk install --frozen && qpk verify`).
- **Two First-Class Execution Routes:**
  - **`routes/hint8` (INT8 NAX):** Hadamard-rotated HINT8-RF trunk + HINT4L MoE + Q2/Q4-G64 NAX LM head + INT8 QSA/Attention + GDN WY prefill + PLE (`uint64 [pages, 512]`) + DFlash2.
  - **`routes/oq4e` (BF16 Affine):** Non-INT8 MLX affine (`q4_g64`/`q8_g64`) and BF16 checkpoints + BF16 attention/QSA/GDN/HC/PLE + in-checkpoint MTP / DFlash2.

## Schema-2 Serving Recipes (`recipes/metal/`)

`qsrv` auto-discovers `<engine_pkg>/recipes/metal/*.yaml` when invoked with `--engine qwen4`:

```
metal/default.yaml                      (Apple Silicon base: context=16384, max_concurrent=1; route=auto)
 └── metal/apple10.yaml                 (extends: default — M5 Metal 4 NAX: context=32768)
      ├── metal/apple10-m5-ultra-512.yaml  (extends: apple10 — M5 Ultra 512 GiB)
      ├── metal/apple10@hint8.yaml         (extends: apple10 — pins route: hint8, refuses non-HINT8 packs)
      └── metal/apple10@oq4e.yaml          (extends: apple10 — pins route: oq4e, refuses HINT8 packs)
```

### Engine Options (`serve.engine_options` / `--engine-options`)

- `route` (`"auto"` | `"hint8"` | `"oq4e"`, default `"auto"`): selects or pins the execution route; refuses mismatched packs fail-closed.
- `prefill_chunk` (integer `>= 1`, default `512`): maximum tokens processed per prefill chunk. Values larger than the active `context` are clamped to `context`. The scratch arena is sized from `(context, prefill_chunk)` at load and refuses at load if the budget is insufficient (never lowered silently). Any unknown key or invalid value is refused fail-closed.

### Install `qpk` and `qsrv`

Install `qpk` (and `quickdevice`) with Homebrew or the signed installer script, then install `qsrv` with `qpk`:

```bash
# Homebrew (macOS arm64 and Linux)
brew install quicksilver-ai/tap/qpk

# Installer script (verifies SHA256SUMS.sig against the pinned key)
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh

# Install qsrv via qpk (see quicksilver/packages/quickserve/README.md to build from source if needed)
qpk install qsrv
```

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

When installed into a QuickPack (`qpk`) project store (`qpk install --frozen && qpk verify`), the short engine name `--engine qwen4` resolves the installed dylib and its bundled `recipes/metal/` directory:

```bash
qpk install --frozen && qpk verify
qsrv recipe show --engine qwen4
qsrv --engine qwen4 --model /path/to/Qwen4-35B-A3B-HINT4L
```
