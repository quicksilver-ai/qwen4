<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/quicksilver-ai/style-guide/main/marks/qwen4-on-dark.png">
    <img src="https://raw.githubusercontent.com/quicksilver-ai/style-guide/main/marks/qwen4-on-light.png" width="320" alt="Qwen + Quicksilver">
  </picture>
</p>

# `quicksilver-ai/qwen4` — Reference QuickPack (`qpk`) Model Runner

Standalone Quicksilver `qpk` model runner for **Qwen4** (`qwen4_moe`, `qwen4_moe_text`, `qwen4_dense`) on Apple Silicon Metal 4 (NAX), served by [`qsrv`](https://github.com/quicksilver-ai/quicksilver/blob/main/packages/quickserve/README.md) with zero Apple MLX dependency.

## Quickstart

### Requirements

- **Hardware & OS:** Apple Silicon Mac running macOS 27.2+ (Metal 4 NAX)
- **Toolchain (when building from source):** Zig 0.17.1 and the pinned Metal toolchain
- **Weights:** A local Qwen4 weight directory (HINT8/HINT4L or MLX affine `oQ4e`/BF16) containing `tokenizer.json`

### 1. Install `qpk` (and `quickdevice`)

```bash
# Option A: Homebrew (macOS arm64 and Linux)
brew install quicksilver-ai/tap/qpk

# Option B: Signed installer script (verifies SHA256SUMS.sig against the pinned key)
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
```

Verify the install:

```bash
qpk --version
quickdevice probe
```

### 2. Install `qsrv`

```bash
qpk install qsrv
```

> While source installs of `qsrv` are finishing ([quicksilver#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)), see [Building `qsrv` from source](https://github.com/quicksilver-ai/quicksilver/blob/main/packages/quickserve/README.md#build-from-source) if no ready-built binary is available yet.

### 3. Build or install `qwen4`

**From a local checkout:**

```bash
git clone https://github.com/quicksilver-ai/qwen4.git
cd qwen4
zig build -Doptimize=ReleaseFast install
```

This builds `./zig-out/lib/libqwen4.dylib`.

**From a `qpk` project store** (when `qwen4` is locked in `quickpack.yaml` + `quickpack.lock`):

```bash
qpk install --frozen && qpk verify
```

### 4. Inspect recipes and start serving

Inspect the active device recipe before loading weights:

```bash
# Local checkout
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib --variant hint8
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib --variant oq4e

# Installed via qpk
qsrv recipe show --engine qwen4
```

Start the OpenAI-compatible server on `http://127.0.0.1:8080`:

```bash
# Local checkout (auto-detects HINT8 vs oQ4e/BF16 from the checkpoint)
qsrv --engine ./zig-out/lib/libqwen4.dylib --model /path/to/Qwen4-35B-A3B-HINT4L

# Or with an oQ4e / BF16 checkpoint
qsrv --engine ./zig-out/lib/libqwen4.dylib --model /path/to/Qwen4-35B-A3B-oQ4e-mtp

# Or when installed in a qpk project store
qsrv --engine qwen4 --model /path/to/Qwen4-35B-A3B-HINT4L
```

Send a test request from another terminal:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64
  }'
```

---

## Execution Routes

- **`routes/hint8` (INT8 NAX):** Hadamard-rotated HINT8-RF trunk + HINT4L MoE + Q2/Q4-G64 NAX LM head + INT8 QSA/Attention + GDN WY prefill + PLE (`uint64 [pages, 512]`) + DFlash2.
- **`routes/oq4e` (BF16 Affine):** Non-INT8 MLX affine (`q4_g64`/`q8_g64`) and BF16 checkpoints + BF16 attention/QSA/GDN/HC/PLE + in-checkpoint MTP / DFlash2.

## Serving Recipes (`recipes/metal/`)

`qsrv` auto-discovers `<engine_pkg>/recipes/metal/*.yaml` when invoked with `--engine qwen4` (or `--engine ./zig-out/lib/libqwen4.dylib`):

```text
metal/default.yaml                      (Apple Silicon base: context=16384, max_concurrent=1; route=auto)
 └── metal/apple10.yaml                 (extends: default — M5 Metal 4 NAX: context=32768)
      ├── metal/apple10-m5-ultra-512.yaml  (extends: apple10 — M5 Ultra 512 GiB)
      ├── metal/apple10@hint8.yaml         (extends: apple10 — pins route: hint8, refuses non-HINT8 packs)
      └── metal/apple10@oq4e.yaml          (extends: apple10 — pins route: oq4e, refuses HINT8 packs)
```

### Engine Options (`serve.engine_options` / `--engine-options`)

- `route` (`"auto"` | `"hint8"` | `"oq4e"`, default `"auto"`): selects or pins the execution route; refuses mismatched packs fail-closed.
- `prefill_chunk` (integer `>= 1`, default `512`): maximum tokens processed per prefill chunk. Values larger than the active `context` are clamped to `context`. The scratch arena is sized from `(context, prefill_chunk)` at load and refuses at load if the budget is insufficient (never lowered silently). Any unknown key or invalid value is refused fail-closed.

## Package Ownership & Zero-Vendoring Architecture

- **Zero MLX:** `libqwen4.dylib` links zero `libmlx` / `libmlxc` symbols and zero `mlx-serve-kit`.
- **Zero Vendoring:** All Quicksilver runtime (`quickengine`, `quickdraft`), core kernel groups (`quickgroup-*`), and TurboNAX v2 composable NAX/FWHT/attention cores (`davidtai/turbonax`) are installed via `quickpack.yaml` + `quickpack.lock` (`qpk install --frozen && qpk verify`).
