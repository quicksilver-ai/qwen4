# Qwen4 for Quicksilver

This engine runs the model Qwen4-35B-A3B in `qsrv`, the OpenAI-compatible server of [Quicksilver](https://github.com/quicksilver-ai/quicksilver). It runs on Macs with an M5-family chip, and on AMD GPUs under Linux (see [AMD GPUs (Linux)](#amd-gpus-linux)).

## Run it on a Mac

### What you need

- A Mac with an M5-family chip and macOS 27.2 or newer. On other Macs, and on an older macOS, the engine refuses to start and says why.
- Enough memory for the pack (see [Memory and speed](#memory-and-speed)) and enough disk space for its files (see [Get a model pack](#get-a-model-pack)).

Tested Macs: M5 Ultra with 512 GB (full GPU test suite) and M5 Max with 128 GB (host tests and build). Other M5 Macs are not tested.

### Until the first release

No release of qpk 0.7.0, `qsrv` or this engine is published yet, so the commands under [Install](#install) do not work today. Until then, build `qpk` and `qsrv` from source. You need Zig 0.17.1 and the Metal compiler that Quicksilver pins; `scripts/ci/fetch-pinned.sh --verify metal-toolchain` in the Quicksilver folder checks it.

```sh
git clone https://github.com/quicksilver-ai/quicksilver.git && cd quicksilver
zig build qpk -Doptimize=ReleaseSafe -Dprecompile-metal=false
./scripts/quicktok/fetch-adapter.sh
zig build qsrv -Doptimize=ReleaseSafe -Dprecompile-metal=false
export PATH="$PWD/zig-out/bin:$PATH"
cd .. && mkdir qwen4-serve && cd qwen4-serve
qpk init
qpk add github:quicksilver-ai/qwen4@<commit>
qpk install
```

Replace `<commit>` with the full commit that `git ls-remote https://github.com/quicksilver-ai/qwen4 feat/dflash2-trunk` prints. `qpk install` asks once whether it may build the engine, and then builds it with Zig. Then go on with [Get a model pack](#get-a-model-pack).

### Install

```sh
curl -fsSLO https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh
sh install-qpk.sh
qpk install -g qsrv
mkdir qwen4-serve && cd qwen4-serve
qpk init
qpk add github:quicksilver-ai/qwen4@0.1.0
```

The first two commands install `qpk`, the package manager of Quicksilver. The [quickpack README](https://github.com/quicksilver-ai/quicksilver/blob/main/packages/quickpack/README.md#install) explains them. `qpk install -g qsrv` installs the server command `qsrv` for your user. The last three commands make a project folder and add the engine to it. `@0.1.0` downloads the signed, ready-built release. To build from source instead, run `qpk lock --from-source` and then `qpk install` (requires Zig 0.17.1).

`qsrv` finds the engine only in the project folder, so start it in `qwen4-serve`.

### Get a model pack

A pack is a folder with the model weights, the tokenizer and the chat template. These packs work: HINT4L, HINT8, the six [P4 packs](#the-p4-packs) and the [oQ4e pack](#the-oq4e-pack). HINT4L and HINT8 need the n-gram table below, a separate download. The P4 packs need another n-gram table. The oQ4e pack holds its own table. The P4 packs need newer commits of this package than version 0.1.0 has. The oQ4e pack needs newer commits of this package and of `qsrv`.

| Download | Hugging Face repository | Revision | Size | `--variant` |
| --- | --- | --- | --- | --- |
| HINT4L pack | [OpensourceWTF/Qwen4-35B-A3B-HINT4L](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT4L) | `08f5960bdca5fd8f0ee2e49b10ba281c8b7bdfcb` | 22.8 GB | `hint4l` |
| HINT8 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT8](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8) | `4132d660c075b73da88725980f35269bf9a6d6a1` | 37.9 GB | `hint8` |
| n-gram table | [OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL) | `c0611f75563f85f6e96129dc9c73268026adf40a` | 12.2 GB | - |

The n-gram table is the per-layer embedding table of the model. Neither HINT4L nor HINT8 holds it, so one copy serves both packs. Put it beside the pack, in the same parent folder, with exactly the folder name `Qwen4-35B-A3B-NGRAM-HINT4XL`. The engine finds it there without options. Without the table, the engine does not open the pack.

Download HINT4L and the table with the Hugging Face command `hf`:

```sh
hf download OpensourceWTF/Qwen4-35B-A3B-HINT4L --revision 08f5960bdca5fd8f0ee2e49b10ba281c8b7bdfcb \
  --local-dir ~/models/Qwen4-35B-A3B-HINT4L
hf download OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL --revision c0611f75563f85f6e96129dc9c73268026adf40a \
  --local-dir ~/models/Qwen4-35B-A3B-NGRAM-HINT4XL
```

#### The P4 packs

In the name of a P4 pack, the first number is the bits of the trunk weights and the number after E is the bits of the experts. All six have a 4-bit n-gram table (P4). **They do not work with `qwen4@0.1.0` from [Install](#install).** HINT8-E4-P4 needs this package at commit [`484c3662`](https://github.com/quicksilver-ai/qwen4/commit/484c3662d9be27e9304c38afb11aa906f129cd6f) or newer. The other five need commit [`0e93bcf9`](https://github.com/quicksilver-ai/qwen4/commit/0e93bcf9a8be3d25617dd65950b18c9cce37521d) or newer. With the steps of [Until the first release](#until-the-first-release) you have both.

| Download | Hugging Face repository | Revision | Size |
| --- | --- | --- | --- |
| HINT8-E6-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT8-E6-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8-E6-P4) | `079217480b682c3eca2f890efc8b9d639494fba8` | 31.9 GB |
| HINT8-E5-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT8-E5-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8-E5-P4) | `3331e3f58cceb328142d3118116b4259376ecc60` | 27.8 GB |
| HINT8-E4-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4) | `afca1cd1b0638bc652f1fed06256f9a12c2b0061` | 23.8 GB |
| HINT6-E4-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT6-E4-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT6-E4-P4) | `bbc9e82c670b70e37d3c521369e1ef21ea2dcebb` | 23.4 GB |
| HINT5-E3-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT5-E3-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT5-E3-P4) | `2da0eee26887e1beee001b9bd0890d2572dd51a3` | 19.1 GB |
| HINT4-E2-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT4-E2-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT4-E2-P4) | `d68926072ff1f4d31e46d73707b72d0e779e8249` | 15.3 GB |
| n-gram table | [OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4) | `3693e23751847fdcdd75baa83be232c9b1d72fce` | 12.2 GB |

One copy of the table serves all six packs. It is not the HINT4XL table of HINT4L and HINT8. Put it beside the pack with exactly the folder name `Qwen4-35B-A3B-NGRAM-HINT4`. The engine compares the SHA-256 of its file `ple_ngram_table.json` with the value in the `config.json` of the pack, and does not open the pack if they differ. All six packs use the `hint8` variant. For example, start the server for HINT8-E4-P4 in `qwen4-serve`:

```sh
hf download OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4 --revision afca1cd1b0638bc652f1fed06256f9a12c2b0061 \
  --local-dir ~/models/Qwen4-35B-A3B-HINT8-E4-P4
hf download OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4 --revision 3693e23751847fdcdd75baa83be232c9b1d72fce \
  --local-dir ~/models/Qwen4-35B-A3B-NGRAM-HINT4
qsrv --variant hint8 --model ~/models/Qwen4-35B-A3B-HINT8-E4-P4 --served-model-name qwen4
```

#### The oQ4e pack

The pack [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) has no `tokenizer.json` and no chat template. **It does not work with `qwen4@0.1.0` from [Install](#install).** It needs both of these, and no release has them yet:

- This package at commit [`adcc7423`](https://github.com/quicksilver-ai/qwen4/commit/adcc7423) or newer, which brings the chat template.
- `qsrv` at Quicksilver commit [`98d814f8`](https://github.com/quicksilver-ai/quicksilver/commit/98d814f8ef93d83b6530b2f899c7808036028e70) or newer, which reads the tokenizer from `tiktoken.model`.

With the steps of [Until the first release](#until-the-first-release) you have both. Start the server in `qwen4-serve`. The pack holds its own n-gram table, so it is one download:

```sh
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --revision b2ba2a33a33b9885ec2795ad418bcf54735499d1 \
  --local-dir ~/models/Qwen4-35B-A3B-oQ4e-mtp
qsrv --variant oq4e --model ~/models/Qwen4-35B-A3B-oQ4e-mtp --served-model-name qwen4
```

Check the start messages for the line `chat template: chat_template.jinja of the engine package`.

### Start the server

Run this in the folder `qwen4-serve`:

```sh
qsrv --variant hint4l --model ~/models/Qwen4-35B-A3B-HINT4L --served-model-name qwen4
```

The recipe for M5 Macs sets a context of 32,768 tokens and one request at a time. The server listens on `127.0.0.1:8080`. Send a request from another terminal:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello"}],"temperature":0}'
```

Drafts make the output faster. The engine checks each drafted token and keeps only the correct ones. On an M5 Mac, a HINT pack uses the DFlash2 draft model if you download it into the pack folder. See [Faster output with a draft model](#faster-output-with-a-draft-model). Without it, the server starts and works without drafts.

By default the server answers one request after the other. To answer several at the same time, add `--max-concurrent 16`, or another number:

```sh
qsrv --variant hint8 --model ~/models/Qwen4-35B-A3B-HINT8-E4-P4 --served-model-name qwen4 --max-concurrent 16
```

This takes more memory. Measured peaks with the HINT8-E4-P4 pack on an M5 Ultra, with a context of 32,768 tokens, prompts of 16K tokens, and as many requests as the number allows:

| `--max-concurrent` | Peak memory (GiB) |
| ---: | ---: |
| 3 | 38.8 |
| 9 | 43.2 |
| 16 | 48.4 |
| 32 | 60.3 |

If the number does not fit into the memory, the engine lowers it and says so. By its plan, the engine takes this memory in blocks of up to 16 requests, and the first block already when one request runs. So a large number costs memory also if only one request comes.

### Several requests at once

`max_concurrent` is the number of requests that the engine runs at the same time. The default is 1, and every recipe sets 1. To change it, pass `--max-concurrent <n>` to `qsrv`, or set `max_concurrent` under `serve:` in a recipe.

- On a Mac (routes `hint8` and `oq4e`), there is no fixed request cap: the engine fits `max_concurrent` to available memory (or `--memory-budget-mb`) and prints `requested max_concurrent=<n>: fitted to <k> by memory` if reduced. Extra places are allocated lazily in pool blocks off the step thread, and decode steps run in balanced groups of up to 16 rows. On the `hint8` route, `MLX_SERVE_QWEN4_GROUP_ROWS=<n>` sets this limit when the model opens, from 16 to 32 rows. On an AMD GPU (route `rdna_gguf`), the engine runs one request, whatever the value.
- Each place for a request keeps its own cache for the whole context, so the engine needs more memory for each one.
- On a Mac with the `hint8` route and the DFlash2 draft model, two requests that start close together can both use drafts. Each can be greedy (`temperature` 0) or sampled, with any `top_k` and `top_p`, but without `logprobs` or penalties. While three or more requests run, the engine makes no drafts for them, and a request that was left without drafts gets none until its end. `MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS=1` switches drafts off while two requests run.
- Additional requests wait in `quickbatch`'s queue until a place is free (no fixed 16-request queue limit; bounded by `qsrv`'s `--max-connections`).

### Memory and speed

Measured with the public files of the table in [Get a model pack](#get-a-model-pack) and the draft model at revision `162f0a55`, on commit `b371d9e7`: M5 Ultra with 512 GB, prefill chunk 18,432 tokens (set by its recipe), prompts of 16K tokens, 1,024 output tokens, greedy sampling (`temperature` 0), mean of three prompts. Decode shows the lowest and highest prompt in parentheses. On all three prompts, the text was the same with and without drafts, for both packs.

| Pack | Drafts | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HINT4L | none | 19,801 | 151.7 (151.1-152.1) | 0.90 | 7.64 | - | 35.9 |
| HINT4L | DFlash2 | 19,800 | 262.4 (249.1-283.0) | 0.90 | 4.81 | 58.3 | 36.4 |
| HINT8 | none | 20,387 | 139.2 (139.1-139.5) | 0.87 | 8.22 | - | 50.0 |
| HINT8 | DFlash2 | 20,389 | 276.5 (261.3-301.5) | 0.87 | 4.59 | 61.7 | 50.5 |
| HINT4L, table on disk | none | 16,053 | 142.8 | 1.11 | 8.27 | - | 24.6 |
| HINT4L, table on disk | DFlash2 | 16,075 | 256.3 | 1.10 | 5.10 | 58.6 | 25.1 |

On other Macs, the engine picks the largest supported chunk (512 to 18,432) that leaves 1 GiB of the memory budget or device limit free, so prompt speed depends on available memory. These Macs are not measured yet.

Smaller Macs: the engine can leave the n-gram table on disk and read only the rows that a prompt needs. With HINT4L, this takes about 25 GiB instead of about 36. It reads prompts about 19 % more slowly, and it writes about 6 % more slowly without drafts and about 2 % more slowly with them (rows "table on disk"). The engine reads the table through the file cache of macOS. On the measured Mac, with 512 GB, most of the 12 GB table probably stayed in that cache. A Mac with less memory reads more of it from its SSD and can be slower than these rows. The peak memory in the table does not count the file cache. By default the engine keeps the table in memory if it fits and leaves room to read prompts in chunks of more than 512 tokens. Otherwise the table stays on disk, and the free memory goes to a larger chunk. An example is `HINT4-E2-P4` on a Mac with 32 GB. For a prompt of 16K tokens and an answer of 1,024, we estimate 6.8 s with the table on disk against 7.6 s with the table in memory and chunks of 512. This is calculated from runs on an M5 Ultra, not measured on a Mac with 32 GB. The rule is meant for long prompts: a short turn in a chat is a little slower with the table on disk (about 6 % without drafts, 2 % with them). Keep the model pack and the table on the internal SSD, or set `ple_mode` to `resident`. To leave the table on disk in any case, add `--engine-options '{"ple_mode":"cached"}'` (see `ple_mode` in [Engine Options](#engine-options-serveengine_options----engine-options)).

## Architecture

The rest of this README is for developers.

Canonical reference implementation of a standalone Quicksilver `qpk` model runner repository for **Qwen4 (`qwen4_moe`, `qwen4_moe_text`, `qwen4_dense`)** on Apple Silicon Metal 4 (NAX). On AMD GPUs under x86_64 Linux, it runs only the Qwen4-35B-A3B MoE model from GGUF files (see [AMD GPUs (Linux)](#amd-gpus-linux)).

For end-to-end model runner KGDAG execution order diagrams, single-base recipe & precision flag rules, and per-group fusion DAG breakdowns (`quant`, `hc`, `ple`, `gdn`, `qsa`, `moe`, `lm_head`), see [docs/kgdag-architecture.md](docs/kgdag-architecture.md).

## Package Ownership & Zero-Vendoring Architecture

- **Zero MLX:** `libqwen4.dylib` exports `qs_engine_plugin_init_v2` (direct `qsrv` copy-out ABI v2) and `qs_model_vtable_v3` with zero `libmlx` / `libmlxc` symbols.
- **Zero Vendoring:** Quicksilver runtime (`quicksilver`, `quickdraft`, `quickgroup_fusion`) and TurboNAX v2 composable NAX/FWHT/attention/GDN/HC/QSA/DFlash2 cores (`davidtai/turbonax`) are consumed via commit pins in `build.zig.zon`.
- **Build-Time AOT `.metallib` (`rt_jit == 0`, Metal):** Every served Metal KGDAG variant is static and build-time AOT-compiled into ONE `qwen4_served.metallib` from a single capture source (`src/shared/served_capture.zig`); all GPU arenas are prefaulted at load (`qwen4_gpu_prefault_pages_u32`).
- **Three Execution Routes (Fail-Closed Route-Pack Matching):** two Metal routes (`hint8` and `oq4e`, below) and one AMD route (`rdna_gguf`, see [AMD GPUs (Linux)](#amd-gpus-linux)).
  - **`routes/hint8` (INT8 NAX or HINT4v2 to HINT6v2 trunk + HINT4L-G16 or HINT2v2 to HINT6v2 MoE):** Hadamard-rotated HINT8 trunk + B+ transient-unpack 4-bit HINT4L MoE (peak memory: see [Memory and speed](#memory-and-speed); zero permanently unpacked experts / zero +30.7 GiB cached INT8 copy) + INT8/BF16 QSA + GDN WY prefill & 1-dispatch decode/verify + PLE (`uint64 [pages, 512]`).
  - **`routes/oq4e` (BF16 / oQ4e Affine):** MLX affine (`q4_g64`/BF16) checkpoints; F16 weights are rounded to BF16, F16 scales or biases are refused, except in a Q4-G64 embedding. INT8 only in sparse attention (prompt steps once the context passes 2,051 tokens, and the block scores of plain decode past 262,144), zero FWHT-256 + row-invariant Q4-G64 GEMV + composable `PleDecodeQ4G32Store` (`groups/qwen4_model/kernels/ple_gather.qkh.hpp`) streaming sharded Q4-G32/G64 PLE + BF16 attention/QSA/GDN/HC.
  - `src/route.zig` enforces fail-closed route-pack matching: pinning `--variant hint8` on an `oQ4e` pack (or `--variant oq4e` on a `HINT8`/`HINT4L` pack) refuses cleanly at `open()` before allocating GPU memory.

## Unified `quickdraft` Speculative Drafting & Branching-Tree Verification

Both in-checkpoint **MTP** (`MtpController`, depth `1..7`) and block-parallel **DFlash2** (`DFlash2Controller`, `candidate_selector` + `buildBestFirstTreeEv`, branching trees `W=3..8` mirroring the `mlx-serve` reference implementation) share ONE unified speculative pipeline:

- **Tree & Session Layer:** `SpecTree` (`src/shared/spec_tree.zig`) unifies linear MTP chains (`parent[i] = i - 1`) and arbitrary DFlash2 branching trees (`anc_masks`, `[6 * TL]` GDN tree table); `QuickDraftSession` (`src/shared/spec_decode.zig`) delegates round lifecycle, greedy verification, EOS/budget capping, and acceptance tracking to `quickdraft` (`BatchDraftPool`, `MtpController`, `DFlash2Controller`, `TreeDraft`, `verifyGreedyWithOptions`, `AcceptanceTracker`).
- **Read-Only Tree Verify Kernels:**
  - `PleTreeConvAddCore` (`groups/qwen4_model/kernels/ple_tree_conv_add.qkh.hpp`) — composable 0-alloca branching-tree PLE dilated conv + SiLU + residual add.
  - `turbonax_gdn.encodeStepSplit4VerifyTree2Disp` — unified split-4 branching-tree GDN verify + replay prework.
  - `turbonax_qsa.encodeDecodePartsTree` (ancestor bitmasks `ancb`, split plan `QsaDecodeTreeSplitPlan`) for sparse QSA. Dense masked tree SDPA uses `fc_dispatch.encodeQsaDenseSdpaUnified` (`tree_mask`) or `qwen4_model.dispatch.encodeDenseSdpaTreeD256` (`anc_masks`), as `QsaServingPolicy` selects (`src/routes/forward_dataflow.zig`).
- **Single-CB 4-Subsystem Atomic Path-Gather Commit:** `draftStep` and the verify steps (`verifyLinearChain`, `verifySpeculativeTree`) are strictly read-only on live slot state; ONE `commitSpeculativeRound` commits **GDN + Full-Attn KV/QSA + PLE + Drafter** atomically along any accepted tree path inside ONE CommandBuffer with zero per-subsystem rewind.

## Purely Declarative Schema-2 Serving Recipes (`recipes/metal/`)

Recipes are purely declarative serving manifests (`target:` predicates + `serve:` / `serve.engine_options`, verified via `quickdevice.recipes.loadRecipes` + `seal` + `selectChain` in `tests/recipe_contract_test.zig`). **Recipes NEVER overwrite KGDAGs** — every KGDAG variant is static and build-time AOT-compiled into `qwen4_served.metallib` (`rt_jit == 0`).

`qsrv` auto-discovers `<engine_pkg>/recipes/metal/*.yaml` when invoked with `--engine qwen4`:

```
recipes/metal/default.yaml                      (Apple Silicon base: context=16384, max_concurrent=1; no route, so the engine default auto)
 └── recipes/metal/apple10.yaml                 (extends: default — M5 Metal 4 NAX: context=32768, sets draft_model)
      ├── recipes/metal/apple10-m5-ultra-512.yaml         (extends: apple10 — M5 Ultra 512 GiB, prefill_chunk: 18432)
      ├── recipes/metal/apple10@hint8.yaml                (extends: apple10 — --variant hint8, pins route: hint8, sets draft_model)
      │    └── recipes/metal/apple10-m5-ultra-512@hint8.yaml (extends: apple10@hint8 — M5 Ultra 512: prefill_chunk=18432 + route=hint8)
      ├── recipes/metal/apple10@hint4l.yaml               (extends: apple10 — --variant hint4l, pins route: hint8, sets draft_model)
      │    └── recipes/metal/apple10-m5-ultra-512@hint4l.yaml (extends: apple10@hint4l — M5 Ultra 512: prefill_chunk=18432 + route=hint8)
      └── recipes/metal/apple10@oq4e.yaml                 (extends: apple10 — --variant oq4e, pins route: oq4e, no draft_model)
           └── recipes/metal/apple10-m5-ultra-512@oq4e.yaml  (extends: apple10@oq4e — M5 Ultra 512: prefill_chunk=18432 + route=oq4e)
```

### Faster output with a draft model

A draft model is a small model that guesses the next tokens. Qwen4 checks each guess and keeps only the correct ones. In our tests with prompts of 16K tokens and greedy sampling (`temperature` 0), the text was the same with and without the draft model. With sampling (`temperature` above 0), a seed repeats the text only with the same draft setting and the same `logprobs` setting, and only while the request runs alone. Beside other requests, the text of a seeded request can be different each time. The probabilities of the tokens stay the same.

The recipes for M5 Macs use the draft model [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (0.79 GB, Apache-2.0). It is not part of the model. Download it into the model folder, with exactly this folder name. Then start the server in the folder `qwen4-serve`:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
  --local-dir /path/to/Qwen4-35B-A3B-HINT4L/Qwen4-35B-A3B-Dflash2
qsrv --variant hint4l --model /path/to/Qwen4-35B-A3B-HINT4L
```

The start line that contains `qwen4 route=` shows the result:

| Start line | Meaning |
| --- | --- |
| `drafter=dflash2 (<folder>)` | The draft model is in use. |
| `drafter=none (draft_model not found: <folder>)` | The folder is missing. The server works without drafts. |

If the folder exists but its files are damaged, the server does not start, and the message names the folder. If you keep the draft model in another place, pass its full path: `--engine-options '{"draft_model":"/path/to/Qwen4-35B-A3B-Dflash2"}'`. To turn drafts off, pass `--engine-options '{"draft_model":""}'`.

The draft model takes memory too. The HINT8-E5-P4 pack with the draft model does not fit on a Mac with 32 GB at the default context, and the server does not start. Add `--context 16384`, or turn drafts off. This comes from the planned sizes, not from a test on such a Mac.

On an M5 Mac it works in the same way without `--variant`. An oQ4e pack does not use this model: it drafts with the MTP head that is in the pack. Without `--variant`, its start line then also says that the folder is missing, or that the route does not use it.

In a recipe, do not start `draft_model` with `./` or `../`. `qsrv` resolves such a value against the recipe file and does not start if the path is missing.

### Engine Options (`serve.engine_options` / `--engine-options`)

- `route` (`"auto"` | `"hint8"` | `"oq4e"` | `"rdna_gguf"`, default `"auto"`): selects or pins the execution route; refuses mismatched packs fail-closed. `rdna_gguf` is the AMD route (see [AMD GPUs (Linux)](#amd-gpus-linux)).
- `prefill_chunk` (integer `>= 0`, default `0`): most prompt tokens read in one step, never more than the active `context`. A larger chunk reads long prompts faster but needs more scratch memory, and a cancelled request stops only at the end of a chunk. With `0` (default) the engine takes the largest size from the active backend's list (512, 2048, 4096, 8192 and 18432 on Metal; AMD: 512) that leaves 1 GiB of the memory budget free (without a budget: of the device's memory limit; if no limit is known, 2048). It skips a size that the model pack cannot run. With `ple_mode` `auto`, the engine picks the chunk and the place of the PLE table together (see `ple_mode`). An explicit non-zero value in a recipe or option is used as it is. If it does not fit the budget, the load is refused, and the refusal names a value that fits, if there is one. Different chunk sizes can give different text; with one size, the same prompt always gives the same result. The startup line shows the size in use (`chunk=...`).
- `prefill_router` (`"bf16"` | `"int8"`, default `"bf16"`): expert selection scores while reading the prompt. `int8` is faster with several requests; `bf16` is closer to the unquantized model. `int8` also loads an INT8 copy of each layer's router weights, about 0.5 MiB per layer. Applies to the packs of the `hint8` route: HINT8, HINT4L and the P4 packs; other packs start normally and always use `bf16`. The startup line shows the scores in use (`router=...`).
- `prefill_interleave` (`"balanced"` | `"burst"`, default `"burst"`): what running answers get while new prompts are read. One request alone is the same with both. `burst` reads waiting prompts fast: each piece is as large as `prefill_chunk`, and running answers get one decode step between two prompts and up to eight between two pieces of a longer prompt. So while 16K prompts wait, a running answer gets about one step per second. With `balanced`, running answers get up to about a quarter of the time, and prompts are read in smaller pieces. Prompts of 16K, all tokens per second, `balanced` and `burst`, on an M5 Ultra with HINT8-E4-P4: 16,507 and 19,806 with 4 requests, 15,809 and 19,847 with 8, 14,182 and 19,772 with 16. The startup line shows the mode in use (`prefill_interleave=...`).
- `prompt_reuse` (`true` | `false`, default `true`): keeps the last conversation, so that its next turn reads only the new text and the last 64 to 191 tokens before it. It holds one copy of the recurrent state (32 to 72 MiB, counted in the memory budget). A prompt reuses the copy only when it starts with the kept tokens and has more than 64 tokens after them; otherwise it starts from zero. The first answer is the same as with `false`. A later answer can differ slightly, because the start of its prompt was computed in other steps; that is rounding, not an error. After a turn without drafts, the first drafts of the next turn can be less accurate; the text is not affected. Applies to the Metal routes.
- `ple_mode` (`"auto"` | `"resident"` | `"cached"`, default `"auto"`): where the per-layer embedding (PLE) table lives. `resident` loads all of it into GPU memory; `cached` leaves it on disk and reads the rows that a prompt needs, which uses less memory but reads long prompts more slowly. `auto` is `cached` in two cases: the whole load plan with the table does not fit the memory budget, or beside the table there is room only for a prefill chunk below 2048 and without it for a larger one. Otherwise it is `resident`. Without a budget it uses the device's memory limit. The log line `qwen4[ple]` shows the mode, the chunk and the reason. The `rdna_gguf` route always loads the table and refuses `cached`.
- `ple_cache_mb` (integer `>= 0`, default `256`): most memory, in MiB, for PLE rows kept in `cached` mode. `0` keeps none.
- `draft_model` (path, default `""`): the DFlash2 draft model folder, relative to the model folder. Empty turns DFlash2 off. If the folder is missing, the Metal engine starts without it, but the AMD engine does not start. Only HINT8, HINT4L, the P4 packs and `rdna_gguf` packs draft with it. With an oQ4e pack, the engine still checks the folder and does not start if the draft model is broken or does not fit the model.
- `drafter_window` (integer `>= 0`, default `0`): cap on the drafter's KV/attention window in tokens. `0` (default) uses the drafter's configured window (`2048` for DFlash2); values from `1` to one below the drafter's block length (`8` for DFlash2) are refused; a smaller allowed value shrinks the drafter window (and on Metal shrinks the DFlash2 ring and `load_bytes` accordingly); a larger value caps at the drafter's configured window. A smaller window gives the drafter less context, so fewer drafts may be accepted, and the text does not change because the target model checks every draft.
- `prefill_precision` (`"auto"` | `"bf16"` | `"int8"`, default `"auto"`): checks the number format for reading the prompt. This option and the next two change nothing: the engine refuses to start if the pack does not run in the format that you name. [The precision flags](docs/kgdag-architecture.md#orthogonal-fail-closed-precision-flags-srcroutezig-engine_options) show which pack runs in which format. On the `rdna_gguf` route, `prefill_precision` and `decode_precision` accept only `auto`.
- `kv_cache` (`"auto"` | `"bf16"`, default `"auto"`): checks the number format of the attention cache.
- `decode_precision` (`"auto"` | `"bf16"` | `"int8"`, default `"auto"`): checks the number format for writing the answer.
- `prompt_logits_dump` (path, default `""`): diagnostic. Writes the prompt logits to this file, but only for requests that ask for prompt log probabilities. The file must be new or empty, and not a symbolic link. An existing file must have mode 0600 or tighter. To turn it off, leave the option out: the engine refuses an empty path.
- `copy_trace` (`true` | `false`, default `false`): diagnostic. Prints one trace line per prompt-copy round.

A model may have up to 32 end tokens (`eos_token_id` in `config.json` and `generation_config.json`, or the tokenizer of a GGUF file). The engine refuses to open a model with more. A request may add up to 1,024 of its own, and the engine refuses a request with more; with more than 64 in all, drafting still works but is slower.

## Diagnostics, AIR Verification & Safety

- **Slow-Fallback Guard (`src/shared/fallback_guard.zig`):** `MLX_SERVE_QWEN4_FALLBACK_DEBUG=warn|strict|off` (default `warn`). Zero overhead on fast paths; on real-model (`H >= 2048`) slow/generic fallback paths, `warn` logs `qwen4[SLOW_FALLBACK]` once per site and `strict` fails closed with `error.SlowFallbackRefused`.
- **Zero-Overhead Kernel Dispatch Hook (`groups/qwen4_model/src/kernel_hook.zig`):** Compile-time gated via `-Dkernel-debug-hook` (default `false` in `ReleaseFast` → 0 instructions, 0 branches, 0 runtime overhead; when enabled, supports custom test callbacks or `MLX_SERVE_QWEN4_KERNEL_LOG=1|fallback`).
- **Metal 4.0 LLVM AIR Audit (`tools/qwen4_air_check.zig`):** All `qwen4_model` KGDAG shaders compile to Metal 4.0 LLVM AIR with **0 stack allocas** and **0 outlined helpers**, paired with the anti-stub-hook audit (`tests/model_kernel_audit_test.zig`).

## Usage

You need `qpk` and `qsrv` (see [Install](#install)). `qpk install qsrv` needs qpk 0.7.0 or newer.

From a local checkout (built with `zig build -Doptimize=ReleaseFast install`):

```bash
zig build -Doptimize=ReleaseFast install
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib --variant hint8
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib --variant oq4e
qsrv --engine ./zig-out/lib/libqwen4.dylib --variant hint8 --model /path/to/Qwen4-35B-A3B-HINT4L
qsrv --engine ./zig-out/lib/libqwen4.dylib --variant oq4e  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --chat-template ./chat_template.jinja
```

If `--engine` names a library file, `qsrv` does not look for the chat template of this package. The [oQ4e pack](#the-oq4e-pack) has no chat template, so the last command names the file. Without `--engine`, `qsrv` takes the package in the current folder and finds the template itself.

Enable DFlash2 branching-tree drafting or in-checkpoint MTP drafting (supported on `routes/hint8` verify-ready packs; on formats that cannot verify such as `routes/oq4e`, a valid `draft_model` folder opens cleanly without DFlash2 and reports the reason in the startup line, while broken or unreadable draft folders still refuse naming the path). Relative `draft_model` paths are resolved lexically against `model_dir` (through a symlinked model directory, `../` refers to the sibling beside the symlink, not its target):

```bash
qsrv --engine ./zig-out/lib/libqwen4.dylib --variant hint8 \
  --model /path/to/Qwen4-35B-A3B-HINT4L \
  --engine-options '{"draft_model":"/path/to/Qwen4-35B-A3B-Dflash2"}'

MLX_SERVE_QWEN4_MTP_DEPTH=2 \
  qsrv --engine ./zig-out/lib/libqwen4.dylib --variant hint8 --model /path/to/Qwen4-35B-A3B-HINT4L
```

On `routes/oq4e`, a pack with an MTP head makes drafts by default. If the engine cannot check drafts for the pack (for example a BF16 pack), it starts without drafts, and the startup line gives the reason: `drafter=none (mtp: ...)`. If you set `MLX_SERVE_QWEN4_MTP_DEPTH` above 0 for such a pack, the engine refuses it.

In a `qpk` project folder that holds the engine, for example `qwen4-serve` from [Install](#install), `--engine qwen4` resolves the installed dylib and its bundled `recipes/metal/` directory:

```bash
qpk install --frozen && qpk verify
qsrv recipe show --engine qwen4
qsrv --engine qwen4 --model /path/to/Qwen4-35B-A3B-HINT4L
```

## AMD GPUs (Linux)

The `rdna_gguf` route runs Qwen4 on AMD GPUs under x86_64 Linux. A route is the execution path that the engine uses for one model format. The `rdna_gguf` route reads GGUF model files. GGUF is the model file format of llama.cpp. One model can be split into several GGUF files, called shards. This route runs only the Qwen4-35B-A3B mixture-of-experts (MoE) model. Dense Qwen4 models do not run on AMD GPUs (see [Model files](#model-files)).

### Tested GPUs

AMD gives each GPU chip a code name, for example `gfx1151`. The build script and the kernel file name use this code.

| GPU | Chip | GPU memory | What was tested |
| --- | --- | --- | --- |
| AMD Strix Halo | `gfx1151` (RDNA 3.5) | Unified memory, shared with the CPU | Serving of the Qwen4-35B-A3B `UD-Q4_K_M` GGUF (see [Model files](#model-files)) with `qsrv`. Greedy output was the same on repeated runs. The [GPU test](#run-the-amd-gpu-test) passes. |
| AMD Radeon AI PRO R9700 | `gfx1201` (RDNA 4) | Discrete GPU memory (VRAM) | The [GPU test](#run-the-amd-gpu-test) passed on this chip with an earlier kernel file and has not been repeated with the current pin. Serving has not yet been verified on this chip; do not serve on the R9700 until end-to-end serving has been tested there. |

The engine starts on `gfx1151` and on the `gfx12` chips. On every `gfx12` chip, it loads the `gfx1201` kernel file. If a `gfx12` chip cannot run that file, the engine refuses to open the model. On any other AMD chip, the engine also refuses to open the model, with a message that starts with `qwen4: GPU device unavailable:` and gives the reason. Only the two GPUs in the table were tested.

### How the engine uses the GPU

The engine talks to the GPU through `libhsa-runtime64.so`, the HSA runtime library of ROCm. HSA (Heterogeneous System Architecture) is the low-level GPU interface that ROCm supplies. The engine does not use the HIP runtime, Vulkan or CUDA.

Before you run the engine, you compile the GPU kernels into one HSACO file (see [Build](#build)). An HSACO file (HSA code object) holds the GPU machine code for one chip. The engine loads this file when it starts. It compiles no GPU code at run time. The engine's start messages show this as `rt_jit=0`.

Quicksilver calls its AMD backend `rdna4`. This backend runs both tested chips, `gfx1151` (RDNA 3.5) included. For this reason, the AMD recipes and the `rdna4` entry in `quickpack.yaml` cover both chips.

The engine looks for `qwen4_rdna_<chip>.hsaco` in the folder that holds `libqwen4.so`. If the file is not there, the engine looks in the model folder. If the engine finds no file, or the file does not load on your chip, the engine refuses to open the model.

### Requirements

- Linux on x86_64.
- The ROCm runtime, which supplies `libhsa-runtime64.so`.
- Read and write access to `/dev/kfd` and `/dev/dri/renderD*` for the user that runs `qsrv`. ROCm requires this access. Most distributions give it through the `render` group, some through the `video` group.
- Zig 0.17.1, the version that `build.zig.zon` names.
- Network access for the first engine build. That build downloads the Quicksilver and turbonax sources that `build.zig.zon` pins.
- The LLVM tools `clang`, `llvm-mc`, `ld.lld` and `llvm-readelf`, with support for AMD GPU targets. Only the HSACO build uses them.
- A Quicksilver source checkout at the commit that `build.zig.zon` pins (see [Build](#build)).
- `qsrv`, the serving command of Quicksilver. The [Usage](#usage) section also runs `qsrv`. Build it on the same Linux computer, in the Quicksilver checkout of [Build](#build) step 1. The file `packages/quickserve/README.md` in that checkout gives the build commands.

The HSACO build script uses `clang-19` if it is on your `PATH`, otherwise `/opt/rocm/llvm/bin/clang` if present, otherwise `clang` on your `PATH`. It resolves `llvm-mc`, `ld.lld` and `llvm-readelf` from that same folder so all tools come from one toolchain. To override this selection, set `CLANG`, `LLVM_MC`, `LD_LLD` and `LLVM_READELF` to their paths.

### Model files

The tested model is Qwen4-35B-A3B in GGUF format, quantization `UD-Q4_K_M`, split into two shards. This README names no download location for it.

The `rdna_gguf` route accepts only this model:

- The GGUF metadata must give `general.architecture = "qwen4exp"`.
- The model must be the Qwen4-35B-A3B MoE model. The engine compares the model shape with the fixed shapes of its kernels, and refuses all other shapes.
- Each weight must have a GGUF tensor type that the table below lists for its role.

| Weights | Accepted GGUF tensor types |
| --- | --- |
| Token embedding, PLE table (`per_layer_token_embd`) | `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL` |
| MoE experts, gate and up projections | `IQ4_XS`, `Q4_K`, `Q5_K` |
| MoE experts, down projection | `Q5_K`, `Q6_K` |
| Attention and GDN input and output projections, shared expert, output head | `Q4_0`, `Q8_0` |
| GDN `ba` projection, hyper-connection projections | `Q8_0` |
| Expert router | `BF16`, `F32` |
| Sparse-attention indexer, PLE key and value projections | `BF16` |
| PLE `conv1d` | `F16` |
| Norms, GDN `conv1d`, `dt` and `a`, shared-expert gate input | `F32` |

In each layer, the attention `q`, `k` and `v` projections must have the same type. The expert gate and up projections must have the same type. The shared-expert gate and up projections must also have the same type.

The engine refuses a GGUF that has any other type in one of these roles. For example, it refuses `Q8_0` and `Q6_K` quantizations, because their expert gate and up projections have types that the table does not list.

Put the two shards in one model folder, with the Qwen4 tokenizer and chat template files from the same model distribution: `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`. The tested runs used these files. The engine reads every `.gguf` file in the model folder, so keep no other `.gguf` files there. The engine reads the model settings from the GGUF metadata only. It ignores `config.json` and `generation_config.json` in this folder.

### Build

Run these commands from the root of this checkout. In the commands, `<chip>` is `gfx1151` or `gfx1201`. To find the chip name of your GPU, run the ROCm command `rocminfo` and look for the `gfx` name.

1. Get Quicksilver at the pinned commit. The kernel sources must match the Quicksilver code that the engine is built with. In `build.zig.zon`, `<pinned-commit>` is the commit in the Quicksilver URL `https://github.com/quicksilver-ai/quicksilver/archive/<pinned-commit>.tar.gz`.

   ```bash
   git clone https://github.com/quicksilver-ai/quicksilver.git /path/to/quicksilver
   git -C /path/to/quicksilver checkout <pinned-commit>
   ```

2. Build the HSACO file for your chip from the Quicksilver checkout at the exact commit pinned in `build.zig.zon`. The command writes it into `zig-out/lib/`, the folder of the engine library.

   ```bash
   scripts/build-rdna-hsaco.sh /path/to/quicksilver <chip> zig-out/lib/qwen4_rdna_<chip>.hsaco
   ```

   This form requires `zig` on your `PATH` so the script can generate `qs_fus__llm_greedy_argmax_f32` from the Quicksilver checkout. On a host without `zig`, export the generated unit once from this repo with `zig build rdna-argmax-unit` (`zig-out/share/qs_fus__llm_greedy_argmax_f32.qk.hpp`) and pass it as the fourth argument:

   ```bash
   scripts/build-rdna-hsaco.sh /path/to/quicksilver <chip> zig-out/lib/qwen4_rdna_<chip>.hsaco zig-out/share/qs_fus__llm_greedy_argmax_f32.qk.hpp
   ```

   The script assembles and compiles the AMD kernels of the Quicksilver checkout. It links them into one HSACO file. Then it checks that the file holds every kernel that the engine needs. On success, it prints a line that starts with `OK:`.

3. Build the engine library. The output is `zig-out/lib/libqwen4.so`. This build does not remove the HSACO file.

   ```bash
   zig build -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast -Dprecompile-metal=false
   ```

### Run

Run this command from the root of this checkout.

```bash
qsrv --engine ./zig-out/lib/libqwen4.so --model /path/to/model-dir \
  --context 32768 --max-concurrent 1 --port 8080 --served-model-name qwen4
```

This command uses the context length of the Strix Halo recipe. The R9700 recipe uses `--context 16384` (see [Recipes](#recipes)). Do not serve on the R9700 until end-to-end serving has been tested there.

Check the start messages:

- The start line that contains `qwen4 route=` must show `route=rdna_gguf` and `gpu=rdna35-hsa-gfx1151` or `gpu=rdna4-hsa-gfx1201`.
- A line that starts with `qwen4[route_audit]:` must also show `route=rdna_gguf`.

If ROCm or access to `/dev/kfd` is missing, or the GPU is not `gfx1151` or a `gfx12` chip, the engine refuses to open the model. The message starts with `qwen4: GPU device unavailable:` and gives the reason.

If the `qwen4 route=` line shows `gpu=config-only`, the engine found the GPU when it checked the machine, but could not open it a second time to run the model. In this mode, the engine opens the model but refuses every request, and it prints no `qwen4[route_audit]:` line.

To send a test request from another terminal, use this command. The `model` value must be the name that `--served-model-name` gives.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello"}],"temperature":0}'
```

These engine options (`--engine-options`, one JSON object) apply to the `rdna_gguf` route:

- `route`: the default `auto` selects `rdna_gguf` when the model folder holds `.gguf` files. To pin the route, give `{"route":"rdna_gguf"}`. The engine refuses `hint8` and `oq4e` for a GGUF model folder.
- `draft_model`: the folder of an optional DFlash2 draft model (see [Unified `quickdraft` Speculative Drafting](#unified-quickdraft-speculative-drafting--branching-tree-verification)). This folder holds `config.json` and `model.safetensors`. If it is missing, the server does not start. Give an absolute path or a path relative to the model folder. An empty string turns drafting off. With drafting on, the `qwen4[route_audit]:` line shows `dflash2=dflash2_q8_0`. The test results in [Tested GPUs](#tested-gpus) do not include drafting.
- `prefill_chunk`: this route reads the prompt in chunks of 512 tokens or fewer. The engine uses 512 in place of a larger value.
- `prefill_router` does not apply to this route. The engine ignores it. The start line contains `router=bf16`.

This example pins the route and turns on drafting:

```bash
qsrv --engine ./zig-out/lib/libqwen4.so --model /path/to/model-dir \
  --context 32768 --max-concurrent 1 --port 8080 --served-model-name qwen4 \
  --engine-options '{"route":"rdna_gguf","draft_model":"/path/to/draft-model-dir"}'
```

### Recipes

A recipe is a YAML file that gives `qsrv` serving settings for one type of machine (see [Serving Recipes](#purely-declarative-schema-2-serving-recipes-recipesmetal)). The AMD recipes are in `recipes/rdna4/`. Each one targets AMD GPUs on Linux x86_64 and sets `route: rdna_gguf`, `prefill_chunk: 512` and `max_concurrent: 1`.

| Recipe | Target | `context` |
| --- | --- | --- |
| `recipes/rdna4/default.yaml` | Any AMD GPU with 32-wide wavefronts (`wave32`) | 16384 |
| `recipes/rdna4/gfx1151-strix-halo.yaml` | Extends `default`. `gfx1151` with unified memory. | 32768 |
| `recipes/rdna4/gfx1201-r9700.yaml` | Extends `default`. `gfx1201` with 32 GB of discrete GPU memory. | 16384 |

To see the recipe that `qsrv` selects on your machine, run this command from the root of this checkout, as in [Usage](#usage):

```bash
qsrv recipe show --engine ./zig-out/lib/libqwen4.so
```

### Run the AMD GPU test

The GPU test `gpu-rdna-producer-domain` runs kernels from the HSACO file on an AMD GPU. It verifies every required kernel's HSACO kernarg size, runs the MoE router, expert grouping and deduplication kernels, the sparse-attention top-k kernel, the QSA pooling chain (`iprep -> pool_f16 -> score -> topk`), and the generated greedy argmax kernel (`qs_fus__llm_greedy_argmax_f32`). It checks that every index that these kernels write is in its valid range and that pooling and argmax match their host references. On a machine without a supported AMD GPU, the test fails.

1. Build the test program.

   ```bash
   zig build gpu-rdna-producer-domain-compile -Dtarget=x86_64-linux-gnu -Dprecompile-metal=false
   ```

2. Run the test program. Set `QWEN4_RDNA_HSACO_PATH` to the HSACO file for your chip.

   ```bash
   QWEN4_RDNA_HSACO_PATH=zig-out/lib/qwen4_rdna_<chip>.hsaco ./zig-out/bin/qwen4-gpu-rdna-producer-domain-test
   ```

If you do not set `QWEN4_RDNA_HSACO_PATH`, the test reads `qwen4_rdna_<chip>.hsaco` from the current folder. Only this test reads `QWEN4_RDNA_HSACO_PATH`. The engine does not read it.
