# Qwen4 for Quicksilver

This engine runs the model Qwen4-35B-A3B in `qsrv`, the OpenAI-compatible server of [Quicksilver](https://github.com/quicksilver-ai/quicksilver). It runs on Macs with an M5-family chip, and on AMD GPUs under Linux (see [AMD GPUs (Linux)](#amd-gpus-linux)).

## Run it on a Mac

### What you need

- A Mac with an M5-family chip and macOS 27.2 or newer. On other Macs, and on an older macOS, the engine refuses to start and says why.
- Enough memory for the pack (see [Memory and speed](#memory-and-speed)) and enough disk space for its files (see [Get a model pack](#get-a-model-pack)).

Tested Macs: M5 Ultra with 512 GB (full GPU test suite) and M5 Max with 128 GB (host tests and build). Other M5 Macs are not tested.

### Install

Needs `qsrv` `0.1.5` or newer: run `qpk update -g qsrv` first (or `qpk install -g qsrv` on a fresh setup).

```sh
curl -fsSLO https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh
sh install-qpk.sh
. "$HOME/.local/bin/qpk-env"
qpk install -g qsrv
qpk install -g qwen4
qsrv qwen4
```

The first two commands install `qpk`, the package manager of Quicksilver (`qpk 0.7.5` or newer). The [quickpack README](https://github.com/quicksilver-ai/quicksilver/blob/main/packages/quickpack/README.md#install) explains them. The third makes `qpk` work in the terminal that is already open; in the fish shell, it is `source "$HOME/.local/bin/qpk-env.fish"`. `qpk install -g qsrv` installs `qsrv` and `qpk install -g qwen4` installs the signed, ready-built `qwen4` engine for your user.

If you have `qwen4` `0.1.0` or `0.1.1`, `qpk update` stays below `0.2.0`. After the update of `qsrv`, run `qpk add github:quicksilver-ai/qwen4@^0.2.0` once in your project folder, or `qpk add -g github:quicksilver-ai/qwen4@^0.2.0` if you installed it with `-g`.

`qsrv qwen4` checks the memory of your Mac, offers the largest model pack that fits (`HINT8-E4-P4`, `HINT6-E4-P4`, `HINT5-E3-P4`, or `HINT4-E2-P4`), downloads the pack together with its shared n-gram table and DFlash2 draft model through `qpk` once you confirm, and starts serving. On every later start, `qsrv qwen4` opens the installed pack without downloading again.

To pick a specific pack by name (for example `Qwen4-35B-A3B-HINT8`, `Qwen4-35B-A3B-HINT8-E6-P4`, `Qwen4-35B-A3B-HINT8-E5-P4`, or `Qwen4-35B-A3B-oQ4e-mtp`), install it by its full name with `qpk install -g --weight <name>` (or pass `qsrv qwen4 --variant oq4e` for `oQ4e`). To use a project folder instead of user-wide `-g` installs, run `qpk init && qpk install qwen4` inside the project folder and start `qsrv qwen4` there; to build from source, run `qpk lock --from-source && qpk install` (requires Zig 0.17.1).

### Get a model pack

A pack is a folder with the model weights, the tokenizer and the chat template. Full `HINT8`, six [P4 packs](#the-p4-packs), and the [oQ4e pack](#the-oq4e-pack) are declared as optional weights in `qwen4`'s `quickpack.yaml` so `qpk` can install and verify them automatically (`qpk install -g --weight <name>`). Full `HINT8` and the P4 packs share one separate n-gram table (`NGRAM-HINT4`, zero-LUT HINT4) and one draft model (`Dflash2`); `qpk` installs each once beside the pack and keeps it until the last pack that uses it is uninstalled. The oQ4e pack holds its own table.

#### The P4 packs

In the name of a P4 pack, the first number is the bits of the trunk weights and the number after E is the bits of the experts; `HINT8` uses 8-bit weights throughout. All seven use the 4-bit HINT4 per-layer embedding (n-gram) table (`NGRAM-HINT4`) and the `hint8` variant.

| Download | Hugging Face repository | Revision | Size | `--variant` |
| --- | --- | --- | --- | --- |
| HINT8 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT8](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8) | `33e1953eea1c03cbdd2507a8c7a9e7dcf354733e` | 37.9 GB | `hint8` |
| HINT8-E6-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT8-E6-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8-E6-P4) | `af1a230adad268b7dd09280396f1784ea4eeaa2a` | 31.9 GB | `hint8` |
| HINT8-E5-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT8-E5-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8-E5-P4) | `1a55f0241ae08e93a86e020f49bf0232deb8a4b5` | 27.8 GB | `hint8` |
| HINT8-E4-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4) | `951b82ce2a7571938b63b17fbb8461137d8c3778` | 23.8 GB | `hint8` |
| HINT6-E4-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT6-E4-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT6-E4-P4) | `85c114213158f2c414cfbef60491a881179f28f3` | 23.4 GB | `hint8` |
| HINT5-E3-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT5-E3-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT5-E3-P4) | `0808bea032702fa289858c996fa128a702f09834` | 19.1 GB | `hint8` |
| HINT4-E2-P4 pack | [OpensourceWTF/Qwen4-35B-A3B-HINT4-E2-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT4-E2-P4) | `1cdc99e8daf9b0177284c9a9e5583adc8ac050b2` | 15.3 GB | `hint8` |
| n-gram table | [OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4) | `3693e23751847fdcdd75baa83be232c9b1d72fce` | 12.2 GB | - |

One copy of the n-gram table serves all seven packs. With `qpk install -g --weight Qwen4-35B-A3B-HINT8-E4-P4` (or `qsrv qwen4`), `qpk` installs the pack, the shared n-gram table, and the DFlash2 draft model automatically. If you prefer to download files manually with `hf`, put the n-gram table beside the pack in the same parent folder with exactly the folder name `Qwen4-35B-A3B-NGRAM-HINT4` (or set `MLX_SERVE_QWEN4_NGRAM_TABLE` to a folder path if you keep it somewhere else):

```sh
hf download OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4 --revision 951b82ce2a7571938b63b17fbb8461137d8c3778 \
  --local-dir ~/models/Qwen4-35B-A3B-HINT8-E4-P4
hf download OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4 --revision 3693e23751847fdcdd75baa83be232c9b1d72fce \
  --local-dir ~/models/Qwen4-35B-A3B-NGRAM-HINT4
```

The engine compares the SHA-256 of `ple_ngram_table.json` with the value in the `config.json` of the pack, and refuses to open the pack if they differ.

#### The oQ4e pack

The pack [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) holds its own n-gram table, so it is one download (`qpk install -g --weight Qwen4-35B-A3B-oQ4e-mtp`, or `qsrv qwen4 --variant oq4e`). It ships `tiktoken.model` without `tokenizer.json` or a chat template; `qsrv` reads `tiktoken.model` directly and uses `chat_template.jinja` from the `qwen4` engine package.

```sh
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --revision b2ba2a33a33b9885ec2795ad418bcf54735499d1 \
  --local-dir ~/models/Qwen4-35B-A3B-oQ4e-mtp
qsrv qwen4 --variant oq4e --model ~/models/Qwen4-35B-A3B-oQ4e-mtp --served-model-name qwen4
```

Check the start messages for the line `chat template: chat_template.jinja of the engine package`.

#### The official BF16 pack

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is the unquantized model (113.7 GB). You download it with `hf`; `qpk` does not offer it. It holds its own n-gram table. It has no chat template in the main folder, so `qsrv` uses `chat_template.jinja` of the `qwen4` engine package. No file has to be copied.

```sh
hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --local-dir ~/models/Qwen4-35B-A3B
qsrv --model ~/models/Qwen4-35B-A3B
```

It runs on the `oq4e` route without drafts, and the start line gives the reason. With `qwen4 0.2.1` on an M5 Ultra with 512 GB, one request with a 16K prompt and the automatic context of 262,144 tokens, the peak memory was 112.7 GiB. Macs with less memory are not tested with this pack.

### Start the server

If you installed a pack with `qpk` (or let `qsrv qwen4` download it):

```sh
qsrv qwen4
```

Or point directly at a manually downloaded pack folder:

```sh
qsrv qwen4 --variant hint8 --model ~/models/Qwen4-35B-A3B-HINT8-E4-P4 --served-model-name qwen4
```

The recipe for M5 Macs sets `context: 0` (automatic: picks the largest context that fits available memory up to 262,144 tokens without moving the PLE table to disk or shrinking `prefill_chunk`; pass `--context` explicitly for up to 1,048,576 tokens) and one request at a time; on an M5 Ultra with 512 GB, up to 32. The server listens on `127.0.0.1:8080`. Send a request from another terminal:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello"}],"temperature":0}'
```

Drafts make the output faster. The engine checks each drafted token and keeps only the correct ones. On an M5 Mac, a HINT pack uses the DFlash2 draft model by default (also without `--variant`) if it is inside the pack folder or beside it. `qpk` puts it beside the pack. See [Faster output with a draft model](#faster-output-with-a-draft-model). Without it, the server starts and works without drafts.

By default the server answers one request after the other, except on an M5 Ultra with 512 GB, where it answers up to 32 at the same time. To answer several at the same time, add `--max-concurrent 16`, or another number:

```sh
qsrv --variant hint8 --model ~/models/Qwen4-35B-A3B-HINT8-E4-P4 --served-model-name qwen4 --max-concurrent 16
```

This takes more memory. For speed and peak memory with 1 to 32 requests, see [Memory and speed](#memory-and-speed).

The number is the most requests at the same time, not a promise. The engine first picks the context as for one request, and then runs as many requests as the rest of the memory allows. If these are fewer, it says so. Each request needs room for the whole context, so on a computer with less memory a smaller `--context`, for example `--context 32768`, gives more requests.

This is what the engine plans for the HINT8-E4-P4 pack with the DFlash2 draft model when you start it with `--max-concurrent 32` (calculated, not measured). `qsrv` leaves one eighth of the memory to the rest of the system, at least 4 and at most 32 GiB. What remains is the memory budget, and `--memory-budget-mb` can make it smaller.

| Mac | Memory budget (GiB) | Automatic context (tokens) | Requests with the automatic context | Requests with `--context 32768` |
| ---: | ---: | ---: | ---: | ---: |
| 48 GB | 42 | 131,072 | 1 | 8 |
| 64 GB | 56 | 262,144 | 3 | 27 |
| 96 GB | 84 | 262,144 | 8 | 32 |
| 128 GB | 112 | 262,144 | 14 | 32 |
| 512 GB | 480 | 262,144 | 32 | 32 |

The row for 512 GB uses the options of the recipes for the M5 Ultra with 512 GB, and the other rows use the options of the recipe for all M5 Macs. In the row for 512 GB, the model takes 41.5 GiB when it opens with the automatic context, and 206.9 GiB when the places for all 32 requests are ready.

The engine takes the memory for more requests in blocks, and the first block only when a second request waits. So a large number costs almost no memory as long as requests come one after the other. With a context of 262,144 tokens, a full block has places for 8 requests and takes 42.5 GiB; with 32,768 tokens, it has places for 16 and takes 11.7 GiB.

### Several requests at once

`max_concurrent` is the number of requests that the engine runs at the same time. The default is 1. The recipes for the M5 Ultra with 512 GB set 32 (including `--variant hint8` and `--variant oq4e`). Every other recipe sets 1. To change it, pass `--max-concurrent <n>` to `qsrv`, or set `max_concurrent` under `serve:` in a recipe.

- On a Mac (routes `hint8` and `oq4e`), there is no fixed request cap: the engine fits `max_concurrent` to available memory (or `--memory-budget-mb`) and prints `requested max_concurrent=<n>: fitted to <k> by memory` if reduced. The memory for more than one request is taken when a second request waits for the first time. That request starts when the memory is ready. Decode steps run in balanced groups of up to `group_rows` rows on the `hint8` route (32 by default, 128 in the recipes for the M5 Ultra with 512 GB) and 16 on `oq4e`. On an AMD GPU (routes `rdna_gguf` and `rdna_hint`), the engine runs one request, whatever the value.
- On the `hint8` route, the engine options that start with `group_` set how several requests run together. Set them under `serve.engine_options` in a recipe or with `--engine-options`; [Engine Options](#engine-options-serveengine_options----engine-options) lists them. They do not change a request that runs alone, or the `oq4e` route. For tests, environment variables that start with `MLX_SERVE_QWEN4_GROUP_` override them.
- Each place for a request keeps its own cache for the whole context, so the engine needs more memory for each one.
- On a Mac with the `hint8` route and the DFlash2 draft model, requests that start close together can all use drafts, up to the number in `group_draft_requests`: 32 in the recipes for the M5 Ultra with 512 GB, else 2. Each can be greedy (`temperature` 0) or sampled, with any `top_k` and `top_p`. A request with `logprobs` gets no drafts, and the others keep theirs. While more requests than this number run at the same time, the engine makes no drafts for them, and a request that was left without drafts gets none until its end. With `group_draft_requests: 1`, a request drafts only while it runs alone.
- Additional requests wait in `quickbatch`'s queue until a place is free (no fixed 16-request queue limit; bounded by `qsrv`'s `--max-connections`).

### Memory and speed

Measured on an M5 Ultra with 512 GB, macOS 27.3, `qsrv`, prefill chunk 18,432 tokens (set by its recipe), 16K prompts (17.7K tokens), 1,024 output tokens, cold prefill, greedy sampling (`temperature` 0), average of three prompts, on commit `8abd4134` (`HINT4-E2-P4` plain on `9c7178fb`, same kernels), with the public packs in [Get a model pack](#get-a-model-pack) and the DFlash2 draft model at revision `162f0a55`.

Plain decode (no drafter):

| Pack | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- |
| HINT8-E4-P4 | 19,837 | 174.0 | 0.90 | 6.78 | - | 36.87 |
| HINT8-E5-P4 | 19,696 | 170.5 | 0.90 | 6.90 | - | 40.62 |
| HINT8-E6-P4 | 19,585 | 167.3 | 0.91 | 7.02 | - | 44.37 |
| HINT6-E4-P4 | 19,653 | 162.9 | 0.90 | 7.19 | - | 36.34 |
| HINT5-E3-P4 | 19,708 | 175.5 | 0.90 | 6.73 | - | 32.33 |
| HINT4-E2-P4 | 19,943 | 191.3 | 0.89 | 6.24 | - | 28.78 |
| oQ4e (MTP off) | 14,446 | 187.9 | 1.23 | 6.67 | - | 35.82 |

With DFlash2:

| Pack | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- |
| HINT8-E4-P4 | 19,760 | 275.4 | 0.90 | 4.61 | 56.3 | 37.34 |
| HINT8-E5-P4 | 19,700 | 295.0 | 0.90 | 4.38 | 62.2 | 41.09 |
| HINT8-E6-P4 | 19,586 | 270.0 | 0.91 | 4.70 | 59.4 | 44.84 |
| HINT6-E4-P4 | 19,645 | 277.4 | 0.90 | 4.60 | 61.0 | 36.82 |
| HINT5-E3-P4 | 19,690 | 266.5 | 0.90 | 4.75 | 55.7 | 32.80 |
| HINT4-E2-P4 | 19,958 | 301.6 | 0.89 | 4.30 | 61.0 | 29.25 |

Every pack writes its own text, and drafting speed depends on the text (`HINT4-E2-P4` ranged from 285 to 331 tok/s between prompts), so the drafting rows do not rank the packs.

Several requests at once, with HINT8-E4-P4 and DFlash2, on commit `80f4b790`. All requests start together, each with its own 16K prompt and 1,024 output tokens; `--max-concurrent` is the number of requests, `--context` is 32,768, and everything else comes from the recipe for the M5 Ultra with 512 GB. Cold prefill, greedy sampling, average of three runs:

| Requests | Prefill tok/s, all | Decode tok/s, all | Decode tok/s, each | TTFT, first (s) | TTFT, last (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 19,423 | 275.4 | 275.4 | 0.91 | 0.91 | 4.63 | 56.3 | 37.4 |
| 2 | 19,702 | 347.3 | 162.1 | 0.92 | 1.81 | 7.79 | 49.7 | 38.1 |
| 4 | 19,763 | 474.6 | 104.6 | 0.92 | 3.61 | 12.36 | 60.3 | 39.7 |
| 8 | 19,659 | 723.0 | 73.7 | 0.92 | 7.24 | 19.33 | 53.0 | 42.7 |
| 16 | 19,535 | 1,131.4 | 51.1 | 0.92 | 14.57 | 29.62 | 54.8 | 48.8 |
| 32 | 19,320 | 1,633.6 | 33.0 | 0.93 | 29.50 | 49.85 | 56.1 | 61.0 |

"Decode tok/s, all" counts only the time in which all requests write their answers. The engine reads the prompts one after the other, so the last of 32 requests waits 29.50 s for its first token. Over the whole run, from the start to the last token, 32 requests give 657.3 output tokens per second, and one request gives 221.2. Before version 0.2.2, "Decode tok/s, all" was 275.7, 347.8, 429.9, 601.9, 761.5 and 760.8 for the same numbers of requests.

Only HINT8-E4-P4 is measured with several requests. The recipe uses the same settings for the other HINT packs.

On other Macs, the engine picks the largest supported chunk (512 to 18,432) that leaves 1 GiB of the memory budget or device limit free, so prompt speed depends on available memory. These Macs are not measured yet.

Smaller Macs: the engine can leave the shared 12.2 GB n-gram table on disk and read only the rows that a prompt needs. The engine reads the table through the file cache of macOS, and peak GPU memory does not count the file cache. By default the engine keeps the table in memory if it fits and leaves room to read prompts in chunks of more than 512 tokens. Otherwise the table stays on disk, and the free memory goes to a larger chunk. An example is `HINT4-E2-P4` on a Mac with 32 GB: for a prompt of 16K tokens and an answer of 1,024, we calculate 6.8 s with the table on disk against 7.6 s with the table in memory and chunks of 512 (calculated from runs on an M5 Ultra, not measured on a Mac with 32 GB). Keep the model pack and the table on the internal SSD, or set `ple_mode` to `resident`. To leave the table on disk in any case, add `--engine-options '{"ple_mode":"cached"}'` (see `ple_mode` in [Engine Options](#engine-options-serveengine_options----engine-options)).

## Architecture

The rest of this README is for developers.

Canonical reference implementation of a standalone Quicksilver `qpk` model runner repository for **Qwen4 (`qwen4_moe`, `qwen4_moe_text`, `qwen4_dense`)** on Apple Silicon Metal 4 (NAX). On AMD GPUs under x86_64 Linux, it runs only the Qwen4-35B-A3B MoE model, from GGUF files or from the HINT packs (see [AMD GPUs (Linux)](#amd-gpus-linux)).

For end-to-end model runner KGDAG execution order diagrams, single-base recipe & precision flag rules, and per-group fusion DAG breakdowns (`quant`, `hc`, `ple`, `gdn`, `qsa`, `moe`, `lm_head`), see [docs/kgdag-architecture.md](docs/kgdag-architecture.md).

## Package Ownership & Zero-Vendoring Architecture

- **Zero MLX:** `libqwen4.dylib` exports `qs_engine_plugin_init_v2` (direct `qsrv` copy-out ABI v2) and `qs_model_vtable_v3` with zero `libmlx` / `libmlxc` symbols.
- **Zero Vendoring:** Quicksilver runtime (`quicksilver`, `quickdraft`, `quickgroup_fusion`) and TurboNAX v2 composable NAX/FWHT/attention/GDN/HC/QSA/DFlash2 cores (`davidtai/turbonax`) come as single packages: `quickpack.yaml` names them, and `quickpack.lock` has their exact versions.
- **Build-Time AOT `.metallib` (`rt_jit == 0`, Metal):** Every served Metal KGDAG variant is static and build-time AOT-compiled into ONE `qwen4_served.metallib` from a single capture source (`src/shared/served_capture.zig`); all GPU arenas are prefaulted at load (`qwen4_gpu_prefault_pages_u32`).
- **Four Execution Routes (Fail-Closed Route-Pack Matching):** two Metal routes (`hint8` and `oq4e`, below) and two AMD routes (`rdna_gguf` and `rdna_hint`, see [AMD GPUs (Linux)](#amd-gpus-linux)).
  - **`routes/hint8` (INT8 NAX or HINT4 to HINT6 trunk + HINT2 / HINT3 to HINT6 MoE):** Hadamard-rotated HINT trunk + transient-unpack quantized MoE (peak memory: see [Memory and speed](#memory-and-speed); zero permanently unpacked experts / zero +30.7 GiB cached INT8 copy) + INT8/BF16 QSA + GDN WY prefill & 1-dispatch decode/verify + PLE (`uint64 [pages, 512]`).
  - **`routes/oq4e` (BF16 / oQ4e Affine):** MLX affine (`q4_g64`/BF16) checkpoints; F16 weights are rounded to BF16, F16 scales or biases are refused, except in a Q4-G64 embedding. INT8 only in the sparse attention of prompt steps, once the context passes 2,051 tokens; decode scores the blocks in BF16 up to the largest context (1,048,576 tokens). Zero FWHT-256 + row-invariant Q4-G64 GEMV + composable `PleDecodeQ4G32Store` (`groups/qwen4_model/kernels/ple_gather.qkh.hpp`) streaming sharded Q4-G32/G64 PLE + BF16 attention/QSA/GDN/HC.
  - `src/route.zig` enforces fail-closed route-pack matching: pinning `--variant hint8` on an `oQ4e` pack (or `--variant oq4e` on a HINT pack) refuses cleanly at `open()` before allocating GPU memory.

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

The recipes name every option that chooses a kernel, also where the value is the default of the engine. A comment above each line says what it selects. `qsrv recipe show --engine qwen4` prints the values for your computer and the recipe that sets each one. Ownership stays cleanly separated across three layers: kernel groups (`turbonax_*`, `qwen4_model`) own form legality and within-family tile selectors, backend base recipes (`apple10.yaml`, `rdna4/default.yaml`) hold cross-family kernel choices once per family, and leaf recipes carry only portable serving settings, machine overrides, or route pins. To customize settings in a project without breaking on engine updates, extend the matched recipe in a new `@custom` variant file rather than copying the package recipe under the same name.

`qsrv` auto-discovers `<engine_pkg>/recipes/metal/*.yaml` when invoked with `--engine qwen4`:

```
recipes/metal/default.yaml                      (Apple Silicon base: context=0 (automatic), max_concurrent=1, route: auto)
 ├── recipes/metal/apple10.yaml                 (extends: default — M5 Metal 4 NAX: context=0 (automatic), weight: four P4 packs to choose from, sets draft_model and the hint8 group options)
 │    ├── recipes/metal/apple10-m5-ultra-512.yaml         (extends: apple10 — M5 Ultra 512 GiB, prefill_chunk: 18432, max_concurrent: 32 and four group options)
 │    └── recipes/metal/apple10@hint8.yaml                (extends: apple10 — --variant hint8, pins route: hint8, sets draft_model)
 │         └── recipes/metal/apple10-m5-ultra-512@hint8.yaml (extends: apple10@hint8 — M5 Ultra 512: as apple10-m5-ultra-512 + route=hint8)
 └── recipes/metal/apple10@oq4e.yaml            (extends: default — --variant oq4e, pins route: oq4e, weight: the oQ4e pack; inherits zero hint8 options)
      └── recipes/metal/apple10-m5-ultra-512@oq4e.yaml    (extends: apple10@oq4e — M5 Ultra 512: prefill_chunk=18432, max_concurrent: 32 + route=oq4e)
```

### Faster output with a draft model

A draft model is a small model that guesses the next tokens. Qwen4 checks each guess and keeps only the correct ones. In our tests with prompts of 16K tokens and greedy sampling (`temperature` 0), the text was the same with and without the draft model. With sampling (`temperature` above 0), a seed repeats the text only with the same draft setting and the same `logprobs` setting, and only while the request runs alone. Beside other requests, the text of a seeded request can be different each time. The probabilities of the tokens stay the same.

The recipes for M5 Macs use the draft model [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (0.79 GB, Apache-2.0). It is not part of the model. `qpk` installs it beside each P4 pack. If you download with `hf`, put it into the model folder or beside it, with exactly this folder name:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
  --local-dir /path/to/Qwen4-35B-A3B-HINT8-E4-P4/Qwen4-35B-A3B-Dflash2
qsrv --variant hint8 --model /path/to/Qwen4-35B-A3B-HINT8-E4-P4
```

The start line that contains `qwen4 route=` shows the result:

| Start line | Meaning |
| --- | --- |
| `drafter=dflash2 (<folder>)` | The draft model is in use. |
| `drafter=none (answers slower; hf download RadixArk/Qwen4-35B-A3B-Dflash2)` | The folder is missing. The server works without drafts (slower); the log prints the full download command with the missing folder path. |
| `drafter=none (dflash2: no memory for it; --context 16384 fits)` | The draft model does not fit beside the pack with the context that you set. The server works without drafts (slower). With the smaller context that the line names, it fits. |

If the folder exists but its files are damaged, the server does not start, and the message names the folder. If you keep the draft model in another place, pass its full path: `--engine-options '{"draft_model":"/path/to/Qwen4-35B-A3B-Dflash2"}'`. To turn drafts off, pass `--engine-options '{"draft_model":""}'`.

The draft model takes memory too. If the pack and the draft model do not fit together, the automatic context (`--context 0`) gets smaller, down to 2,048 tokens, to keep the drafts. A context that you set yourself does not change: the server then starts without drafts, and the start line names a context that fits. By our calculation, this is the case for the HINT8-E5-P4 pack on a Mac with 32 GB and `--context 32768`; with 16384 both fit. This is calculated from the planned sizes, not measured on a Mac with 32 GB.

On an M5 Mac it works in the same way without `--variant`. An oQ4e pack does not use this model: it drafts with the MTP head that is in the pack. Without `--variant`, a missing folder is ignored quietly; if the folder exists, the start line notes that the route does not use it.

In a recipe, do not start `draft_model` with `./` or `../`. `qsrv` resolves such a value against the recipe file and does not start if the path is missing.

### Engine Options (`serve.engine_options` / `--engine-options`)

- `route` (`"auto"` | `"hint8"` | `"oq4e"` | `"rdna_gguf"`, default `"auto"`): selects or pins the execution route; refuses mismatched packs fail-closed. `rdna_gguf` (GGUF packs) and `auto`-selected `rdna_hint` (SafeTensors HINT2–8 v2 / HINT8 packs on AMD RDNA) are the AMD routes (see [AMD GPUs (Linux)](#amd-gpus-linux)).
- `prefill_chunk` (integer `>= 0`, default `0`): most prompt tokens read in one step, never more than the active `context`. A larger chunk reads long prompts faster but needs more scratch memory, and a cancelled request stops only at the end of a chunk. With `0` (default) the engine takes the largest size from the active backend's list (512, 2048, 4096, 8192 and 18432 on Metal; AMD `rdna_gguf`: 512, 2048, 4096 and 8192 on `gfx1151`, 512 on `gfx1201`; AMD `rdna_hint`: 512, 2048, 4096 and 8192 on `gfx1151`, 512 and 2048 on `gfx1201`) that leaves 1 GiB of the memory budget free (without a budget: of the device's memory limit; if no limit is known, 2048). It skips a size that the model pack cannot run. With `ple_mode` `auto`, the engine picks the chunk and the place of the PLE table together (see `ple_mode`). An explicit non-zero value in a recipe or option is used as it is. If it does not fit the budget, the load is refused, and on Metal the refusal names a value that fits, if there is one. Different chunk sizes can give different text; with one size, the same prompt always gives the same result. The startup line shows the size in use (`chunk=...`).
- `prefill_router` (`"bf16"` | `"int8"`, default `"bf16"`): expert selection scores while reading the prompt. `int8` is faster with several requests; `bf16` is closer to the unquantized model. `int8` also loads an INT8 copy of each layer's router weights, about 0.5 MiB per layer. Applies to the packs of the `hint8` route (the P4 packs and HINT8); other packs start normally and always use `bf16`. The startup line shows the scores in use (`router=...`).
- `prefill_interleave` (`"balanced"` | `"burst"`, default `"burst"`): what running answers get while new prompts are read. One request alone is the same with both. `burst` reads waiting prompts fast: each piece is as large as `prefill_chunk`, and running answers get one decode step between two prompts and up to eight between two pieces of a longer prompt. So while 16K prompts wait, a running answer gets about one step per second. With `balanced`, running answers get up to about a quarter of the time, and prompts are read in smaller pieces. Prompts of 16K, all tokens per second, `balanced` and `burst`, on an M5 Ultra with HINT8-E4-P4: 16,507 and 19,806 with 4 requests, 15,809 and 19,847 with 8, 14,182 and 19,777 with 16. The startup line shows the mode in use (`prefill_interleave=...`).
- `prompt_reuse` (`true` | `false`, default `true`): keeps the last conversation, so that its next turn reads only the new text and the last 64 to 191 tokens before it. It holds one copy of the recurrent state (32 to 72 MiB, counted in the memory budget). A prompt reuses the copy only when it starts with the kept tokens and has more than 64 tokens after them; otherwise it starts from zero. The first answer is the same as with `false`. A later answer can differ slightly, because the start of its prompt was computed in other steps; that is rounding, not an error. After a turn without drafts, the first drafts of the next turn can be less accurate; the text is not affected. Applies to the Metal routes.
- `ple_mode` (`"auto"` | `"resident"` | `"cached"`, default `"auto"`): where the per-layer embedding (PLE) table lives. `resident` loads all of it into GPU memory (or host memory for `rdna_hint` on a discrete GPU); `cached` leaves it on disk and reads the rows that a prompt needs, which uses less memory but reads long prompts more slowly. `auto` is `cached` in two cases: the whole load plan with the table does not fit the memory budget, or beside the table there is room only for a prefill chunk below 2048 and without it for a larger one. Otherwise it is `resident`. Without a budget it uses the device's memory limit. The log line `qwen4[ple]` shows the mode, the chunk and the reason. The `rdna_gguf` route always loads the table and refuses `cached`.
- `ple_cache_mb` (integer `>= 0`, default `256`): most memory, in MiB, for PLE rows kept in `cached` mode. `0` keeps none.
- `draft_model` (path, default `""`): the DFlash2 draft model folder, relative to the model folder. A plain folder name that is not in the model folder is also looked for beside it. Empty turns DFlash2 off. If the folder is missing, the Metal engine starts without it, but the AMD engine does not start. Only the P4 packs, HINT8, and `rdna_gguf` packs draft with it. With an oQ4e pack, the engine still checks the folder and does not start if the draft model is broken or does not fit the model.
- `drafter_window` (integer `>= 0`, default `0`): cap on the drafter's KV/attention window in tokens. `0` (default) uses the drafter's configured window (`2048` for DFlash2); values from `1` to one below the drafter's block length (`8` for DFlash2) are refused; a smaller allowed value shrinks the drafter window (and on Metal shrinks the DFlash2 ring and `load_bytes` accordingly); a larger value caps at the drafter's configured window. A smaller window gives the drafter less context, so fewer drafts may be accepted, and the text does not change because the target model checks every draft.
- `prefill_precision` (`"auto"` | `"bf16"` | `"int8"`, default `"auto"`): checks the number format for reading the prompt. This option and the next two change nothing: the engine refuses to start if the pack does not run in the format that you name. [The precision flags](docs/kgdag-architecture.md#orthogonal-fail-closed-precision-flags-srcroutezig-engine_options) show which pack runs in which format. On the AMD routes (`rdna_gguf`, `rdna_hint`), `prefill_precision` accepts only `auto`, `kv_cache` accepts `auto` or `bf16`, and `decode_precision` accepts `auto` (plus `q4_0` on `rdna_gguf`).
- `kv_cache` (`"auto"` | `"bf16"`, default `"auto"`): checks the number format of the attention cache.
- `decode_precision` (`"auto"` | `"bf16"` | `"int8"` | `"q4_0"`, default `"auto"`): checks the number format for writing the answer (`q4_0` enables load-time Q4_0 dense repacking on `rdna_gguf`).
- `prompt_logits_dump` (path, default `""`): diagnostic. Writes the prompt logits to this file, but only for requests that ask for prompt log probabilities. The file must be new or empty, and not a symbolic link. An existing file must have mode 0600 or tighter. To turn it off, leave the option out: the engine refuses an empty path.
- `prompt_logits_group` (integer `>= 0`, default `0`): test only, never for a server with users. `0` turns it off, else a value from `2` to `128`. With `prompt_logits_dump` on the `hint8` route, the rows of the file come from decode steps for this many requests, not from the prompt step. It raises `max_concurrent` to this value, because `qsrv --prompt-logits-dump` starts the engine with 1. `group_rows` (or `MLX_SERVE_QWEN4_GROUP_ROWS`) must be at least this value. The startup line says `TEST ONLY`.
- `copy_trace` (`true` | `false`, default `false`): diagnostic. Prints one trace line per prompt-copy round.
- `group_rows` (integer `>= 16`, default `32`): most total rows per multi-request decode step on `hint8`, up to 128 (`oq4e` and single-request `N = 1` are unaffected; `MLX_SERVE_QWEN4_GROUP_ROWS` overrides for tests and is logged at startup when set).
- `group_draft_rows` (integer `>= 16`, default `16`): most total rows per multi-request step with drafts on `hint8`, up to 128 and `<= group_rows` (`MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS` overrides for tests).
- `group_draft_requests` (integer `>= 1`, default `2`): most concurrent requests that may draft together on `hint8`, up to 256 and `<= group_rows` and `<= group_draft_rows`; `1` disables group drafts (`MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS` overrides for tests).
- `group_dense` (`"pieces"` | `"bf16"` | `"int8"`, default `"int8"`): multi-request dense projection kernel family above 12 rows on `hint8` (`MLX_SERVE_QWEN4_GROUP_DENSE=0|1|2` overrides for tests).
- `group_hc` (`true` | `false`, default `true`): single-launch wide hyper-connections from 17 rows on `hint8`, for packs with an 8-bit trunk (`MLX_SERVE_QWEN4_GROUP_HC=0|1` overrides for tests).
- `group_experts` (`"unified"` | `"regdirect"`, default `"regdirect"`): multi-request MoE expert kernel family from 24 rows on `HINT4v2` (`MLX_SERVE_QWEN4_GROUP_EXPERTS=0|1` overrides for tests).
- `group_q2_head` (`true` | `false`, default `false`): wide Q2-G64 + rerank LM head from 16 greedy rows on `hint8` (`MLX_SERVE_QWEN4_GROUP_Q2_HEAD=0|1` overrides for tests).
- `group_gdn_quant` (`true` | `false`, default `false`): fuse GDN F32->INT8 norm-gate quant into W8A8 `out_proj` above 12 rows on `hint8`; requires `group_dense="int8"`. It changes the numerical values compared with `false` (`MLX_SERVE_QWEN4_GROUP_GDN_QUANT=0|1` overrides for tests).
- `group_hc_min_rows` (integer `>= 17`, default `17`): smallest batched decode row count (`17..128`) that switches hyper-connections to the single-launch wide path when `group_hc` is `true` on `hint8`.
- `group_regdirect_min_m` (integer `>= 24`, default `24`): smallest batched decode row count (`24..128`) that switches `HINT4v2` MoE experts to RegDirect when `group_experts` is `"regdirect"` on `hint8`.
- `group_q2_head_min_m` (integer `>= 16`, default `16`): smallest batched greedy row count (`16..128`) that switches the LM head to wide Q2-G64 + rerank when `group_q2_head` is `true` on `hint8`.
- `hint8_unified_max_m` (integer `>= 0`, default `4`): largest row count (`0..4`) that runs Form-2 unified MoE on `HINT8` experts before switching to `HINT8` small-M MoE on `hint8` (applies to single-request decode/verify and batches, and can change floating-point rounding compared with `4`).
- `hint8_fused_router_rows` (string, default `"1,2,4"`): comma-separated unique row counts in `1..4` (empty disables) where `HINT8` unified MoE folds 0-ULP router softmax + top-8 into Stage 1 on `hint8` (applies to single-request decode/verify and batches). Rows above `hint8_unified_max_m` are ignored.
- `packed_fused_router_rows` (string, default `"1,2,3,4,5,6,7,8"`): comma-separated unique row counts in `1..8` (empty disables) where packed HINT (`HINT4L` / `HINT2..6v2`) unified MoE folds 0-ULP router softmax + top-8 into Stage 1 on `hint8` (applies to single-request decode/verify and batches).
- `ngram_table` (path, default `""`): optional external PLE n-gram table directory (relative to `model_dir`; empty uses `config.json` / sibling directory; `MLX_SERVE_QWEN4_NGRAM_TABLE` overrides for tests, relative to CWD). Applies to `hint8`, `oq4e`, and `rdna_hint`.
- `mtp_quant` (`"q4"` | `"bf16"`, default `"q4"`): load-time weight format for in-checkpoint MTP draft heads (`MLX_SERVE_QWEN4_MTP_Q4` overrides for tests). Applies to `hint8` and `oq4e`.
- `mtp_depth` (integer `>= -1`, default `-1`): MTP speculative draft depth (`-1` selects route default: `4` on `oq4e`, `0` on `hint8`; `0` disables MTP drafts; `1..7` pins depth; `MLX_SERVE_QWEN4_MTP_DEPTH` overrides for tests). Applies to `hint8` and `oq4e`.
- `dflash2_bits` (integer `>= 4`, default `4`): load-time weight bits for DFlash2 heavy projections on `hint8`: `4` (Q4-G64) or `16` (BF16; `MLX_SERVE_QWEN4_DFLASH2_BITS` overrides for tests).
- `dflash2_max_draft` (integer `>= 0`, default `0`): most draft tokens per DFlash2 round (`0` uses the drafter `config.json` default; `1..7` pins the cap; `MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT` overrides for tests). Applies to `hint8` and `rdna_gguf`.

A model may have up to 32 end tokens (`eos_token_id` in `config.json` and `generation_config.json`, or the tokenizer of a GGUF file). The engine refuses to open a model with more. A request may add up to 1,024 of its own, and the engine refuses a request with more; with more than 64 in all, drafting still works but is slower.

## Diagnostics, AIR Verification & Safety

- **Slow-Fallback Guard (`src/shared/fallback_guard.zig`):** `MLX_SERVE_QWEN4_FALLBACK_DEBUG=warn|strict|off` (default `warn`). Zero overhead on fast paths; on real-model (`H >= 2048`) slow/generic fallback paths, `warn` logs `qwen4[SLOW_FALLBACK]` once per site and `strict` fails closed with `error.SlowFallbackRefused`.
- **Zero-Overhead Kernel Dispatch Hook (`groups/qwen4_model/src/kernel_hook.zig`):** Compile-time gated via `-Dkernel-debug-hook` (default `false` in `ReleaseFast` → 0 instructions, 0 branches, 0 runtime overhead; when enabled, supports custom test callbacks or `MLX_SERVE_QWEN4_KERNEL_LOG=1|fallback`).
- **Metal 4.0 LLVM AIR Audit (`tools/qwen4_air_check.zig`):** All `qwen4_model` KGDAG shaders compile to Metal 4.0 LLVM AIR with **0 stack allocas** and **0 outlined helpers**, paired with the anti-stub-hook audit (`tests/model_kernel_audit_test.zig`).

## Usage

You need `qpk` and `qsrv` (see [Install](#install)). `qpk install qsrv` needs qpk 0.7.0 or newer.

From a local checkout. `qpk install --no-build` gets the packages that the build needs, in the versions of `quickpack.lock`; without them, `zig build` stops with `no module named 'own_quicksilver_core'`:

```bash
qpk install --no-build
zig build -Doptimize=ReleaseFast install
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib --variant hint8
qsrv recipe show --engine ./zig-out/lib/libqwen4.dylib --variant oq4e
qsrv --engine ./zig-out/lib/libqwen4.dylib --variant hint8 --model /path/to/Qwen4-35B-A3B-HINT8-E4-P4
qsrv --engine ./zig-out/lib/libqwen4.dylib --variant oq4e  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --chat-template ./chat_template.jinja
```

If `--engine` names a library file, `qsrv` does not look for the chat template of this package. The [oQ4e pack](#the-oq4e-pack) has no chat template, so the last command names the file. Without `--engine`, `qsrv` takes the package in the current folder and finds the template itself.

Enable DFlash2 branching-tree drafting or in-checkpoint MTP drafting (supported on `routes/hint8` verify-ready packs; on formats that cannot verify such as `routes/oq4e`, a valid `draft_model` folder opens cleanly without DFlash2 and reports the reason in the startup line, while broken or unreadable draft folders still refuse naming the path). Relative `draft_model` paths are resolved lexically against `model_dir` (through a symlinked model directory, `../` refers to the sibling beside the symlink, not its target):

```bash
qsrv --engine ./zig-out/lib/libqwen4.dylib --variant hint8 \
  --model /path/to/Qwen4-35B-A3B-HINT8-E4-P4 \
  --engine-options '{"draft_model":"/path/to/Qwen4-35B-A3B-Dflash2"}'

MLX_SERVE_QWEN4_MTP_DEPTH=2 \
  qsrv --engine ./zig-out/lib/libqwen4.dylib --variant hint8 --model /path/to/Qwen4-35B-A3B-HINT8-E4-P4
```

On `routes/oq4e`, a pack with an MTP head makes drafts by default. If the engine cannot check drafts for the pack, it starts without drafts, and the startup line gives the reason: `drafter=none (mtp: ...)`. If you set `MLX_SERVE_QWEN4_MTP_DEPTH` above 0 for such a pack, the engine refuses it.

In a `qpk` project folder that holds the engine (see [Install](#install)), `--engine qwen4` resolves the installed dylib and its bundled `recipes/metal/` directory:

```bash
qpk install --frozen && qpk verify
qsrv recipe show --engine qwen4
qsrv --engine qwen4 --model /path/to/Qwen4-35B-A3B-HINT8-E4-P4
```

## AMD GPUs (Linux)

From release `0.2.2` on, `qpk install -g qwen4` installs a ready-built library for AMD GPUs under Linux, with the kernels for `gfx1151` and `gfx1201` in it. To build it yourself, see [Build](#build).

Two routes run Qwen4-35B-A3B on AMD GPUs under x86_64 Linux (`gfx1151` Strix Halo and `gfx1201` Radeon AI PRO R9700):
- **`rdna_gguf`:** reads llama.cpp GGUF model files (e.g. `UD-Q4_K_M`, single or sharded). Supports plain decode, built-in `MTP=3`, external `DFlash-2` (`draft_model`), and opt-in `decode_precision=q4_0`.
- **`rdna_hint`:** reads SafeTensors HINT2–8 v2 and HINT8 packs (`HINT8-E4-P4`, `HINT8-E5-P4`, `HINT8-E6-P4`, `HINT6-E4-P4`, `HINT5-E3-P4`, `HINT4-E2-P4`, plain `HINT8`; refuses `hint4l-g16` experts fail-closed). Uses universal inline INT8 WMMA (`0 B` weight-unpack scratch), built-in `MTP=3` speculative decoding (external `draft_model` is refused by name), and the shared `load_policy` PLE + `prefill_chunk` policy (`ple_mode=auto|resident|cached`, `prefill_chunk` ladder up to `8192` on `gfx1151` and `2048` on `gfx1201`). With `route=auto` (default in the AMD recipes), `qsrv` picks `rdna_gguf` for GGUF packs and `rdna_hint` for SafeTensors HINT2–8 packs automatically.

Dense Qwen4 models do not run on AMD GPUs (see [Model files](#model-files)).

### Tested GPUs

AMD gives each GPU chip a code name, for example `gfx1151`. The build script and the kernel file name use this code.

| GPU | Chip | GPU memory | What was tested |
| --- | --- | --- | --- |
| AMD Strix Halo | `gfx1151` (RDNA 3.5) | Unified memory, shared with the CPU | Serving of the Qwen4-35B-A3B `UD-Q4_K_M` GGUF and of `HINT8-E4-P4` (see [Model files](#model-files)) with `qsrv`. Greedy output was the same on repeated runs. The [GPU test](#run-the-amd-gpu-test) passes. |
| AMD Radeon AI PRO R9700 | `gfx1201` (RDNA 4) | Discrete GPU memory (VRAM) | Serving of the Qwen4-35B-A3B `UD-Q4_K_M` GGUF with `qsrv` (`plain`, built-in `MTP=3`, and `DFlash-2`, with bit-exact greedy parity across all three modes) and of `HINT8-E4-P4`, each on one GPU. `qsrv` does not start yet on a computer with two AMD GPUs. The [GPU test](#run-the-amd-gpu-test) passes. |

The engine starts on `gfx1151` and on the `gfx12` chips. On every `gfx12` chip, it loads the `gfx1201` kernel file. If a `gfx12` chip cannot run that file, the engine refuses to open the model. On any other AMD chip, the engine also refuses to open the model, with a message that starts with `qwen4: GPU device unavailable:`. Only the two GPUs in the table were tested.

### How the engine uses the GPU

The engine talks to the GPU through `libhsa-runtime64.so`, the HSA runtime library of ROCm. HSA (Heterogeneous System Architecture) is the low-level GPU interface that ROCm supplies. The engine does not use the HIP runtime, Vulkan or CUDA.

When the LLVM tools (`clang`, `llvm-mc`, `ld.lld`, `llvm-readelf`) are present at build time (and in the Linux release archive), `libqwen4.so` embeds precompiled AOT HSACO (HSA code object) bundles for both `gfx1151` and `gfx1201`. The engine loads the bundle for your chip when it starts and compiles no GPU code at run time. With `rdna_gguf`, the `qwen4[route_audit]:` start line shows this as `rt_jit=0`.

Quicksilver calls its AMD backend `rdna4`. This backend runs both tested chips, `gfx1151` (RDNA 3.5) included. For this reason, the AMD recipes and the `rdna4` entry in `quickpack.yaml` cover both chips.

The `rdna_hint` route uses only the bundle embedded in `libqwen4.so`. The `rdna_gguf` route resolves the HSACO bundle in strict precedence when it opens a model:

1. A sibling `qwen4_rdna_<chip>.hsaco` beside `libqwen4.so` (explicit operator or dev override; overrides the embedded bundle).
2. The built-in embedded AOT HSACO bundle compiled into `libqwen4.so`.
3. A fallback `qwen4_rdna_<chip>.hsaco` in the model folder (checked only when no sibling file exists and `libqwen4.so` was built without embedded bundles).

If no bundle is found, or the bundle fails ABI verification or does not load on your chip, the engine refuses to open the model. With `rdna_gguf`, the `qwen4[rdna_hsaco]:` start line reports the exact chip, source, size, and SHA-256 (`arch=<chip> source=<sibling|embedded|model_pack> bytes=<N> sha256=<hex>`).

### Requirements

- Linux on x86_64.
- The ROCm runtime, which supplies `libhsa-runtime64.so`.
- Read and write access to `/dev/kfd` and `/dev/dri/renderD*` for the user that runs `qsrv`. ROCm requires this access. Most distributions give it through the `render` group, some through the `video` group.
- `qsrv`, the serving command of Quicksilver. The [Usage](#usage) section also runs `qsrv`. Install it with `qpk install -g qsrv`.

For the ready-built library also:

- glibc 2.31 or newer, as in Ubuntu 20.04 and Debian 11.
- A processor with AVX2 (x86-64-v3): Intel Haswell, AMD Zen, or newer. On an older one, the library refuses to start and says so. Then build from source.

To build from source, you need instead:

- Zig 0.17.1, the version that `build.zig.zon` names.
- `qpk`, and network access for `qpk install`. It downloads the Quicksilver and turbonax packages that `quickpack.lock` names. The build itself needs no network.
- The LLVM tools `clang`, `llvm-mc`, `ld.lld` and `llvm-readelf`, with support for AMD GPU targets. `zig build` uses them to precompile and embed the `gfx1151` and `gfx1201` HSACO bundles into `libqwen4.so`; the standalone HSACO build script uses them too.

Both `zig build` and the standalone HSACO build script use `clang-19` if it is on your `PATH`, otherwise `/opt/rocm/llvm/bin/clang` if present, otherwise `clang` on your `PATH`. They take `llvm-mc`, `ld.lld` and `llvm-readelf` from that same folder, so that all tools come from one toolchain. A tool that is not in that folder comes from your `PATH`. To override this selection for the standalone HSACO build script, set `CLANG`, `LLVM_MC`, `LD_LLD` and `LLVM_READELF` to their paths.

### Model files

Both the `UD-Q4_K_M` GGUF pack and the six [P4 HINT packs](#the-p4-packs) are declared as optional `rdna4` weights in `quickpack.yaml`, so `qsrv qwen4` and `qpk install -g --weight <name>` download and verify them automatically on Linux RDNA:

| Pack | Route | Source | Revision | Size | Strix Halo (128 GiB) | R9700 (32 GiB) |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen4-35B-A3B-UD-Q4_K_M` | `rdna_gguf` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q4_K_M`) | `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` | 35.2 GB | Supported (by its name) | Supported (by its name) |
| `Qwen4-35B-A3B-HINT8-E6-P4` | `rdna_hint` | [OpensourceWTF/Qwen4-35B-A3B-HINT8-E6-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8-E6-P4) | `af1a230adad268b7dd09280396f1784ea4eeaa2a` | 31.9 GB + 12.2 GB PLE | Supported (by its name) | Exceeds 27.88 GiB VRAM ceiling (use `HINT8-E5-P4` or smaller) |
| `Qwen4-35B-A3B-HINT8-E5-P4` | `rdna_hint` | [OpensourceWTF/Qwen4-35B-A3B-HINT8-E5-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8-E5-P4) | `1a55f0241ae08e93a86e020f49bf0232deb8a4b5` | 27.8 GB + 12.2 GB PLE | Supported | Supported (largest HINT pack for R9700; 26.13 GiB VRAM at `chunk=2048`) |
| `Qwen4-35B-A3B-HINT8-E4-P4` | `rdna_hint` | [OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4) | `951b82ce2a7571938b63b17fbb8461137d8c3778` | 23.8 GB + 12.2 GB PLE | Default | Default (22.38 GiB VRAM at `chunk=2048`) |
| `Qwen4-35B-A3B-HINT6-E4-P4` | `rdna_hint` | [OpensourceWTF/Qwen4-35B-A3B-HINT6-E4-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT6-E4-P4) | `85c114213158f2c414cfbef60491a881179f28f3` | 23.4 GB + 12.2 GB PLE | Supported | Supported |
| `Qwen4-35B-A3B-HINT5-E3-P4` | `rdna_hint` | [OpensourceWTF/Qwen4-35B-A3B-HINT5-E3-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT5-E3-P4) | `0808bea032702fa289858c996fa128a702f09834` | 19.1 GB + 12.2 GB PLE | Supported | Supported |
| `Qwen4-35B-A3B-HINT4-E2-P4` | `rdna_hint` | [OpensourceWTF/Qwen4-35B-A3B-HINT4-E2-P4](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT4-E2-P4) | `1cdc99e8daf9b0177284c9a9e5583adc8ac050b2` | 15.3 GB + 12.2 GB PLE | Supported | Supported |

On discrete 32 GiB R9700, `rdna_hint` keeps the 11.33 GiB `NGRAM-HINT4` PLE table in host RAM (`ple_mode=resident` via `.ple_cache`) so `HINT8-E5-P4` through `HINT4-E2-P4` fit cleanly inside R9700's 27.88 GiB VRAM working-set ceiling. `HINT8-E6-P4` (~29.4 GiB VRAM) exceeds that ceiling; use `HINT8-E5-P4` as the largest HINT pack on R9700.

For manual downloads, `Qwen4-35B-A3B-UD-Q4_K_M` is split into two shards (`UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`) and requires the Qwen4 tokenizer and chat template files (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`) in the same folder (`qpk` installs and verifies all of them together).

The `rdna_gguf` route accepts only this model:

- The GGUF metadata must give `general.architecture = "qwen4exp"`.
- The model must be the Qwen4-35B-A3B MoE model. The engine compares the model shape with the fixed shapes of its kernels, and refuses all other shapes.
- The GGUF value `qwen4exp.rope.freq_base` must be `10000000`, as in the original model. The engine refuses another value.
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

Run these commands from the root of this checkout on Linux x86_64 with the LLVM tools installed:

```bash
qpk install --no-build
zig build -Doptimize=ReleaseFast -Dprecompile-metal=false
```

Zig builds for the processor of this computer. With `-Dtarget=x86_64-linux-gnu`, it would build for every x86-64 processor, which is a little slower.

This builds `zig-out/lib/libqwen4.so` and automatically precompiles and embeds the AOT HSACO bundles for both `gfx1151` and `gfx1201` from the kernel packages in `.quickpack/libs` (no Quicksilver checkout or standalone `.hsaco` file is needed).

#### Optional: standalone HSACO override (no LLVM at build time, or custom kernels)

Use this path only if you built `libqwen4.so` on a host without LLVM tools (`-Dprecompile-rdna=false`) or if you are testing modified AMD kernels. `<chip>` is `gfx1151` or `gfx1201` (check `rocminfo` for your GPU's `gfx` name).

1. Get the kernel packages, and make the one kernel that is generated. On a host without `zig`, copy `.quickpack/libs` and the generated file from another computer.

   ```bash
   qpk install --no-build
   zig build rdna-argmax-unit -Dprecompile-metal=false
   ```

2. Build the standalone HSACO file beside `libqwen4.so`. The last argument is the folder that has the packages side by side:

   ```bash
   scripts/build-rdna-hsaco.sh <chip> zig-out/lib/qwen4_rdna_<chip>.hsaco \
     zig-out/share/qs_fus__llm_greedy_argmax_f32.qk.hpp .quickpack/libs
   ```

Only the `rdna_gguf` route reads this file. Because a sibling `zig-out/lib/qwen4_rdna_<chip>.hsaco` takes precedence over the bundle embedded in `libqwen4.so`, **rebuild or delete that sibling file after every engine update** so an older file does not shadow the updated embedded kernels.

### Run

With `qpk` and `qsrv` installed (`qpk install -g qsrv && qpk install -g qwen4`), `qsrv qwen4` selects the matching AMD recipe (`gfx1151-strix-halo` or `gfx1201-r9700`), downloads `Qwen4-35B-A3B-HINT8-E4-P4` once you confirm, and starts serving. To use another supported pack, give its name: `qsrv qwen4 --model Qwen4-35B-A3B-UD-Q4_K_M`. If the pack is not installed, `qsrv` asks before it downloads it.

To run directly from a source checkout against a local model folder:

```bash
qsrv --engine ./zig-out/lib/libqwen4.so --model /path/to/model-dir \
  --context 32768 --max-concurrent 1 --port 8080 --served-model-name qwen4
```

Both the Strix Halo and R9700 recipes use `--context 32768` (see [Recipes](#recipes)).

Check the start messages:

- The start line that contains `qwen4 route=` must show `route=rdna_gguf` (for GGUF) or `route=rdna_hint` (for HINT P4) and `gpu=rdna35-hsa-gfx1151` / `gpu=rdna4-hsa-gfx1201` (or `gpu=rdna-hint*-gfx1151` / `gpu=rdna-hint*-gfx1201`).
- With `rdna_gguf`, a line that starts with `qwen4[rdna_hsaco]:` reports the loaded HSACO bundle source (`source=sibling`, `source=embedded`, or `source=model_pack`), size, and SHA-256.

If ROCm or access to `/dev/kfd` is missing, or the GPU is not `gfx1151` or a `gfx12` chip, the engine refuses to open the model. The message starts with `qwen4: GPU device unavailable:`. In 0.2.2 it may show only an error name and not the reason. Then check that ROCm is installed, that your user has access to `/dev/kfd`, and that `rocminfo` lists a supported chip.

If the `qwen4 route=` line shows `gpu=config-only`, the engine found the GPU when it checked the machine, but could not open it a second time to run the model. In this mode, the engine opens the model but refuses every request, and it prints no `qwen4[route_audit]:` line.

To send a test request from another terminal, use this command. The `model` value must be the name that `--served-model-name` gives.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello"}],"temperature":0}'
```

These engine options (`--engine-options`, one JSON object) apply to the `rdna_gguf` route:

- `route`: the default `auto` selects `rdna_gguf` when the model folder holds `.gguf` files. To pin the route, give `{"route":"rdna_gguf"}`. The engine refuses `hint8` and `oq4e` for a GGUF model folder.
- `draft_model`: the folder of an optional DFlash2 draft model (see [Unified `quickdraft` Speculative Drafting](#unified-quickdraft-speculative-drafting--branching-tree-verification)). This folder holds `config.json` and `model.safetensors`. If it is missing, the server does not start. Give an absolute path or a path relative to the model folder. An empty string turns drafting off. With drafting on, the `qwen4[route_audit]:` line shows `dflash2=dflash2_q8_0`. [Tested GPUs](#tested-gpus) says on which GPU drafting was tested.
- `prefill_chunk`: this route reads the prompt in chunks of up to 8192 tokens on `gfx1151` and up to 512 on `gfx1201`. The engine uses this limit in place of a larger value.
- `prefill_router` does not apply to this route. The engine ignores it. The start line contains `router=bf16`.

This example pins the route and turns on drafting:

```bash
qsrv --engine ./zig-out/lib/libqwen4.so --model /path/to/model-dir \
  --context 32768 --max-concurrent 1 --port 8080 --served-model-name qwen4 \
  --engine-options '{"route":"rdna_gguf","draft_model":"/path/to/draft-model-dir"}'
```

### Recipes

A recipe is a YAML file that gives `qsrv` serving settings for one type of machine (see [Serving Recipes](#purely-declarative-schema-2-serving-recipes-recipesmetal)). The AMD recipes are in `recipes/rdna4/`. Each one targets AMD GPUs on Linux x86_64 and sets `max_concurrent: 1`.

| Recipe | Target | `route` | `context` | `prefill_chunk` | Default `weight` |
| --- | --- | --- | ---: | ---: | --- |
| `recipes/rdna4/default.yaml` | Any AMD GPU with 32-wide wavefronts (`wave32`) | `auto` | 16384 | 512 | — |
| `recipes/rdna4/gfx1151-strix-halo.yaml` | Extends `default`. `gfx1151` with unified memory. | `auto` | 32768 | 0 (auto -> 8192) | `HINT8-E4-P4`, or the next smaller one that fits: `HINT6-E4-P4`, `HINT5-E3-P4`, `HINT4-E2-P4` |
| `recipes/rdna4/gfx1151-strix-halo@hint8.yaml` | Extends `gfx1151-strix-halo`. `--variant hint8`. | `hint8` | 32768 | 0 (auto -> 8192) | `HINT8-E4-P4` |
| `recipes/rdna4/gfx1201-r9700.yaml` | Extends `default`. `gfx1201` with 32 GB discrete VRAM. | `auto` | 32768 | 0 (auto -> 512 GGUF / 2048 HINT) | `HINT8-E4-P4` |
| `recipes/rdna4/gfx1201-r9700@hint8.yaml` | Extends `gfx1201-r9700`. `--variant hint8`. | `hint8` | 32768 | 0 (auto -> 2048) | `HINT8-E4-P4` |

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
