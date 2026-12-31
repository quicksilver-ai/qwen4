# `qwen4` KGDAG Architecture & Fusion Breakdown

Complete architectural reference for the unified Quicksilver Kernel-Group DAG (KGDAG) runner in `quicksilver-ai/qwen4` across **HINT4L**, **HINT8**, and **oQ4e** model packs on Apple Silicon Metal 4 (NAX).

---

## 1. Overview & Unification Invariants

`qwen4` executes **one canonical KGDAG structure per architectural block** (`HC`, `PLE`, `GDN`, `Full-Attn/QSA`, `MoE`, `LM-Head`) across all three served Apple Silicon quantization families (**HINT4L**, **HINT8**, and **oQ4e**). Pack-specific math never forks trunk control flow (`src/routes/forward_dataflow.zig`); instead, `DecoderProfile` (`src/routes/decoder_profile.zig`) resolves block capabilities once per step, and only stateless compile-time hooks (`WeightDecoder`, `ActPrep`, `OutEpilogue`) swap inside each composable TurboNAX / `qwen4_model` core.

All served KGDAG variants — including the **52 served unified graphs** across MoE (7), GDN (19), QSA (13 unified graphs plus the permanent `qsa_attn_gate_mul_quant_prefill_bf16`, which replaces `qsa_attn_gate_epi_quant_i8`), and HC (12) in `davidtai/turbonax#214` (pruned from 76 after dropping 9 redundant MoE RoutePack/Verify graphs replaced by native Form 1/2, 9 dead QSA graphs, 2 dead QSA FC modes, and 6 dead HC `.hint4l` graphs; see [Section 5](#5-served-unified-graph-table-davidtaiturbonax214)) — are statically generated at build time and AOT-compiled into a single `qwen4_served.metallib` (`src/shared/served_capture.zig` -> `tools/qwen4_aot_metallib.zig`) with **`rt_jit == 0`**, **0 LLVM AIR private stack allocas**, **0 outlined helpers**, and **0 runtime integer division/remainder** in hot loops. Every forward step (`prefill`, `decode_batch`, `tree_verify`) and 4-subsystem speculative commit encodes into ONE active Quicksilver `CommandBuffer` (`cmd_bufs == 1`, `host_sync_drains == 0`, with optional non-blocking async CB pipelining across layers).

### Enforced Compile-Time & Runtime Invariants

- **Rule 1 — 0-ULP Row Invariance (`M=1` == `M=2..8`):** Every multi-row decode or speculative-verify instantiation (`M = 2..8`) must produce bit-identical results for every row `m in 0..M-1` compared to running plain `M = 1` decode sequentially. This is enforced as code via `qs_hooks::QsReductionOrder` (13 canonical reduction-order tags in `groups/quant/kernels/quant_decoder_hooks.qkh.hpp`, mirrored by `decoder_hooks.ReductionOrder` in `groups/quant/src/decoder_hooks.zig`), `QsAssertRowInvariantOrder<kM1Order, kMultiRowOrder>`, `QS_ASSERT_ROW_INVARIANT_ORDER`, and `decoder_hooks.assertRowInvariantOrder`.
- **Rule 2 — Strictly Reachable Decode/Verify Widths (`M = 1..8` GDN/QSA/HC Pipelines; Native `M = 1..16` MoE Form 1/2):** Single-owner `QS_QUANT_MAX_DECODE_VERIFY_M == 8u` (`decoder_hooks.MAX_DECODE_VERIFY_M == 8`) caps GDN, QSA, and HC decode/verify KGDAG pipeline specializations strictly to `M = 1..8`. For `M = 9..16`, `encodeDenseSdpaUnified`, `encodeQsaDecodeMergeGate`, `encodeHcL1Unified`, and `encodeHcL2Unified` slice rows into `<= 8`-row chunks in the same command buffer with **zero new pipelines** and **0-ULP per-row identity**. MoE `encodeMoeUnifiedVerify` executes **natively across `M = 2..16`** with zero slicing and zero RoutePack (Form 2 adjacent-row 3-launch `S1 -> MidFwht256 -> S2` on HINT8/HINT4L; Form 1 verbatim 2-launch `nax_bf16.moe_decode` on oQ4e).
- **Rule 3 — Static AOT `.metallib` & Fail-Closed Contracts:** Recipes never override KGDAGs or math order (`tests/recipe_contract_test.zig`). Every runtime dispatch passes through Quicksilver `op_contract` validation (shapes, dtypes, byte alignment, aliasing, and occupancy floors) and binds Metal `[[function_constant]]` pipelines strictly through `fc_pipeline`.

### `DecoderProfile` Quant-Family Hook Matrix (`src/routes/decoder_profile.zig`)

| Architectural Block / Hook Axis | **HINT4L** (`pack = .hint4l`, `route = .hint8`) | **HINT8** (`pack = .hint8`, `route = .hint8`) | **oQ4e** (`pack = .oq4e`, `route = .oq4e`) |
| --- | --- | --- | --- |
| **Trunk Linear Weight Format** | `HINT8-B256F` (`Hint8B256RowDecoder`, `i8` + `f32` block-major scales) | `HINT8-B256F` (`Hint8B256RowDecoder`, `i8` + `f32` block-major scales) | `Affine Q8-G64` (`AffineQ8G64RowDecoder`, `u32` + `bf16` scales/biases) |
| **MoE Routed Experts** | `HINT4L-G16` (`Hint4lG16RowDecoder`, packed `u8` nibbles + `u64` G16 micro-scales + `f32` B256 scales) | `HINT8-B256F` (`Hint8B256RowDecoder`, `i8` + `f32` scales) | `Affine Q4-G64` (`AffineQ4G64RowDecoder`, `u32` + `bf16` scales/biases) |
| **MoE Shared Expert** | `HINT8-B256F` (`i8` + `f32` scales) | `HINT8-B256F` (`i8` + `f32` scales) | `Affine Q8-G128` (`AffineQ8G128RowDecoder`, `u32` + `bf16` scales/biases) |
| **LM-Head & Drafter Shortlist** | `HINT8-B256F` (`Bf16RoundedF32Epilogue`) + `Q2-G64` shortlist | `HINT8-B256F` (`Bf16RoundedF32Epilogue`) + `Q2-G64` shortlist | `Affine Q6-G64` (`AffineQ6G64RowDecoder`, `RowExactStoreBf16AsF32`) + `Q2-G64` shortlist |
| **Decode Activation Prep (`M <= 8`)** | `Fwht256RotActPrep` (SplitMix64 + FWHT-256 -> `bf16`) | `Fwht256RotActPrep` (SplitMix64 + FWHT-256 -> `bf16`) | `Bf16IdentityActPrep` (plain `bf16`, zero rotation) |
| **Prefill Output Epilogue (`M > 8`)** | `Fwht256QuantI8BmEpilogue` (FWHT-256 + symmetric B256F `i8`/`f32`) | `Fwht256QuantI8BmEpilogue` (FWHT-256 + symmetric B256F `i8`/`f32`) | `Bf16IdentityEpilogue` (plain `bf16`, zero INT8 calls) |
| **HC Capability (`hc_kind`)** | `.hint8_nax` (`HcL1UnifiedCore` + `HcL2UnifiedCore` + `encodeHint8Rot`) | `.hint8_nax` (`HcL1UnifiedCore` + `HcL2UnifiedCore` + `encodeHint8Rot`) | `.oq4e_affine_q8` (`HcL1UnifiedCore` + `HcL2UnifiedCore`, no rotation) |
| **PLE Capability (`ple_kind`)** | `.hint8_joined` (`joined_kv` + `PleGateNormConvAddV2` / `Joined+DilatedConv`) | `.hint8_joined` (`joined_kv` + `PleGateNormConvAddV2` / `Joined+DilatedConv`) | `.oq4e_affine_q8` (`PleDecodeQ4G32Store` + `RowExactQ8G64` `key`/`value`) |
| **GDN State & Gate (`gdn_kind`)** | `.hint8_bf16_state` (`bf16` state, `GdnStepSplit4Core` + `GdnNormGateUnifiedCore`) | `.hint8_bf16_state` (`bf16` state, `GdnStepSplit4Core` + `GdnNormGateUnifiedCore`) | `.oq4e_f32_state` (`f32` state, 1-dispatch `GdnOq4eDecodeStepCore` / `Split4` F32) |
| **QSA / Full-Attn (`qsa_kind`)** | `.hint8_joined_qkvi` (`bf16` KV cache, `QsaAttnPrepJoinedDirectKvCore`, `Fwht256*` epilogue) | `.hint8_joined_qkvi` (`bf16` KV cache, `QsaAttnPrepJoinedDirectKvCore`, `Fwht256*` epilogue) | `.oq4e_group4_q8` (`bf16` KV cache, `AttnOq4ePrepQkCore`, `AttnOutBf16Store` epilogue) |
| **Branching Tree Verify (DFlash2)** | Supported (`allowsBranchingTreeVerify() == true`) | Supported (`allowsBranchingTreeVerify() == true`) | Refused fail-closed (linear MTP verify `M=2..8` supported) |

---

## 2. Single-Base Recipe Hierarchy & Orthogonal Precision Flags

Metal serving recipes live in `recipes/metal/*.yaml` (Schema 2). Every base-tier quant variant extends the single Apple10 base (`apple10.yaml`) directly, and the M5 Ultra 512 GiB tier extends each quant variant cleanly (`apple10` -> `apple10@<quant>` -> `apple10-m5-ultra-512@<quant>`), with zero sideways cross-quant chains and zero `@int8`/`@bf16` precision recipes. `@hint4l` exists as an explicit per-quant variant name alongside `@hint8` and `@oq4e` (setting `route: hint8` for HINT4L checkpoints).

All 9 Metal recipes are validated against Quicksilver's `quickdevice.recipes.loadRecipes` + `devmatch.seal` + `selectChain` (`tests/recipe_contract_test.zig`), enforcing `devmatch.seal` Rule 3 compliance:
- Every child repeats all parent `target:` predicates (`vendor: apple`, `os: macos`, `arch: arm64`, `gpu_family: apple10`, `required_features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]`).
- Forbidden keys (`math_order`, `min_*`, `max_*`, `recipe.name`, top-level `options:`) are rejected fail-closed.
- `prefill_chunk: 18432` on all four M5 Ultra 512 GiB recipes is honored verbatim (`route.resolvePrefillChunk` never silently clamps it to a smaller SLC threshold; `det5CoopY2AccOverflowsSlc` is strictly diagnostic).

```mermaid
flowchart LR
    def["default.yaml\nApple Silicon base\ncontext=16384, max_concurrent=1\nroute=auto"]
    a10["apple10.yaml\nextends: default\ngpu_family=apple10, NAX\ncontext=32768"]
    u512["apple10-m5-ultra-512.yaml\nextends: apple10\nmemory_gb=512, unified\nprefill_chunk=18432"]

    h4l["apple10@hint4l.yaml\nextends: apple10\nroute=hint8"]
    h8["apple10@hint8.yaml\nextends: apple10\nroute=hint8"]
    oq["apple10@oq4e.yaml\nextends: apple10\nroute=oq4e"]

    u512_h4l["apple10-m5-ultra-512@hint4l.yaml\nextends: apple10@hint4l\nmemory_gb=512, route=hint8\nprefill_chunk=18432"]
    u512_h8["apple10-m5-ultra-512@hint8.yaml\nextends: apple10@hint8\nmemory_gb=512, route=hint8\nprefill_chunk=18432"]
    u512_oq["apple10-m5-ultra-512@oq4e.yaml\nextends: apple10@oq4e\nmemory_gb=512, route=oq4e\nprefill_chunk=18432"]

    def --> a10
    a10 --> u512
    a10 --> h4l --> u512_h4l
    a10 --> h8 --> u512_h8
    a10 --> oq --> u512_oq
```

### Orthogonal Fail-Closed Precision Flags (`src/route.zig` `ENGINE_OPTIONS`)

Precision selection is decoupled from recipe names via three orthogonal self-registered `ENGINE_OPTIONS` switches validated fail-closed by `DecoderProfile.validatePrecisionOptions` (`src/routes/decoder_profile.zig`). Each non-`auto` value is a **checked fail-closed assertion** of the pack's wired path (alias of `auto`); it never switches a pack to unsupported kernels:

| Option Flag | Valid Schema Choices (Default) | **HINT4L / HINT8** Pack Behavior | **oQ4e** Pack Behavior | Failure Policy |
| --- | --- | --- | --- | --- |
| `prefill_precision` | `"auto"` (default), `"int8"`, `"bf16"` | `auto` / `int8`: wired (FWHT-256 W8A8 NAX). `bf16`: **Refused**. | `auto` / `bf16`: wired (BF16 NAX affine). `int8`: **Refused**. | `error.UnsupportedPrecisionCombination` (never falls back) |
| `kv_cache` | `"auto"` (default), `"bf16"` | `auto` / `bf16`: wired (BF16 KV cache). Other values (incl. `q8_5`): **Refused**. | `auto` / `bf16`: wired (BF16 KV cache). Other values: **Refused**. | Schema/open fail-closed refusal (Q8.5 KV not wired yet) |
| `decode_precision` | `"auto"` (default), `"int8"`, `"bf16"` | `auto` / `int8`: wired (FWHT-256 NAX / HINT4L). `bf16`: **Refused**. | `auto` / `bf16`: wired (Row-exact affine Q4/Q6/Q8). `int8`: **Refused**. | `error.UnsupportedPrecisionCombination` (never falls back) |

All engine options with their values and defaults: [Engine Options](../README.md#engine-options-serveengine_options----engine-options) in the README. A host test compares that list with `ENGINE_OPTIONS`.

### `qsrv` Usage Examples

```bash
# Auto-select recipe and route from the model pack (canonical defaults: all precision flags = auto)
qsrv --engine qwen4 --model /path/to/Qwen4-35B-A3B-HINT4L

# Pin a quant recipe variant and explicitly assert orthogonal precision flags
qsrv --engine qwen4 --variant hint4l --model /path/to/Qwen4-35B-A3B-HINT4L \
  --engine-options '{"prefill_precision":"int8","kv_cache":"bf16","decode_precision":"int8"}'

# oQ4e pack with explicit BF16 precision flags and custom chunk size
qsrv --engine qwen4 --variant oq4e --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --engine-options '{"prefill_precision":"bf16","kv_cache":"bf16","decode_precision":"bf16","prefill_chunk":18432}'

# Fail-closed example: rejected immediately at open() before allocating GPU arenas
qsrv --engine qwen4 --variant oq4e --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --engine-options '{"prefill_precision":"int8"}'
```

---

## 3. Full Model Runner KGDAG Execution Order

Qwen4-35B-A3B comprises **40 transformer layers** (`30` Gated DeltaNet linear-attention layers + `10` Full-Attention / QSA layers, repeating a 3:1 GDN:Full-Attn pattern) operating on a **4-stream Hyper-Connections residual highway (`H = 4 x 2048 = 8192`)**, with Per-Layer Embedding (**PLE**) injection immediately preceding Layer 1's pre-attention HC read.

`encodeForwardStepIntoEncoder` (`src/routes/forward_dataflow.zig`) drives every step through 8 unified block helpers (`encodeBlockPle`, `encodeBlockHcRead`, `encodeBlockGdn`, `encodeBlockFullAttn`, `encodeBlockPostAttnHcRead`, `encodeBlockMoe`, `encodeBlockHcWrite`, `encodeFinalLmHead`) with deferred HC residual writes folded directly into the next block's L1 HC read.

```mermaid
flowchart TD
    IN["Input Tokens [M]\nHost u32 or GPU i32 (Speculative Chained CB)"]
    EMB["Token Embed + Stream Replicate\nH_cur = [M, 4, 2048] bf16\n(Affine Q8-G64 EmbedGather or BF16 TakeTile)"]
    ROPE["GPU Exact RoPE Angle Table\nqs_rope_mlx_f32 [M, 64] f32\n(Tree mode: depth-table + RowGatherF32)"]

    subgraph LAYER["Per-Layer Trunk Loop (li = 0 .. 39)"]
        direction TB
        PLE{"Layer == 1\n(Has PLE)?"}
        PLE_BLK["encodeBlockPle\nPleGatherCore -> joined_kv ->\nPleGateNormConvAddV2 (prefill) |\nPleGateNormJoined + PleDilatedConvAdd / PleTreeConvAddCore"]
        HC_PRE["encodeBlockHcRead (Pre-Mixer)\nHcL1UnifiedCore (fuses prev Post-MoE HC Write)\n-> HcL2UnifiedCore [-> encodeHint8Rot on HINT8/4L]"]
        MIX_SEL{"Layer Type\n(30 GDN vs 10 Full)"}
        GDN_BLK["encodeBlockGdn (30 Layers)\nin_proj_qkvzab ->\nDecode/Verify: GdnStepSplit4Core + GdnNormGateUnifiedCore\n  (or oQ4e 1-disp GdnOq4eDecodeStepCore)\nPrefill: GdnWyPrepV6Core -> GdnWyStateOutV6Dv8Core -> NormGate\n-> out_proj"]
        ATTN_BLK["encodeBlockFullAttn (10 Layers)\nqkvi / Group4 Q8 proj -> Prep + Direct KV Write ->\nDense (kv_pos <= 2051): AttnDenseSdpaUnifiedChains + Combine\nSparse (kv_pos >= 2052): PoolKPrepWithTail -> Score/Select\n  -> QsaDecodeParts -> QsaDecodeMergeGate\n-> o_proj"]
        HC_POST["encodeBlockPostAttnHcRead (Pre-MoE)\nHcL1UnifiedCore (fuses Mixer HC Write)\n-> HcL2UnifiedCore [-> encodeHint8Rot on HINT8/4L]"]
        MOE_BLK["encodeBlockMoe (40 Layers)\nRouter (RowExactBf16Gemv / MoeRotRouterGateEk)\nMoeServingPolicy: HINT4L M=1..16 & HINT8 M=1..4 Form 2 (S1->MidFwht256->S2)\nHINT8 M=5..16: served Hint8MoeDecodeS1/S2 | oQ4e M=1..16 Form 1"]
        DEFER["Defer Post-MoE HC Write\nh_nxt = h_cur + br_out * inj_cur\n(fused into next layer HC L1 or final_mixer)"]

        PLE -- "Yes (li == 1)" --> PLE_BLK --> HC_PRE
        PLE -- "No" --> HC_PRE
        HC_PRE --> MIX_SEL
        MIX_SEL -- "GDN (30L)" --> GDN_BLK --> HC_POST
        MIX_SEL -- "Full-Attn/QSA (10L)" --> ATTN_BLK --> HC_POST
        HC_POST --> MOE_BLK --> DEFER
    end

    FINAL_HC["Final Hyper-Connection Mixer (final_mixer)\nFuses Layer 39 Post-MoE HC Write + Stream Reduce\n-> mix_final [1 or M, 2048] bf16"]
    LM["encodeFinalLmHead\noQ4e: RowExactQ6G64 (direct F32)\nHINT8/4L: HINT8 direct F32 (Bf16RoundedF32Epilogue)\nDrafters: Q2-G64 Shortlist + Top-32/16 Rerank"]
    OUT["Sampler / Speculative Verify & 1-CB 4-Subsystem Commit\nMTP (linear depth 1..7) | DFlash2 (tree W=3..8) | .copy Prompt Lookup"]

    IN --> EMB --> ROPE --> PLE
    DEFER -- "Next layer (li + 1)" --> PLE
    DEFER -- "After li == 39" --> FINAL_HC --> LM --> OUT
```

### Execution Regime Breakdown

| Regime | Row Width (`M`) | HC Path | PLE Path (Layer 1) | GDN Path (30L) | Full-Attn / QSA Path (10L) | MoE Path (40L) | LM-Head & Async CB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Plain Decode** | `M = 1` | `HcL1Unified` + `HcL2Unified` (`+ Hint8Rot` on HINT) | `PleGateNormJoined` + `PleDilatedConvAdd` | HINT: `GdnStepSplit4` + `NormGate`; oQ4e: 1-disp `GdnOq4eDecodeStep` | Dense (`<= 2051`): `DenseSdpaUnified`; Sparse (`>= 2052`): `PoolKTail` (`n_new > 0`) / `copyStrided` (`n_new == 0`) + `Score/Select` + `DecodeParts` + oQ4e `MergeGate` / HINT `DecodeMerge` + `AttnGateMulRot` | `MoeUnifiedDecodeS1` `[+ MidFwht256]` + `DecodeS2Wsum` | Full logits (`M=1` direct F32); async flush after L0 + L19 (3 CBs) |
| **Speculative Verify (Linear & DFlash2 Tree)** | `M = 2..8` (Rule 2 cap; strictly read-only) | `HcL1Unified` + `HcL2Unified` (`BM=2..8` FC) | Linear: `Joined + DilatedConv`; Tree: `Joined + PleTreeConvAddCore` | `GdnStepSplit4` (`VerifyFusedAbLinear` or `VerifyFusedAbTree` w/ `TreeKeptBank`) + replay prework | Dense: `QsaServingPolicy` HINT rule (`rows==5` or `rows in 2..4 && kv_pos<800` -> `DenseSdpaTreeD256` + `AttnGateEpi`; `1`, `6..8`, `2..4 >= 800` -> `DenseSdpaUnified`); oQ4e always `DenseSdpaUnified`. Sparse: `Score/Select` + `QsaTreeDecSoloMultiq` / `DecodeParts` + `MergeGate` | `MoeServingPolicy`: HINT4L `M=2..8` & HINT8 `M=2..4` Form 2 3-launch `S1 -> MidFwht256 -> S2`; HINT8 `M=5..8` served `Hint8MoeDecodeS1/S2`; oQ4e `M=2..8` Form 1 verbatim 2-launch `nax_bf16.moe_decode` (0-ULP == `M=1`) | All `M` rows direct F32; followed by 1-CB atomic 4-subsystem commit |
| **Short Prefill** | `M = 9..64` | `HcL1Unified` + `HcL2Unified` (`<=8`-row slices for `M <= 16` / `HC_DEC_MAX_M`) / Prefill HC | `PleGateNormJoined` + `PleDilatedConvAdd` (`M <= 64`) | `GdnWyPrepV6Core` -> `GdnWyStateOutV6Dv8Core` -> `GdnNormGateUnified` | `M = 9..16` (oQ4e): `<=8`-row unified `DenseSdpaUnified` / `MergeGate` slices; `M = 9..12` (HINT): `main` dense SDPA + `AttnGateMulRot` (`rows > 8` rule); `M >= 13/17`: prefill QSA -> `AttnGateEpilogueUnified` | `M = 9..16`: oQ4e Form 1 & HINT4L Form 2 native `encodeMoeUnifiedVerify`; HINT8 `M = 9..16` served `Hint8MoeDecodeS1/S2` + `encodeGemv` shared; above `16`: HINT4L inline `ko32_f2`/`ko64_f1` or transient unpack, HINT8 `CoopB256`, oQ4e `CompactQ4G64` | Last row only (`lm_rows = 1`, zero wasted `M-1` vocab compute) |
| **Long Prefill** | `M > 64` (up to `prefill_chunk = 18432`) | Prefill HC (`HcUpMixPrefill` / `HcAffineQ8G64Prefill`) | Cold & Cont: `PleGateNormConvAddV2` (+ 9-row head repair when `has_prev`) | `GdnWyPrepV6Core` (`BT=64`) -> `GdnWyStateOutV6Dv8Core` (`DV_SPLIT=8`) -> `GdnNormGateUnified` (`RPS=4`) | Prefill QKV prep -> NAX INT8/BF16 Sparse QSA (tiled score/select + paired NAX) -> `AttnGateEpilogueUnified` (`RPT=8`) | HINT4L overlapped split-2 unpack + `CoopB256` + `DET5`; oQ4e `NaxBf16MoeCompactQ4G64Core` | Last row only (`lm_rows = 1`); 2-CB async flush after L3 |

---

## 4. Per-Group Fusion DAG Breakdowns

### 4.1 Quant Decoder & Epilogue Hooks (`groups/quant`)

`groups/quant/kernels/quant_decoder_hooks.qkh.hpp` and `groups/quant/src/decoder_hooks.zig` provide the single-owner stateless hook layer shared by every block core (`hc`, `gdn`, `qsa`, `nax_int8`, `lm_head`). Only the **7 strictly served** weight formats exist (zero dead hooks; `Q4-G32` is PLE table gather only via `PleGatherCore`).

```mermaid
flowchart LR
    subgraph WD["7 Served WeightDecoder Hooks (qs_hooks)"]
        W1["Hint8B256RowDecoder / Hint8B256RmRowDecoder\n8b i8, GS=256, F32 scale, Rot"]
        W2["Hint4lG16RowDecoder / Hint4lG16BmRowDecoder\n4b u8 + u64 G16 mscales + F32 scale, Rot"]
        W3["AffineQ2G64RowDecoder\n2b u32, GS=64, BF16 s/b (LM shortlist)"]
        W4["AffineQ4G64RowDecoder\n4b u32, GS=64, BF16 s/b (MoE routed)"]
        W5["AffineQ6G64RowDecoder\n6b u32, GS=64, BF16 s/b (LM-Head)"]
        W6["AffineQ8G64RowDecoder\n8b u32, GS=64, BF16 s/b (Trunk dense)"]
        W7["AffineQ8G128RowDecoder\n8b u32, GS=128, BF16 s/b (MoE shared)"]
    end

    subgraph AP["2 ActPrep Hooks"]
        A1["Bf16IdentityActPrep\nuint4 8xBF16 -> F32"]
        A2["Fwht256RotActPrep\nSplitMix64 + FWHT-256 (* 0.0625)"]
    end

    RULE["Rule 1 + Rule 2 Guards\nQsReductionOrder (13 tags)\nQS_ASSERT_ROW_INVARIANT_ORDER\nMAX_DECODE_VERIFY_M == 8"]

    CORE["Block Core (MapCore / MatmulCore)\nHC | GDN | QSA | MoE | LM-Head"]

    subgraph EPI["5 OutEpilogue Hooks"]
        E1["Bf16IdentityEpilogue\nF32 -> BF16 RNE"]
        E2["Bf16RoundedF32Epilogue\nfloat(bfloat(acc)) -> F32"]
        E3["Fwht256RotEpilogue\nSplitMix64 + FWHT-256 -> BF16"]
        E4["Fwht256QuantI8BmEpilogue\nFWHT-256 + B256F i8 + BM F32 scale"]
        E5["Fwht256QuantI8RmEpilogue\nFWHT-256 + B256F i8 + RM F32 scale"]
    end

    WD --> RULE --> CORE
    AP --> CORE
    CORE --> EPI
```

| Hook / Core Component | Role & Served Consumers | Weight / Scale Operands | `QsReductionOrder` Tag(s) | Grid / TG / SMEM |
| --- | --- | --- | --- | --- |
| `Hint8B256RowDecoder` / `Hint8B256RmRowDecoder` | HINT8 trunk, HC, GDN, QSA, MoE shared/routed | `w_q [i8]`, `w_s [f32]` (`GS=256`, BM or RM) | `kHint8B256Lane16F32`, `kHint8B256Lane8F32`, `kHint4lSharedI8SimdSum` | Inlined in core (`0 B` hook overhead) |
| `Hint4lG16RowDecoder` / `Hint4lG16BmRowDecoder` | HINT4L routed MoE Stage-1/Stage-2 (`qs_hint4_lut_g16[256]`) | `w_q [u8]`, `w_ms [u64]`, `w_s [f32]` (`GS=256, sub=16`) | `kHint4lG16B256F32` | Inlined in core (`0 B` hook overhead) |
| `AffineQ2G64RowDecoder` | Load-time quantized LM-Head shortlist (`Q2LmHeadCore`) | `w_q [u32]`, `w_s [bf16]`, `w_b [bf16]` (`GS=64`) | `kAffineG64Quad32` | Inlined in core (`0 B` hook overhead) |
| `AffineQ4G64RowDecoder` | oQ4e `switch_mlp` + MTP `switch_mlp` | `w_q [u32]`, `w_s [bf16]`, `w_b [bf16]` (`GS=64`) | `kAffineG64Quad32` | Inlined in core (`0 B` hook overhead) |
| `AffineQ6G64RowDecoder` | oQ4e `lm_head` (`248320 x 2048`) | `w_q [u32]`, `w_s [bf16]`, `w_b [bf16]` (`GS=64`) | `kAffineG64Quad32` | Inlined in core (`0 B` hook overhead) |
| `AffineQ8G64RowDecoder` | oQ4e embed, HC, GDN, Full-Attn, PLE, MTP dense | `w_q [u32]`, `w_s [bf16]`, `w_b [bf16]` (`GS=64`) | `kAffineG64Quad32` | Inlined in core (`0 B` hook overhead) |
| `AffineQ8G128RowDecoder` | oQ4e `shared_expert` + MTP `shared_expert` | `w_q [u32]`, `w_s [bf16]`, `w_b [bf16]` (`GS=128`) | `kAffineG128Quad32` | Inlined in core (`0 B` hook overhead) |
| `Fwht256RotEpilogue` / `Fwht256QuantI8{Bm,Rm}Epilogue` | Reuses `fwht_butterfly.qkh.hpp` + `tnx_sign_mask8_lut` + `qs_nonfinite.h` (`floor_s = 1e-20f`) | `x_rot [bf16]` or `x_q [i8], x_s [f32]` | Block-local 32-lane butterfly (`H=256`) | Standalone `encodeHint8Rot`: `(K/256, M, 1)`, TG `32`, `0 B` SMEM |

---

### 4.2 Hyper-Connections (`groups/hc`)

`groups/hc/kernels/hc_unified_core.qkh.hpp` (`groups/hc/src/unified_graphs.zig`, `hc_unified.zig`) unifies Hyper-Connection Launch 1 and Launch 2 across **HINT8**, **HINT4L**, and **oQ4e** into **12 served static KGDAG graphs** (8 L1 + 4 L2, pruned from 18 by dropping the 6 dead `.hint4l` HC graphs because all 81 HC blocks on disk are INT8 — both **HINT8** and **HINT4L** share the 6 `hint8` graphs), specialized over `BM = 1..8` (`grid.z == 1`) via static Metal function constant `tnx_fc_hc_unified_rows [[function_constant(0)]]`. For short-prompt widths `M = 9..16` (and up to `HC_DEC_MAX_M`), `encodeHcL1Unified` and `encodeHcL2Unified` slice rows into `<= 8`-row chunks inside the same command buffer with zero new pipelines and 0-ULP per-row identity.

- **Fused Deferred Residual Write (L1):** `HcL1UnifiedCore` optionally folds the previous block's residual write (`h_next = h_in + prev_out * prev_inj`) directly into stream loading, computes per-stream RMSNorm (`n4`), and evaluates the 4-way split `down` (`8192 -> 256`) and `inject` (`8192 -> 4`) partial dot products into `down_part` / `inj_part` (`parts [M, 4, 260]` on oQ4e).
- **Hoisted Unpack & `BM = 1..4` `xnv` Preload (L2):** `HcL2UnifiedCore` reduces L1 partials + SiLU into `act_tg[8 * 256]` (`4,096 B` SMEM, zero `qw[NO * 33]` SMEM staging), hoists `up` weight loads and `char4 -> float4` unpacks outside the row loop across all `BM = 1..8` rows, and uses compile-time FC-folded pre-barrier `n4` prefetch (`xnv0..xnv3`) for `BM = 1..4` while switching to on-demand epilogue loads for `BM = 5..8` to stay below the AGX register-pressure occupancy cliff.
- **Why FWHT-256 Is Decoupled on HINT8/HINT4L (`encodeHint8Rot`):** `HcL2UnifiedCore` runs at **128 TGs** (16 output columns/TG) to saturate full GPU DRAM bandwidth while streaming the 2 MiB `up_w` matrix. Fusing a 256-point FWHT across `mixed [M, 2048]` inside L2 would require grouping 256 output columns per TG, collapsing the GEMV grid from **128 TGs down to 8 TGs** and starving ~90% of an 80-core GPU during the weight read. Keeping `HcL2UnifiedCore` at 128 TGs writes only `4 KiB` (`M = 1`) of `mixed` directly into SLC, which the decoupled `encodeHint8Rot` reads at SLC speed in a few microseconds.

```mermaid
flowchart LR
    H_IN["h_in [M, 4, 2048]\n+ optional prev_out, prev_inj"]
    L1["HcL1UnifiedCore\nGrid: 128 or 132 TGs, TG=256\nSMEM: 4,160 B (red[16] + stage[2048])\nHooks: Hint8 (HINT8 & HINT4L) | AffineQ8G64 (oQ4e)\nFused Write + RMSNorm + Down/Inj Partials"]
    BAR1["Buffer Barrier\nn4 [M,4,2048] + down_part + inj_part"]
    L2["HcL2UnifiedCore (u2v Register Shuffle)\nGrid: 128 TGs, TG=256, SMEM: 4,096 B\nHoisted unpack + BM=1..4 xnv preload\nSiLU + Up-Proj + Sigmoid Mix -> mixed, inj"]
    SPLIT{"Quant Family"}
    OQ_OUT["oQ4e Output\nmixed [M, 2048] bf16\n(2 dispatches total)"]
    ROT["encodeHint8Rot (SLC-resident mixed)\nGrid: (8, M, 1), TG=32, SMEM: 0 B\nSplitMix64 + FWHT-256 -> mixed_rot bf16"]

    H_IN --> L1 --> BAR1 --> L2 --> SPLIT
    SPLIT -- "oQ4e" --> OQ_OUT
    SPLIT -- "HINT8 / HINT4L" --> ROT
```

| Core / Kernel | Served Graphs / Variants | Grid (`BM = 1..8`) | Threadgroup | Static SMEM | `QsReductionOrder` / Notes |
| --- | --- | --- | --- | --- | --- |
| `HcL1UnifiedCore` (HINT8 & HINT4L) | `hc_unified_l1_hint8{,_write}_{noinj,inj}` (4 graphs; shared by both HINT8 & HINT4L) | `(132, 1, 1)` (4 stream + 128 down TGs) | `(256, 1, 1)` | `4,160 B` | `kHcHintL1B256Simd32`; all 81 HC blocks are INT8 on disk; FC slot 0 = `m_rows` |
| `HcL1UnifiedCore` (oQ4e Q8-G64) | `hc_unified_l1_q8g64{,_write}_{noinj,inj}` (4 graphs) | `(128, 1, 1)` no-inj / `(132, 1, 1)` inj | `(256, 1, 1)` | `4,160 B` | `kHcAffineL1G64Simd32`; exact MLX bf16 intermediate write rounding |
| `HcL2UnifiedCore` (HINT8 & HINT4L) | `hc_unified_l2_hint8_{noinj,inj}` (2 graphs; shared by both HINT8 & HINT4L) | `(128, 1, 1)` (16 cols/TG) | `(256, 1, 1)` | `4,096 B` | `kHcHintL2U2vXor12Xor48`; hoisted unpack; `BM=1..4` `xnv` preload |
| `HcL2UnifiedCore` (oQ4e Q8-G64) | `hc_unified_l2_q8g64_{noinj,inj}` (2 unspecialized graphs; zero FC slots) | `(1, 256, M)` (`256` TGs/row, 8 hidden cols x 4 streams/TG; `M=9..16` splits `8 + (M-8)`) | `(256, 1, 1)` | `4,736 B` | `kHcAffineL2U2vSeq32Xor48`; right-sized `q[32*33]` (`acts[256]` bf16 + `q[32*33]` f32, 1 hidden col/warp, 4-way parallel stream loads, left-to-right `c=0..31` shuffle sum) |
| `Hint8RotCore` (`encodeHint8Rot`) | Decoupled HINT8/HINT4L post-L2 rotation | `(8, M, 1)` (`K/256`) | `(32, 1, 1)` | `0 B` | Reads `4 KiB * M` `mixed` from SLC without starving L2 GEMV |
| Prefill HC Cores (`M > 64`) | `HcUpMixPrefillFromHCore` / `HcAffineQ8G64Prefill{Norm,UpMix}Core` | Tiled over `M` | `(256, 1, 1)` | `<= 16 KiB` | Hooks reserved for `HcPrefillUpMixQuantB256Store` & `HcAffineQ8PrefillSiluActLoader` |

---

### 4.3 Per-Layer Embeddings (`PLE`, Layer 1)

Layer 1 injects token n-gram Per-Layer Embeddings (`k_size = 4`, `dilation = 3`, rolling `STATE_LEN = 9`, `HC * H = 8192`) immediately before Layer 1's pre-attention HC read (`encodeBlockPle` in `src/routes/forward_dataflow.zig`, kernels in `groups/qwen4_model/kernels/ple_*.qkh.hpp` and `groups/hc/kernels/ple_core.qkh.hpp`).

- **Table Gather & Storage Modes (`ple_mode`):** In `resident` mode, `PleGatherCore` (`BF16`, `HINT4L`, `HINT4XL`, or `PleDecodeQ4G32Store` on oQ4e) gathers n-gram hashed rows directly on GPU. In `cached` mode, rows are read from disk into a bounded LRU (`ple_cache_mb`) and overlapped asynchronously across prefill chunks (`ple_prefetch_buf`).
- **Bypassed-PLE Disk-Prefetch Safety:** `MetalExecutor.runForwardStepWithLookahead` (`src/metal_executor.zig`) overlaps chunk `i+1`'s `.cached` PLE disk gather with chunk `i`'s GPU execution. To prevent stale or mismatched prefetches across cancellations, slot resets, or non-matching continuations, `takeMatchingChunkPlePrefetch` strictly validates `(slot, expected_kv_pos, tokens, prev_ctx)` before consuming `ple_prefetch_buf`, and `discardPendingChunkPlePrefetch` drains `pd.waitGatherAsync()` on every return, error (`errdefer`), slot reset, or teardown so host buffers are always quiescent.
- **Cold & Continuation Prefill (`PleGateNormConvAddV2Core`):** On cold chunks (`!has_prev`, `M >= 64`), `joined_kv` (`[M, 10240]`) feeds `PleGateNormConvAddV2Core` in ONE fused dispatch (folding Layer 0's deferred post-MLP HC write and writing `new_state` directly into `slot_state.ple_conv_state`). On continuation chunks (`has_prev && M > 64`), `PleGateNormConvAddV2Core` runs across all `M` rows (exact for `t in 9..M-1` and `new_state`), followed by a tiny 9-row (`STATE_LEN`) head repair via already-AOT-captured `PleGateNormJoinedCore` + `PleDilatedConvAddCore(prev_state)`, eliminating the 17-dispatch generic fallback.
- **Decode & Verify (`M = 1..8`, up to `64`):** Uses `joined_kv` -> `PleGateNormJoinedCore` -> `PleDilatedConvAddCore` (linear decode/verify) or `PleTreeConvAddCore` (0-alloca branching-tree verify with `tree_ple_taps` over `ple_conv_cat`).

```mermaid
flowchart LR
    TOK["Tokens + NgramHash\n(Resident GPU or Cached Disk Prefetch)"]
    GATH["PleGatherCore\nBF16 | HINT4L | HINT4XL | PleDecodeQ4G32Store\n(Skipped if pregathered_host valid)"]
    PROJ["PLE Projection\nHINT8/4L: joined_kv [M, 10240]\noQ4e: RowExactQ8G64 key_proj + value_proj"]
    REG{"Step Regime"}

    V2["Prefill (M >= 64)\nPleGateNormConvAddV2Core\nFuses L0 HC Write + Gate + Norm + Conv + Add\n(Cont chunk: + 9-row Joined+DilatedConv head repair)"]
    LIN["Decode / Linear Verify (M = 1..64)\nPleGateNormJoinedCore\n-> PleDilatedConvAddCore (prev_state)"]
    TREE["DFlash2 Tree Verify (W = 3..8)\nPleGateNormJoinedCore\n-> concat(prev, gvn) -> PleTreeConvAddCore"]
    OUT["Updated H_cur [M, 4, 2048]\n+ Rolling ple_conv_state [1, 9, 8192]"]

    TOK --> GATH --> PROJ --> REG
    REG -- "Prefill (M >= 64)" --> V2 --> OUT
    REG -- "Linear (M = 1..64)" --> LIN --> OUT
    REG -- "Branching Tree" --> TREE --> OUT
```

| Core / Kernel | Role & Regime | Grid | Threadgroup | Static SMEM | Notes |
| --- | --- | --- | --- | --- | --- |
| `PleGatherCore` (`groups/qwen4_model`) | GPU n-gram PLE row gather (`BF16`/`HINT4L`/`HINT4XL`/`PleDecodeQ4G32Store`) | `(ceilDiv(dim, 256), M, 1)` | `(256, 1, 1)` | `0 B` | Skipped when `pregathered_host` hits validated `.cached` prefetch |
| `PleGateNormConvAddV2Core` (`groups/hc`) | Cold & continuation prefill (`M >= 64`, optional fused L0 HC write) | `(4, 3 * ceilDiv(S, 96), 1)` | `(256, 1, 1)` | `128 B` | Direct write to `ple_conv_state` on cold chunk 0; 9-row head repair on continuation |
| `PleGateNormJoinedCore` (`groups/hc`) | Decode/verify (`M = 1..64`) + continuation 9-row head repair | `(4, M, 1)` | `(256, 1, 1)` | `128 B` | Consumes joined `ple_kv [M, 10240]`, emits `gv` and `gvn` |
| `PleDilatedConvAddCore` (`groups/hc`) | Linear dilated depthwise Conv1D (`k=4, d=3`) + SiLU + residual add | `(8, max(S, 9), 1)` | `(256, 1, 1)` | `0 B` | Exact rolling state update `[1, 9, 8192]` |
| `PleTreeConvAddCore` (`groups/qwen4_model`) | Branching-tree read-only verify (`W = 3..8`) | `(ceilDiv(8192, 256), W, 1)` | `(256, 1, 1)` | `0 B` | Zero-alloca `PleTreeConvTapDotLoader` over `ple_conv_cat` |

---

### 4.4 Gated DeltaNet (`groups/gdn`, 30 Layers)

Thirty of Qwen4-35B-A3B's 40 layers are Gated DeltaNet linear-attention layers (`HK = 16`, `HV = 32`, `DK = 128`, `DV = 128`, `CONV_DIM = 8192`, `conv_k = 4`).

- **Joined Input Projection:** `in_proj_qkvzab` (or joined `in_proj_qkvz` + fused `in_proj_ab_t` on HINT8/HINT4L verify; `RowExactGroup4Q8G64` on oQ4e) projects `mixed [M, 2048]` into QKV (`8192`), gate `z` (`4096`), and decay/beta inputs `a, b` (`32 + 32`).
- **HINT Input at `M = 1` (`gdnInRoute`):** With an INT8 `in_proj_qkvz`, the matrix kernel rotates the row itself, and `a, b` run beside it without a barrier between them (`fc_dispatch.encodeGdnInInlineRot`). A packed trunk rotates the row in a launch of its own; behind the barrier, `a, b` run beside the packed matrix (`fc_dispatch.encodeGdnInRotFirst`). Every step of 2 or more rows rotates and adds `a, b` in one launch, and the matrix follows behind the barrier.
- **HINT8 / HINT4L Decode & Verify (`GdnStepSplit4Core` -> `GdnNormGateUnifiedCore`):**
  - `GdnStepSplit4Core` (`groups/gdn/kernels/gdn_step_unified_core.qkh.hpp`, **15 served graphs** across `TL = 1..8`; **19 served unified GDN graphs** total including the 4 `GdnNormGateUnifiedCore` graphs) splits `DV = 128` 4-way (`DV_SPLIT = 4`, **`Grid = (4, 32, B) = 128 TGs`**, `TG = (32, 8, 1) = 256`), eliminating the 16-TG / 20%-chip starvation of earlier 1-dispatch kernels while preserving exact 0-ULP row invariance (`kGdn32LaneFloat4SimdSum`).
  - Supports three comptime modes via `GdnStepSplit4Loader` on BF16 state: `DecodeLinear` (`TL = 8`; one row runs `GdnDecode1DispCore`, which also has the norm, gate and rotation), `VerifyFusedAbLinear` (`TL = 2..8`, fused 128-chunk binary-tree `a/b` + replay prework), and `VerifyFusedAbTree` (`TL = 3..8`, DFlash2 branching trees using zero-alloca branchless-select SSA register bank `TreeKeptBank<SlotVec, TL - 2>`).
  - Writes SLC-resident `y_out` (`8..64 KiB`), consumed immediately by `GdnNormGateUnifiedCore` (`0 B` SMEM, `0` barriers) with swappable store hook: `GdnOutBf16Store` (strided `z_off`/`z_stride` eliminating `stridedSliceCopyBf16`), `GdnOutFwht256RotStore` (HINT decode/verify), or `GdnOutFwht256QuantI8Rps{1,4}Store` (HINT prefill).
- **oQ4e Decode (`GdnOq4eDecodeStepCore`):** Because oQ4e needs no FWHT-256 rotation before `out_proj`, it fuses Conv1D + SiLU + L2 Q/K norm + F32 decay/beta + packed-btree F32 state recurrence + RMSNorm*sigmoid(z) into **ONE single dispatch** (`Grid = (1, 1, 32)`, `TG = (32, 16, 1) = 512`), achieving ~95% DRAM roofline on the `32 x 128 x 128 x 4 B = 2 MiB` F32 state read/write.
- **Prefill WY Pipeline (`M > 8`):** All packs share the 2-stage NAX WY chunked recurrence: `GdnWyPrepV6Core` (`BT = 64`, Conv1D + SiLU + Q/K norm + NAX `K@K^T` & `Q@K^T` + Neumann inverse + `W`/`U`) -> `GdnWyStateOutV6Dv8Core` (`DV_SPLIT = 8`, `256` TGs, `<= 8 KiB` SMEM serial chunk scan) -> `GdnNormGateUnifiedCore` -> `out_proj`.

```mermaid
flowchart TD
    X_IN["Pre-Mixer HC Output\nmixed / mixed_rot [M, 2048]"]
    IN_PROJ["Input Projection\nin_proj_qkvzab (joined QKVZ + A/B)\nHINT: HINT8-B256F | oQ4e: Group4 Q8-G64"]
    MODE{"Pack & Step Regime"}

    subgraph HINT_DEC["HINT8 / HINT4L Decode & Verify (TL = 1..8)"]
        S4["GdnStepSplit4Core (DV_SPLIT=4)\nGrid: (4, 32, B) = 128 TGs, TG=256\nSMEM: 592..4,736 B\nDecodeLinear | VerifyFusedAbLinear | VerifyFusedAbTree (TreeKeptBank)\nWrites SLC y_out [TL, 32, 128] + state/conv/replay"]
        NG_ROT["GdnNormGateUnifiedCore\nStore: GdnOutFwht256RotStore\nGrid: (16, TL, 1), TG=32, SMEM: 0 B"]
        S4 --> NG_ROT
    end

    subgraph OQ_DEC["oQ4e Plain Decode / Linear Verify"]
        OQ1["GdnOq4eDecodeStepCore (1-Dispatch Fused)\nGrid: (1, 1, 32) = 32 TGs, TG=(32,16,1)\nF32 State + Exact MLX Gate + NormGate -> BF16\n(~95% DRAM Roofline, Zero FWHT)"]
    end

    subgraph PF["Prefill WY Pipeline (M > 8, All Packs)"]
        WYP["GdnWyPrepV6Core (BT=64)\nGrid: (16, ceilDiv(S,64), B), TG=256\nSMEM <= 16 KiB\nConv+SiLU+Norm+NAX KKT/QKT+Neumann -> W,U,A,g_cum"]
        WYS["GdnWyStateOutV6Dv8Core (DV_SPLIT=8)\nGrid: (256, B, 1), TG=128, SMEM <= 8 KiB\nSerial NAX Chunk Scan -> y_out, state_out"]
        NG_PF["GdnNormGateUnifiedCore\nHINT: GdnOutFwht256QuantI8Rps4Store (TG=256, 0 B)\noQ4e: GdnOutBf16Store strided z (TG=128, 0 B)"]
        WYP --> WYS --> NG_PF
    end

    OUT_P["out_proj [M, 4096] -> [M, 2048]\nHINT: HINT8-B256F | oQ4e: Affine Q8-G64"]

    X_IN --> IN_PROJ --> MODE
    MODE -- "HINT8/4L M=1..8" --> S4
    MODE -- "oQ4e M=1..8" --> OQ1
    MODE -- "Prefill M>8" --> WYP
    NG_ROT --> OUT_P
    OQ1 --> OUT_P
    NG_PF --> OUT_P
```

| Core / Kernel | Pack / Mode | Grid | Threadgroup | Static SMEM | Notes |
| --- | --- | --- | --- | --- | --- |
| `GdnStepSplit4Core` (DecodeLinear) | HINT8/4L `TL in {1, 8}` (BF16 state) | `(4, 32, B)` (`128` TGs) | `(32, 8, 1)` (`256`) | `ceil16(TL * 584)` (`592..4,672 B`) | `DV_SPLIT=4`; `kGdn32LaneFloat4SimdSum`; 0 allocas |
| `GdnStepSplit4Core` (VerifyFusedAb Linear/Tree) | HINT8/4L `TL=2..8` (Linear) / `TL=3..8` (Tree) | `(4, 32, B)` (`128` TGs) | `(32, 8, 1)` (`256`) | `ceil16(TL * 584 + 64)` (`1,232..4,736 B`) | Fused binary-tree `a/b` + replay prework + zero-alloca `TreeKeptBank` |
| `GdnNormGateUnifiedCore` (`GdnOutBf16Store`) | oQ4e prefill / decode | `(ceilDiv(HV, 4), M, 1)` | `(32, 4, 1)` (`128`) | `0 B` | Strided `z_off`/`z_stride` kills 30x `stridedSliceCopyBf16` |
| `GdnNormGateUnifiedCore` (`GdnOutFwht256RotStore`) | HINT8/4L decode & verify | `(HV/2, M, 1)` (`16 * M` TGs) | `(32, 1, 1)` (`32`) | `0 B` | 1 SG = 2 heads = 1 FWHT-256 block |
| `GdnNormGateUnifiedCore` (`GdnOutFwht256QuantI8Rps{1,4}`) | HINT8/4L prefill | `(HV/2, ceilDiv(M, 8*RPS), 1)` | `(256, 1, 1)` | `0 B` | Prefetches next row overlapping DRAM fetch with FWHT shuffles |
| `GdnOq4eDecodeStepCore` | oQ4e 1-dispatch decode (`S <= 16`) | `(1, 1, 32)` (`32` TGs) | `(32, 16, 1)` (`512`) | `~10 KiB` (`S=1..16`) | Single launch conv+norm+F32-recur+norm_gate (~95% DRAM BW) |
| `GdnWyPrepV6Core` | Prefill Stage 1 (`BT=64`) | `(16, ceilDiv(S, 64), B)` | `(256, 1, 1)` | `<= 16 KiB` | NAX `matmul2d` `K@K^T`, `Q@K^T`, Neumann inverse, `W`/`U` |
| `GdnWyStateOutV6Dv8Core` | Prefill Stage 2 (`DV_SPLIT=8`) | `(256, B, 1)` | `(128, 1, 1)` | `<= 8 KiB` | 4 TGs/core occupancy; `u_pref` software-pipelined chunk scan |

---

### 4.5 Full-Attention / QSA (`groups/qsa`, 10 Layers)

Ten of Qwen4-35B-A3B's 40 layers are Full-Attention layers with **Query-Sparse Attention (QSA)** (`HQ = 16`, `HKV = 2`, `GQA = 8`, `HEAD_DIM = 256`, `ROPE_DIM = 64`, `QSA_NH = 4`, `QSA_HD = 128`, `compress_ratio = 4`, `budget = 2048` = `512` blocks), served by **13 unified QSA graphs** (plus permanent `turbonax_qsa.encodeAttnGateMulQuantPrefill` for HINT prompt chunks `M >= 13`) governed by the single-owner `QsaServingPolicy` (`src/routes/forward_dataflow.zig`, measured on an 80-core GPU). For short-prompt widths `M = 9..16` on oQ4e, `encodeDenseSdpaUnified` and `encodeQsaDecodeMergeGate` slice rows into `<= 8`-row chunks inside the same command buffer with zero new pipelines; on HINT8/HINT4L, `rows > 8` dense tails and `rows == 1` sparse merge retain `main`'s faster kernels.

- **Fused Prep + Direct Persistent KV Write:**
  - **HINT8 / HINT4L:** `QsaAttnPrepJoinedDirectKvCore` (`groups/qsa/kernels/qsa_attn_prep_joined_direct_kv_core.qkh.hpp`, 2D grid `(21 or 25, S, 1)`, `TG = 64`, `16 B` SMEM) reads joined `qkvi`, applies Q/K RMSNorm + RoPE (+ optional `idx_q` norm/RoPE), and writes K/V **directly into persistent `kv_k_cache`/`kv_v_cache`** (eliminating 10 `kvAppendPairBf16` dispatches + 10 barriers/step).
  - **oQ4e:** `AttnOq4ePrepQkCore` (`groups/qsa/kernels/qsa_oq4e_attn_decode_core.qkh.hpp`, grid `(18, M, 1)`, `TG = 64`) fuses F32 `1+w` Q/K RMSNorm + MRoPE + direct persistent KV append + exact BF16 `sigmoid(gate)`.
- **Dense Regime (`kv_pos <= 2051`, below QSA sparse threshold):**
  - `AttnDenseSdpaUnifiedChainsCore` (`groups/qsa/kernels/qsa_dense_sdpa_unified_core.qkh.hpp`, **`0 B` SMEM**, `0` barriers, 4-key register software prefetch) runs **Plan 1** (`Grid = (32, 2, M) = 64*M` TGs, `TG = 128`: oQ4e `n_keys < 1024` and HINT8/HINT4L `1..2051`) or **Plan 2** (`Grid = (2, M, 128) = 256*M` TGs, `TG = 256`: oQ4e `1024..2051`).
  - **Finalized HINT Dense Rule (`QsaServingPolicy.useLegacyHintDenseSdpa` in `src/routes/forward_dataflow.zig`):** On HINT8/HINT4L (`is_hint == true`), `rows == 1`, `rows in 2..4` at `kv_pos >= 800`, and `rows in 6..8` dispatch `fc_dispatch.encodeQsaDenseSdpaUnified`; `rows == 5`, `rows > 8` short prompt tails, and `rows in 2..4` at `kv_pos < 800` dispatch `main`'s dense path (`encodeDenseSdpaTreeD256` on read-only verify; `mlx_sdpa_stock.dispatchFull` / `qs_ops.ops.sdpa` on non-verify). Behind legacy HINT dense (`1 <= M <= 12`), ALL decode/verify/short-tail rows dispatch `fc_dispatch.encodeQsaAttnGateEpilogue(.fwht256_rot)` (`rpt = 1` for `M = 1..8`, `rpt = 8` for `M = 9..12`; legacy `encodeAttnGateMulRot` is deleted). Non-HINT (`oQ4e`) ALWAYS uses `encodeQsaDenseSdpaUnified` (internally sliced `<= 8` rows for `9..16`). Measured on an 80-core GPU; another chip may want different cutoffs.
  - **`kv_pos = 1024` Straddle Split (oQ4e):** When an oQ4e multi-row linear verify step straddles `n_keys = 1024` (e.g., rows at `1022, 1023` vs `1024, 1025`), `selectDenseSdpaUnifiedPlan` splits the batch into `.split_p1_p2` so every row executes the exact same Plan as `M = 1` (0-ULP Rule 1 invariance). Swappable hooks also cover HINT8/HINT4L Plan 1 separate candidate KV buffers (`p1_sep_chains` for linear verify `M=2..8` and `p1_sep_tree_chains` for DFlash2 tree verify `M=3..8`; `<= 8` candidates -> at most 1 candidate at the end of any chain, zero branches inside the history loop).
  - `AttnDenseSdpaUnifiedCombineCore` closes the split-K reduction and fuses gate + epilogue: **oQ4e (`AttnOutBf16Store`)** uses 4-way D-split swizzled combine (`64*M` TGs, `8,192 B` SMEM, Plan 1 & Plan 2), while **HINT8/HINT4L (`AttnOutFwht256RotStore`)** uses Plan 1 full-head `D = 256` combine (`16*M` TGs, **`512 B` SMEM**) + Warp-0 gate + FWHT-256.
- **Sparse Regime (`kv_pos >= 2052`):**
  - **Finalized PoolK Rule (`QsaServingPolicy.selectPoolKDispatch`):** `QsaPoolKPrepWithTailCore` (`0 B` SMEM, `0` barriers, race-free in-place `raw_tail`) collapses the old 3-wave `concat + PoolKPrep + copyStrided` commit into ONE launch whenever `n_new > 0` and `n_new == n_new_clamped` (`.unified_with_tail`). When `n_new == 0` (`.tail_copy_only`), the host dispatches `qs_ops.ops.copyStrided` directly into `raw_tail[t_len .. t_len + k_commit]` across `forward_dataflow.zig`, `metal_executor.zig`, and `drafter_mtp.zig`. When `n_new != n_new_clamped` (pool capacity clamp) or on non-served synthetic geometry, `.legacy_pool_full_fallback` handles the clamp explicitly.
  - `QsaScoreDecodeCore` (`0 B` SMEM) + `QsaSelectPackedCore` (MSD-radix top-512 block selector) pick the top 512 compressed blocks (`2048` tokens).
  - **Finalized Sparse Merge Rule:** `QsaDecodePartsCore` (or `QsaTreeDecSoloMultiq` for branching trees) gathers sparse KV blocks into split partials. On **oQ4e** and **HINT** across all decode/verify row counts (`M = 1..8`; `turbonax-hintopt-qsa-merge1-r3` proved `-23.10%` at `NS=64` and `-22.59%` at `NS=65` for `M = 1`), `QsaDecodeMergeGateCore` fuses split-KV merge + configurable sigmoid gate + swappable `AttnOutBf16Store` (oQ4e) / `AttnOutFwht256RotStore` (HINT) (killing 10 separate gate/epilogue dispatches + 10 barriers/step).
  - **Finalized HINT Prompt Epilogue (`QsaServingPolicy.useMainAttnGateMulQuantPrefill`):** ALL HINT prompt chunks (`M >= 13`) permanently dispatch `turbonax_qsa.encodeAttnGateMulQuantPrefill` (`qsa_attn_gate_mul_quant_prefill_bf16`). `qsa_attn_gate_epi_quant_i8` has ZERO launches and is excluded from prewarm and served capture.

```mermaid
flowchart TD
    PROJ["QKV / Indexer Projection\nHINT: joined_qkvi (HINT8) | oQ4e: Group4 Q8-G64"]
    PREP["Fused Prep + Direct Persistent KV Write\nHINT: QsaAttnPrepJoinedDirectKvCore (21/25 x M, 16 B)\noQ4e: AttnOq4ePrepQkCore (18 x M)"]
    REG{"kv_pos Regime"}

    subgraph DENSE["Dense Regime (kv_pos <= 2051, M = 1..8)"]
        PSEL{"n_keys vs 1024\n(Straddle -> Split P1+P2)"}
        P1["AttnDenseSdpaUnifiedChainsCore Plan 1\nGrid: (32, 2, M) = 64*M TGs, TG=128\nSMEM: 0 B, 4-key prefetch"]
        P2["AttnDenseSdpaUnifiedChainsCore Plan 2\nGrid: (2, M, 128) = 256*M TGs, TG=256\nSMEM: 0 B, 4-key prefetch"]
        COMB["AttnDenseSdpaUnifiedCombineCore\noQ4e (Bf16): 64*M TGs, 8,192 B SMEM\nHINT (Fwht256): 16*M TGs, 512 B SMEM"]
        PSEL -- "< 1024" --> P1 --> COMB
        PSEL -- ">= 1024" --> P2 --> COMB
    end

    subgraph SPARSE["Sparse QSA Regime (kv_pos >= 2052)"]
        POOL["QsaPoolKPrepWithTailCore\nGrid: (max(1, ceilDiv(nb,8)), 1, 1), TG=256\nSMEM: 0 B, race-free in-place raw_tail"]
        SCORE["QsaScoreDecodeCore -> QsaSelectPackedCore\nTop-512 blocks (2048 token budget)"]
        PARTS["QsaDecodePartsCore / QsaTreeDecSoloMultiq\nSplit-KV sparse gather (NS=64 or 65)"]
        MG["QsaDecodeMergeGateCore\nGrid: (16, M, 1), TG=256\nSMEM: 528 B (Bf16) | 1,040 B (Fwht256)\nFused Merge + Gate + Swappable Store"]
        POOL --> SCORE --> PARTS --> MG
    end

    OPROJ["o_proj [M, 4096] -> [M, 2048]\nHINT: HINT8-B256F | oQ4e: Affine Q8-G64"]

    PROJ --> PREP --> REG
    REG -- "Dense (<= 2051)" --> PSEL
    REG -- "Sparse (>= 2052)" --> POOL
    COMB --> OPROJ
    MG --> OPROJ
```

| Core / Kernel | Regime / Hook | Grid | Threadgroup | Static SMEM | Notes |
| --- | --- | --- | --- | --- | --- |
| `QsaAttnPrepJoinedDirectKvCore` | HINT8/4L joined QKVI prep | `(21 or 25, S, 1)` | `(64, 1, 1)` | `16 B` | Direct KV cache write; zero `udiv/urem` via 2D grid |
| `AttnOq4ePrepQkCore` | oQ4e Q/K prep + KV append + gate sig | `(18, M, 1)` | `(64, 1, 1)` | `656 B` | Replaces 9 dispatches & 4 barriers in 1 launch |
| `AttnDenseSdpaUnifiedChainsCore` (Plan 1) | Dense: oQ4e `< 1024`, HINT `1..2051` (`Contig`/`Sep`/`SepTree`) | `(32, 2, M)` (`64*M` TGs) | `(128, 1, 1)` | `0 B` | 4-key prefetch; 0 barriers; `<=8`-row slices for `M > 8` |
| `AttnDenseSdpaUnifiedChainsCore` (Plan 2) | Dense: oQ4e `1024..2051` (contiguous KV) | `(2, M, 128)` (`256*M` TGs) | `(256, 1, 1)` | `0 B` | 4-key prefetch; straddle-split at `1024` for 0-ULP; `<=8`-row slices for `M > 8` |
| `AttnDenseSdpaUnifiedCombineCore` | Dense combine + gate + epilogue | `oQ4e: (16,4,M)` / `HINT: (16,1,M)` | `(256, 1, 1)` | `8,192 B` (Bf16) / `512 B` (Fwht) | Fuses gate + Slice-1 epilogue store |
| `QsaPoolKPrepWithTailCore` | Sparse QSA block pool + tail update (`n_new > 0`) | `(max(1, ceilDiv(nb, 8)), 1, 1)` | `(256, 1, 1)` | `0 B` | Fuses 3 waves into 1 when `n_new > 0`; `n_new == 0` tail-only calls `copyStrided` directly |
| `QsaScoreDecodeCore` | Sparse block scoring (`n_q = 1..8`) | `(ceilDiv(nb_hist, 16) + n_extra, 1, 1)` | `(256, 1, 1)` | `0 B` | Runtime `n_q`, zero shader explosion |
| `QsaSelectPackedCore` | Sparse MSD-radix top-512 block select | `(1, seq_len, 1)` | `(512 or 128, 1, 1)` | `<= 16 KiB` | Handles odd `nb` + sentinel padding |
| `QsaDecodePartsCore` | Sparse split-KV partial attention | `(NS, 2, M)` (`NS = 64` or `65`) | `(256, 1, 1)` | `0 B` | `GQA = 8`, `CH = 32` |
| `QsaDecodeMergeGateCore` | Sparse split-KV merge + gate + epilogue | `(16, M, 1)` | `(256, 1, 1)` | `528 B` (Bf16) / `1,040 B` (Fwht) | FCs: `q_stride`, `gate_mode`, `mg_ns`, `mg_layout` |
| `AttnGateEpilogueUnifiedCore` | Standalone prefill/dense gate + epilogue | `(16, ceilDiv(M, RPT), 1)` | `32 * RPT` (`32` or `256`) | `0 B` | Reuses exact same 3 `AttnOut*Store` hooks |

---

### 4.6 Mixture of Experts (`groups/nax_int8`, 40 Layers)

Every one of Qwen4-35B-A3B's 40 layers runs a Sparse MoE block (`E = 256` experts, `TOPK = 8`, `INTER = 512`, `NS = 512` shared expert intermediate, `H = 2048`). `groups/nax_int8/kernels/moe_unified_decode_core.qkh.hpp` (`moe_unified_graphs.zig`, `moe_unified.zig`) serves plain decode (`M = 1`) and verify (`M = 2..16`) across **HINT4L**, **HINT8**, and **oQ4e** with **3 canonical unified cores** (**7 surviving static graphs**: `3` Decode/Form-2 S1 + `1` Mid-FWHT + `3` Decode/Form-2 S2), **zero `RoutePack`**, **zero pair tables**, **zero parking SMEM**, and **zero `M = 9..16` slicing**:

- **Finalized `MoeServingPolicy` (`src/routes/forward_dataflow.zig`):** Single-owner row-width dispatch policy (measured on an 80-core GPU; another chip may want different limits):

| Pack | `rows = 1..4` | `rows = 5..16` | Rationale |
| --- | --- | --- | --- |
| **HINT4L** (`.hint4l`) | Unified Form 2 (`S1 -> MidFwht256 -> S2`) | Unified Form 2 (`S1 -> MidFwht256 -> S2`) | `-5.1%` real-weighted & closes `#84` 0-ULP row invariance across all widths |
| **HINT8** (`.hint8`) | Unified Form 2 (`S1 -> MidFwht256 -> S2`, `HINT8_UNIFIED_MAX_M = 4`) | `main`'s served HINT8 MoE (`encodeHint8MoeDecodeS1` + `encodeSwigluRot` + `encodeHint8MoeDecodeS2WsumShared` + `encodeGemv` shared) | `-1.8..-4.0%` at `1..4` rows; single `<= 4` cutoff keeps `main`'s faster HINT8 kernels at `5..16` rows |
| **oQ4e** (`.oq4e`) | Unified Form 1 (`M = 1` `DecodeS1/S2`; `M = 2..4` verbatim `nax_bf16.moe_decode`) | Unified Form 1 (verbatim `nax_bf16.moe_decode` inside `encodeMoeUnifiedVerify`) | `-8.2%` at `M = 1`; verbatim 2-launch `nax_bf16.moe_decode` at `M = 2..16` |

- **Form 2 (HINT4L `M = 1..16`, HINT8 `M = 1..4`):** ONE adjacent-row kernel per stage with `M` bound via static Metal function constant (`FC_S1_M`, `FC_S2_M`) — **3 launches total** (`Form-2 S1 -> barrier -> MidFwht256 -> barrier -> Form-2 S2`). HINT8 `M = 5..16` routes to `main`'s served `encodeHint8SmallMMoe` path (`encodeHint8MoeDecodeS1` + `encodeSwigluRot` + `encodeHint8MoeDecodeS2WsumShared` + `encodeGemv` shared, FC-prewarmed at load).
- **Form 1 (oQ4e):**
  - `M = 1` decode: unified 2-launch `MoeUnifiedDecodeS1Core -> barrier -> MoeUnifiedDecodeS2WsumCore` (re-folding `shared_expert_gate` Q8-G64 directly into S1).
  - `M = 2..16` verify: verbatim 2-launch `turbonax_nax_bf16.moe_decode` (`MlxAffineMoeDecodeGateUpCore -> barrier -> MlxAffineMoeDecodeDownCombineCore`, 0-byte AIR diff vs `main`, supporting both Q8-G64 and dense BF16 shared gates, zero duplicated graphs).
- **Router Prologue:**
  - **HINT8 / HINT4L:** `MoeRotRouterGateEkCore` (`Grid = (265, M, 1)`, `TG = 32`) fuses the FWHT-256 rotation (8 groups), the `shared_expert_gate` dot (1 group) and the BF16 router GEMV (256 groups, each one row of the router as the checkpoint stores it, `[256, 2048]`).
  - **oQ4e:** `RowExactBf16GemvCore` (`kSplitK = 1` for `N = 256` router) produces exact `M=1`-identical router logits; `shared_expert_gate` (`[1, 2048]` Q8-G64) is folded directly into Stage 1.
- **Stage 1 (`MoeUnifiedDecodeS1Core`) — `0 B` SMEM, `0` Barriers Across All 3 Packs:**
  - **HINT4L (Form 2 `M = 1..16`):** `Grid = (M, 256, 9)` (`2,304 * M` TGs), `TG = (32, 2, 1) = 64`, `2` cols/TG, double-buffered software prefetch; writes `swiglu_f32_hint` to SLC-resident `sw_out` f32 (`18 KiB * M`).
  - **HINT8 (Form 2 `M = 1..16`):** `Grid = (M, 64, 9)` (`576 * M` TGs), `TG = (32, 2, 1) = 64`, `8` cols/TG, double-buffered prefetch; writes `sw_out` f32.
  - **oQ4e (Form 1 `M = 1`):** `Grid = (129, 9, 1)` (`1,153` active TGs: `1,152` routed/shared + `1` folded `shared_expert_gate`), `TG = (32, 2, 1) = 64`, `4` cols/TG; writes `swiglu_bf16_mlx` directly to `act_out` bf16 + `gate_out` bf16 (2 dispatches total).
- **Mid-FWHT (`MoeUnifiedMidFwht256Core`, HINT8 & HINT4L Form 2 `M = 1..16`):** **`0 B` SMEM**, `0` barriers, `TG = (32, 1, 1)` (1 SG holds 256 floats in registers), reads SLC-resident `sw_in` f32 (`18 KiB * M`), runs exact `Fwht256RotEpilogue` (`tnx_sign_mask8_lut` + 256-pt butterfly) -> writes `act_out` bf16 (`9 KiB * M`). For 1 to 4 rows, HINT4v2 experts beside an INT8 shared expert (HINT8-E4-P4) do not launch it: their S2 rotates the activations itself (`useFusedMidS2`), so 2 launches remain. From 5 rows on, the separate launch is faster.
- **Stage 2 (`MoeUnifiedDecodeS2WsumCore`) — Fused Routed Down + Top-K Weighted Sum + Inline Shared Expert:**
  - **HINT4L (Form 2 `M = 1..16`):** `Grid = (M, 256, 1)` (`256 * M` TGs), `TG = 256`, `8` cols/TG, **`1,088 B` SMEM**, `NB = 2` straight-line unroll.
  - **HINT8 (Form 2 `M = 1..16`):** `Grid = (M, 256, 1)` (`256 * M` TGs), `TG = 64`, `8` cols/TG, **`64 B` SMEM**.
  - **oQ4e (Form 1 `M = 1`):** `Grid = (1024, 1, 1)` (`H / 2 = 1024` TGs), `TG = 320` (10 warps: Warps `0..7` routed Q4-G64 down, Warps `8..9` 2-warp K-split Q8-G128 shared expert), `800 B` SMEM, exact MLX `col_reduce_topk8_bf16` + `sigmoid_bf16`, 1 barrier total.
- **Prefill MoE (`M > 16` / above verify cap):**
  - **HINT8 / HINT4L:** NAX INT8 cooperative B256 (`MoeCoopStage1DirectB256` single-W / split-W, inline 4-bit HINT4L K-outer `ko32_f2` / `ko64_f1` or overlapped split-2 transient unpack via `Hint4lUnpackG16U64Core` into reusable `BufferPlan` scratch -> `MoeCoopStage2Det5RcB256` `BM=32/64` + `DET5` finalize).
  - **oQ4e:** `NaxBf16MoeCompactQ4G64Core` (`BM=64, BN=64, BK=64`, `TG=128`, `9,216 B` SMEM): 1 core serving both Gate+Up+`sigtab` SwiGLU (`Mapped=true, PairSwiglu=true`, zero `[TA, 2*I]` intermediate) and Down (`Mapped=false, PairSwiglu=false`, zero atomic scatter).

```mermaid
flowchart TD
    IN_M["Pre-MoE HC Output\nmixed [M, 2048] bf16"]
    RTR["Router Prologue\nHINT: MoeRotRouterGateEkCore (265 x M TGs, TG=32)\noQ4e: RowExactBf16GemvCore (N=256, kSplitK=1)"]
    PATH{"Pack & Step Regime"}

    subgraph F2["Form 2: HINT8 & HINT4L (M = 1..16, 3 Launches, Zero RoutePack)"]
        S1_H["MoeUnifiedDecodeS1Core (FC_S1_M = 1..16)\nSMEM: 0 B, 0 Barriers\nHINT4L: (M, 256, 9) | HINT8: (M, 64, 9)"]
        MID["MoeUnifiedMidFwht256Core\nGrid: (2, M*9, 1), TG=32, SMEM: 0 B, 0 Barriers\nRegister-only SLC sw_in f32 -> act_out bf16"]
        S2_H["MoeUnifiedDecodeS2WsumCore (FC_S2_M = 1..16)\nHINT4L: (M, 256, 1) TG=256 (1,088 B)\nHINT8: (M, 256, 1) TG=64 (64 B)"]
        S1_H --> MID --> S2_H
    end

    subgraph F1["Form 1: oQ4e (2 Launches, Zero RoutePack)"]
        OQ_M1["M = 1: MoeUnifiedDecodeS1Core (1,153 active TGs, folded gate)\n-> MoeUnifiedDecodeS2WsumCore (1,024 TGs, TG=320, 800 B)"]
        OQ_V["M = 2..16: Verbatim nax_bf16.moe_decode\nMlxAffineMoeDecodeGateUpCore -> DownCombineCore"]
    end

    subgraph PF_MOE["Prefill NAX MoE (Above Verify Cap)"]
        PF_H["HINT8 / HINT4L NAX INT8\nPrefillRouteSort -> Stage1 (DirectB256 / Inline HINT4L / Split-2 Unpack)\n-> SwiGLU-Rot-Quant -> Stage2 DET5 (BM=32/64) + Finalize"]
        PF_O["oQ4e NAX BF16\nNaxBf16MoeCompactQ4G64Core (BM=64, BN=64, BK=64, 9,216 B)\nGate+Up+sigtab SwiGLU -> Down -> GatherReduce + Shared"]
    end

    OUT_M["br_out [M, 2048] bf16\n(Deferred into next HC L1 Write)"]

    IN_M --> RTR --> PATH
    PATH -- "HINT8/4L M = 1..16" --> S1_H
    PATH -- "oQ4e M = 1" --> OQ_M1 --> OUT_M
    PATH -- "oQ4e M = 2..16" --> OQ_V --> OUT_M
    PATH -- "Prefill (HINT)" --> PF_H --> OUT_M
    PATH -- "Prefill (oQ4e)" --> PF_O --> OUT_M
    S2_H --> OUT_M
```

| Core / Kernel | Pack & Width | Grid (`INTER=512, NS=512, H=2048`) | Threadgroup | Static SMEM | Key Design Detail |
| --- | --- | --- | --- | --- | --- |
| `MoeRotRouterGateEkCore` | HINT8/4L `M = 1..16` | `(265, M, 1)` (`8 + 1 + E`) | `(32, 1, 1)` | `0 B` | Fuses FWHT-256 (`tg_x<8`) + `shared_expert_gate` (`tg_x=8`) + BF16 router (`tg_x>=9`) |
| `RowExactBf16GemvCore` | oQ4e router `M = 1..16` | `(1, M, 32)` (`kSplitK=1`) | `(32, 2, 1)` (`64`) | `0 B` | 0-ULP vs Stock MLX `bf16GemmNt(M=1)` across `M=1..16` |
| `MoeUnifiedDecodeS1Core` | Form 2 HINT4L / HINT8 (`M=1..16`) & Form 1 oQ4e (`M=1`) | H4L: `(M,256,9)` / H8: `(M,64,9)` / oQ4e: `(129,9,1)` `1,153` active | `(32, 2, 1)` (`64`) | **`0 B`** | 0 barriers; `FC_S1_M` binds `M=1..16` on HINT; oQ4e folds `shared_expert_gate` |
| `MoeUnifiedMidFwht256Core` | Form 2 HINT4L / HINT8 (`M = 1..16`) | `(2, M * 9, 1)` | `(32, 1, 1)` (`32`) | **`0 B`** | 0 barriers; register-only SLC `sw_in` f32 -> `act_out` bf16 |
| `MoeUnifiedDecodeS2WsumCore` | Form 2 HINT4L / HINT8 (`M=1..16`) & Form 1 oQ4e (`M=1`) | H4L: `(M,256,1)` / H8: `(M,256,1)` / oQ4e: `(1024,1,1)` | H4L: `256` / H8: `64` / oQ4e: `320` | H4L: `1,088 B` / H8: `64 B` / oQ4e: `800 B` | `FC_S2_M` binds `M=1..16` on HINT; oQ4e uses 2-warp K-split Q8-G128 (`warps 8..9`) |
| `MlxAffineMoeDecode{GateUp,DownCombine}Core` | Form 1 oQ4e (`M = 2..16`) | Verbatim `nax_bf16.moe_decode` | Verbatim | `<= 80 B` | 2 launches total, 0-byte AIR diff vs `main`, native `M=2..16` |
| `MoeCoopStage1` / `Stage2Det5` | HINT8/4L prefill (`M > 12`) | Active tiles x `N_TILES` | `256` (S1) / `128` (`ko`) | `<= 16 KiB` | Inline 4-bit `ko32_f2`/`ko64_f1` or overlapped split-2 transient unpack |
| `NaxBf16MoeCompactQ4G64Core` | oQ4e prefill (`M > 16`) | `(half_n/32 or n/64, active_tiles, 1)` | `(128, 1, 1)` | `9,216 B` | Fuses `sigtab` SwiGLU on Gate+Up; zero atomic scatter on Down |

---

### 4.7 LM-Head & Speculative Decoding

After Layer 39, `encodeFinalLmHead` (`src/routes/forward_dataflow.zig`) fuses Layer 39's deferred post-MoE HC write into `final_mixer` (projecting **only the final row** on `prefill` so `M - 1` rows incur zero `[248320]` vocab compute, and all `M` rows on `decode_batch`/`tree_verify`).

- **Full-Vocabulary Target LM-Head (Exact `M = 1` Parity):**
  - **oQ4e:** `RowExactAffineQmvCore` with `RowExactQ6G64` + `RowExactStoreBf16AsF32` projects `mix_final [M, 2048]` directly to F32 logits (`float(bfloat(v))`) with bit-exact `M = 1 == M = 2..8` parity.
  - **HINT8 / HINT4L:** Direct-F32 served HINT8 LM-Head (`encodeHint8LmHeadDirectF32Rounded`, using `Bf16RoundedF32Epilogue`) matches `M = 1` BF16 logit rounding across every `M >= 2` step with zero separate BF16->F32 cast pass.
- **Q2-G64 Shortlist Drafter LM-Head:** At load time, `Hint8ToQ2G64Core` quantizes the 248,320-row LM-Head into an ultra-compact 2-bit `Q2-G64` copy (`weights.lm_head_q2`). Speculative drafters (MTP & DFlash2) run `Q2G64GemvTop32Core` (`BM = 1..3`) or `Q2G64NaxSmallMCore` to shortlist top-32/top-16 candidates per block, followed by `Q2Top32RerankBlkCore` exact reranking against full-precision HINT8 or Q6-G64 rows.
- **Unified `quickdraft` Speculative Pipeline (`src/shared/spec_decode.zig`, `spec_tree.zig`, `engine_entry.zig`):**
  - **MTP (`MtpController`, `drafter_mtp.zig`):** In-checkpoint Lightning MTP drafter producing linear chains of depth `1..7` (`parent[i] = i - 1`), observed inline inside the committed trunk CB (`encodeObserveTrunk`).
  - **DFlash2 (`DFlash2Controller`, `drafter_dflash2.zig`):** 5-layer sliding-window GQA block-parallel drafter (`DynConv`, `KvNormRope`, `QkvNormRope`, `AttnPartSp`/`AttnMerge`, `Swiglu`) + `candidate_selector` + `buildBestFirstTreeEv` building branching trees (`W = 3..8`, arbitrary `anc_masks`). Target-layer features are captured concurrently during trunk execution (`Dflash2TargetTapCore`, zero extra barriers).
  - **`.copy` Prompt Lookup Fallback (`engine_entry.zig`):** When `RoundSession` selects `.plain` or `.copy` (e.g., non-draftable step or copy-mode fallback), `runSpecPlainFallback` bypasses speculative drafting cleanly and advances with a single `M = 1` trunk step.
  - **Single-CB 4-Subsystem Atomic Path-Gather Commit (`commitSpeculativeRound`):** `draftStep` and the verify steps (`verifyLinearChain`, `verifySpeculativeTree`) never mutate live GPU slot state. Once greedy verification picks the accepted tree path, ONE single CommandBuffer commits **GDN** (ping-pong flip on full-accept linear chain or `encodeDecodeReplay` path-gather) + **Full-Attn KV/QSA** (path-gather append + `encodeQsaAppendRawKeys`) + **PLE** (rolling `ple_conv_cat` slice) + **Drafter** (MTP/DFlash2 KV-ring commit) atomically with zero per-subsystem rollback.

```mermaid
flowchart LR
    FM["final_mixer\nFuses L39 Post-MoE HC Write\n-> mix_final [1 or M, 2048] bf16"]
    HEAD{"LM-Head Path"}

    OQ_LM["oQ4e Target LM-Head\nRowExactAffineQmvCore\nRowExactQ6G64 + RowExactStoreBf16AsF32\n-> logits_f32 [M, 248320]"]
    H8_LM["HINT8 / HINT4L Target LM-Head\nHINT8 Direct-F32 (Bf16RoundedF32Epilogue)\n-> logits_f32 [M, 248320]"]
    Q2_LM["Drafter Q2-G64 Shortlist\nQ2G64GemvTop32Core / Q2G64NaxSmallMCore\n-> Q2Top32RerankBlkCore (k=16 or 32)\n-> draft_ids_gpu / Top-K candidates"]

    SPEC{"Speculative Mode"}
    MTP["MTP Drafter\nLinear chain (depth 1..7)\nSpecTree parent[i] = i - 1"]
    DF2["DFlash2 Drafter\n5L sliding-window GQA + candidate_selector\nBranching tree (W = 3..8, anc_masks)"]
    COPY[".copy / .plain Fallback\nSingle M=1 step (no verify overhead)"]

    COMMIT["1-CB 4-Subsystem Atomic Path-Gather Commit\nGDN (ping-pong/replay) + KV/QSA + PLE + Drafter"]

    FM --> HEAD
    HEAD -- "oQ4e Target" --> OQ_LM --> SPEC
    HEAD -- "HINT8/4L Target" --> H8_LM --> SPEC
    HEAD -- "MTP / DFlash2 Draft" --> Q2_LM --> SPEC
    SPEC -- "MTP" --> MTP --> COMMIT
    SPEC -- "DFlash2" --> DF2 --> COMMIT
    SPEC -- ".copy / .plain" --> COPY
```

| Core / Kernel | Role & Consumer | Grid | Threadgroup | Static SMEM | Notes |
| --- | --- | --- | --- | --- | --- |
| `RowExactAffineQmvCore` (`RowExactQ6G64`) | oQ4e Target LM-Head (`248320 x 2048`, `M = 1..8`) | `(1, ceilDiv(M, ROWS), ceilDiv(248320, 2*RPS))` | `(32, 2, 1)` (`64`) | `0 B` | `RowExactStoreBf16AsF32`; 0-ULP `M=1 == M=2..8` |
| `NaxInt8GemvCore` / `NaxW8A16Core` (`Bf16RoundedF32`) | HINT8 / HINT4L Target LM-Head (`248320 x 2048`) | Tiled over `248320` vocab rows | `128..256` | `<= 16 KiB` | Direct F32 (`float(bfloat(acc))`); no separate cast pass |
| `Hint8ToQ2G64Core` | Load-time 2-bit LM-Head quantization | Tiled over `248320 x 2048` | `(256, 1, 1)` | `0 B` | Runs once at model open |
| `Q2G64GemvTop32Core` | MTP / DFlash2 `M = 1..3` shortlist | `(numTgsForGemv(248320), M, 1)` | `(256, 1, 1)` | `STAGE_X` (`<= 8 KiB`) | Per-TG top-32 block shortlist |
| `Q2G64NaxSmallMCore` | DFlash2 `M = 2..8` NAX shortlist | `(numTgsForNaxSmallM(248320), 1, 1)` | `(128, 1, 1)` | `9,216 B` | Wide NAX small-M Q2 shortlist |
| `Q2Top32RerankBlkCore` | Exact HINT8 / Q6-G64 rerank (`k = 16` or `32`) | `(1, M, 1)` / block-reduced | `(256, 1, 1)` | `<= 4 KiB` | `lse` (`k=32`) & `nolse_k16` (`k=16`); IEEE-safe NaN checks |
| `ArgmaxFiniteF32Stage1Core`, `ArgmaxFiniteF32Stage2Core` (`groups/qwen4_model`) | 2-stage finite greedy argmax | `(num_blocks, M, 1)` -> `(1, M, 1)` | `(256, 1, 1)` | `<= 2 KiB` | Fails closed on non-finite logits |

---

## 5. Served Unified Graph Table (`davidtai/turbonax#214`)

All **52 served unified KGDAG graphs** in `davidtai/turbonax#214` (pruned from **76** by dropping **9 redundant MoE RoutePack/Verify graphs** replaced by native Form 1/2, **9 dead QSA graphs**, **2 dead QSA FC modes**, and **6 dead HC `.hint4l` graphs**):

| Group | Before Prune | Dropped | Served Graphs | Notes |
| --- | --- | --- | --- | --- |
| **MoE (`nax_int8`)** | 16 | 9 RoutePack/Verify graphs | **7** | `MoeServingPolicy`: Form 2 (HINT4L `M=1..16`, HINT8 `M=1..4`; HINT8 `M=5..16` uses `main`'s `Hint8MoeDecodeS1/S2`): 3-launch `S1 -> MidFwht256 -> S2`; Form 1 (oQ4e `M=1..16`): `M=1` unified `S1 -> S2` + `M=2..16` verbatim `nax_bf16.moe_decode` |
| **GDN (`gdn`)** | 19 | 0 | **19** | 4 NormGate + 2 DecodeLinear (`tl1`, `tl8`) + 7 Linear Verify (`tl2..tl8`) + 6 Tree Verify (`tl3..tl8`) |
| **QSA (`qsa`)** | 23 | 9 graphs, 2 FC modes | **14** | 2 MergeGate + 3 GateEpilogue + 4 DenseChains + 3 DenseCombine + 1 PoolKPrepWithTail (`n_new > 0`) + 1 AttnPrepJoinedDirectKv |
| **HC (`hc`)** | 18 | 6 `.hint4l` graphs | **12** | 6 `hint8` graphs shared by **BOTH HINT8 & HINT4L** (all 81 HC blocks are INT8 on disk) + 6 `q8g64` graphs (oQ4e) |
| **Total** | **76** | **24 graphs, 2 FC modes** | **52** | Zero dead unified pipelines in `qwen4_served.metallib` |

### 5.1 MoE (`nax_int8` — 7 Graphs)

| Group | Form | Pack | Row range | Call site |
| --- | --- | --- | --- | --- |
| `nax_int8` | `nax_int8_moe_unified_decode_s1_hint8_bf16` | HINT8 (Form 2, trunk + MTP) | `M = 1..4` (`MoeServingPolicy`; `M = 5..16` -> `encodeHint8SmallMMoe`) | `src/routes/forward_dataflow.zig` (`encodeMoeUnifiedM1Core`, `encodeMoeUnifiedVerifyCore`); `src/shared/drafter_mtp.zig` |
| `nax_int8` | `nax_int8_moe_unified_decode_s1_hint4l_bf16` | HINT4L (Form 2, trunk + MTP) | `M = 1..16` (native, `FC_S1_M`) | `src/routes/forward_dataflow.zig` (`encodeMoeUnifiedM1Core`, `encodeMoeUnifiedVerifyCore`); `src/shared/drafter_mtp.zig` |
| `nax_int8` | `nax_int8_moe_unified_decode_s1_oq4e_bf16` | oQ4e (Form 1, trunk + MTP) | `M = 1` (`M = 2..16` uses verbatim `nax_bf16.moe_decode`) | `src/routes/forward_dataflow.zig` (`encodeMoeUnifiedM1Core`); `src/shared/drafter_mtp.zig` |
| `nax_int8` | `nax_int8_moe_unified_mid_fwht256_bf16` | HINT4L (`M = 1..16`) & HINT8 (`M = 1..4`) (Form 2) | `M = 1..16` (native) | `src/routes/forward_dataflow.zig` (`encodeMoeUnifiedM1Core`, `encodeMoeUnifiedVerifyCore`) |
| `nax_int8` | `nax_int8_moe_unified_decode_s2_hint8_bf16` | HINT8 (Form 2, trunk + MTP) | `M = 1..4` (`MoeServingPolicy`; `M = 5..16` -> `encodeHint8SmallMMoe`) | `src/routes/forward_dataflow.zig` (`encodeMoeUnifiedM1Core`, `encodeMoeUnifiedVerifyCore`); `src/shared/drafter_mtp.zig` |
| `nax_int8` | `nax_int8_moe_unified_decode_s2_hint4l_bf16` | HINT4L (Form 2, trunk + MTP) | `M = 1..16` (native, `FC_S2_M`) | `src/routes/forward_dataflow.zig` (`encodeMoeUnifiedM1Core`, `encodeMoeUnifiedVerifyCore`); `src/shared/drafter_mtp.zig` |
| `nax_int8` | `nax_int8_moe_unified_decode_s2_oq4e_bf16` | oQ4e (Form 1, trunk + MTP) | `M = 1` (`M = 2..16` uses verbatim `nax_bf16.moe_decode`) | `src/routes/forward_dataflow.zig` (`encodeMoeUnifiedM1Core`); `src/shared/drafter_mtp.zig` |

### 5.2 GDN (`gdn` — 19 Graphs)

| Group | Form | Pack | Row range | Call site |
| --- | --- | --- | --- | --- |
| `gdn` | `gdn_norm_gate_unified_bf16` | oQ4e | `M = 17..18432` (prefill `M >= 64` + `M = 17..63` fallback) | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_norm_gate_unified_fwht256_rot_bf16` | HINT8 & HINT4L | `M = 1..12` (decode, verify, short prompt) | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_norm_gate_unified_fwht256_quant_rps1_bf16` | HINT8 & HINT4L | `M = 13..63` (small prefill) | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_norm_gate_unified_fwht256_quant_rps4_bf16` | HINT8 & HINT4L | `M = 64..18432` (WY prefill) | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_decode_1disp_tl1_fwht256_rot_bf16` (step, norm, gate and output rotation in one launch; `selectDecodeRoute`) | HINT8 & HINT4L (BF16 state) | `M = 1` (decode) | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_dec_bf16_tl8` | HINT8 & HINT4L (BF16 state) | `M = 8` (non-verify exact prompt tail) | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_lin_bf16_tl2` | HINT8 & HINT4L (BF16 state, linear verify) | `M = 2` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_lin_bf16_tl3` | HINT8 & HINT4L (BF16 state, linear verify) | `M = 3` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_lin_bf16_tl4` | HINT8 & HINT4L (BF16 state, linear verify) | `M = 4` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_lin_bf16_tl5` | HINT8 & HINT4L (BF16 state, linear verify) | `M = 5` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_lin_bf16_tl6` | HINT8 & HINT4L (BF16 state, linear verify) | `M = 6` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_lin_bf16_tl7` | HINT8 & HINT4L (BF16 state, linear verify) | `M = 7` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_lin_bf16_tl8` | HINT8 & HINT4L (BF16 state, linear verify) | `M = 8` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_tree_bf16_tl3` | HINT8 & HINT4L (BF16 state, DFlash2 tree verify) | `M = 3` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_tree_bf16_tl4` | HINT8 & HINT4L (BF16 state, DFlash2 tree verify) | `M = 4` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_tree_bf16_tl5` | HINT8 & HINT4L (BF16 state, DFlash2 tree verify) | `M = 5` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_tree_bf16_tl6` | HINT8 & HINT4L (BF16 state, DFlash2 tree verify) | `M = 6` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_tree_bf16_tl7` | HINT8 & HINT4L (BF16 state, DFlash2 tree verify) | `M = 7` | `src/routes/forward_dataflow.zig` |
| `gdn` | `gdn_step_split4_ver_tree_bf16_tl8` | HINT8 & HINT4L (BF16 state, DFlash2 tree verify) | `M = 8` | `src/routes/forward_dataflow.zig` |

### 5.3 QSA (`qsa` — 13 Unified Graphs + Permanent `qsa_attn_gate_mul_quant_prefill_bf16`)

| Group | Form | Pack | Row range | Call site |
| --- | --- | --- | --- | --- |
| `qsa` | `qsa_decode_merge_gate_bf16` | oQ4e (sparse + MTP; `pre_sigmoid_bf16`, `row_major_m_hq`) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `qsa` | `qsa_decode_merge_gate_rot_bf16` | HINT (sparse decode `M = 1` + verify `M = 2..8`; `raw_exact_exp`, `row_major_m_hq`) | `M = 1..8` | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `qsa` | `qsa_attn_gate_epi_bf16` | oQ4e (standalone gate+transpose) | `M = 1..16` | `src/routes/forward_dataflow.zig` |
| `qsa` | `qsa_attn_gate_epi_rot_bf16` | HINT8 & HINT4L (all decode/verify/short-tail gate behind legacy dense/sparse: `rpt=1` for `M=1..8`, `rpt=8` for `M=9..12`; replaces deleted `encodeAttnGateMulRot`) | `M = 1..12` | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` (`QsaServingPolicy.hintGateEpilogue`) |
| `qsa` | `qsa_attn_gate_mul_quant_prefill_bf16` | HINT8 & HINT4L (permanent prompt epilogue; `qsa_attn_gate_epi_quant_i8` has 0 launches & is not prewarmed/captured) | `M >= 13` (prefill `13..18432`) | `src/routes/forward_dataflow.zig` (`QsaServingPolicy.useMainAttnGateMulQuantPrefill`) |
| `qsa` | `qsa_dense_sdpa_u_p1_chains_bf16` | oQ4e (`<1024`) + HINT8 & HINT4L (`1..2051`), contiguous KV | oQ4e: `M = 1..16` (`<=8`-row slices `>8`); HINT: `M = 1`, `M = 2..4` (`kv_pos >= 800`), `M = 6..8` (`rows == 5`, `rows > 8`, `2..4 < 800` -> `main` dense) | `src/routes/forward_dataflow.zig` (`QsaServingPolicy`); `src/shared/drafter_mtp.zig` |
| `qsa` | `qsa_dense_sdpa_u_p2_chains_bf16` | oQ4e (`1024..2051`), contiguous KV | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `qsa` | `qsa_dense_sdpa_u_p1_sep_chains_bf16` | HINT8 & HINT4L (`1..2051`), RO live KV + `cand_{k,v}` | `M = 6..8`, and `M = 2..4` at `kv_pos >= 800` (`rows == 5`, `rows > 8`, and `rows in 2..4 && kv_pos < 800` -> `encodeDenseSdpaTreeD256`) | `src/routes/forward_dataflow.zig` (`QsaServingPolicy.useLegacyHintDenseSdpa`) |
| `qsa` | `qsa_dense_sdpa_u_p1_sep_tree_chains_bf16` | HINT8 & HINT4L (`1..2051`), RO live KV + `cand_{k,v}` | `M = 6..8`, and `M = 3..4` at `kv_pos >= 800` (`rows == 5` and `rows in 3..4 && kv_pos < 800` -> `encodeDenseSdpaTreeD256`) | `src/routes/forward_dataflow.zig` (`QsaServingPolicy.useLegacyHintDenseSdpa`) |
| `qsa` | `qsa_dense_sdpa_u_p1_combine_bf16` | oQ4e (`<1024`, `pre_sigmoid_bf16`) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `qsa` | `qsa_dense_sdpa_u_p1_combine_rot_bf16` | HINT8 & HINT4L (`1..2051`, `raw_exact_exp`) | `M = 1`, `M = 6..8`, and `M = 2..4` at `kv_pos >= 800` | `src/routes/forward_dataflow.zig` (`QsaServingPolicy.useLegacyHintDenseSdpa`) |
| `qsa` | `qsa_dense_sdpa_u_p2_combine_bf16` | oQ4e (`1024..2051`, `pre_sigmoid_bf16`) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `qsa` | `qsa_pool_k_prep_with_tail_bf16` | HINT8, HINT4L, oQ4e (trunk, spec commit, MTP observe) | All `M` when `n_new > 0` (`n_new == 0` tail-only calls `copyStrided` directly) | `src/routes/forward_dataflow.zig` (`QsaServingPolicy.usePoolKWithTail`); `src/metal_executor.zig`; `src/shared/drafter_mtp.zig` |
| `qsa` | `qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16` | HINT8 & HINT4L (trunk + MTP) | `M = 1..32` | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |

> **Short-Prompt Slicing & Native MoE Form 1/2:** `encodeDenseSdpaUnified`, `encodeQsaDecodeMergeGate`, `encodeHcL1Unified`, and `encodeHcL2Unified` encode `M = 9..16` directly as `<= 8`-row slices inside the same command buffer using the exact same `M = 1..8` AOT pipelines (0-ULP per-row identity). `encodeMoeUnifiedVerify` executes natively across `M = 2..16` with zero slicing and zero RoutePack (Form 2 adjacent-row 3-launch on HINT8/HINT4L; Form 1 verbatim 2-launch `nax_bf16.moe_decode` on oQ4e).

### 5.4 HC (`hc` — 12 Graphs)

| Group | Form | Pack | Row range | Call site |
| --- | --- | --- | --- | --- |
| `hc` | `hc_unified_l1_hint8_noinj` | **BOTH HINT8 & HINT4L** (trunk + MTP; all 81 HC blocks are INT8 on disk) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig`; `src/shared/model_weights.zig` |
| `hc` | `hc_unified_l1_hint8_inj` | **BOTH HINT8 & HINT4L** (trunk + MTP; all 81 HC blocks are INT8 on disk) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig`; `src/shared/model_weights.zig` |
| `hc` | `hc_unified_l1_hint8_write_noinj` | **BOTH HINT8 & HINT4L** (trunk + MTP; all 81 HC blocks are INT8 on disk) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig`; `src/shared/model_weights.zig` |
| `hc` | `hc_unified_l1_hint8_write_inj` | **BOTH HINT8 & HINT4L** (trunk + MTP; all 81 HC blocks are INT8 on disk) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig`; `src/shared/model_weights.zig` |
| `hc` | `hc_unified_l2_hint8_noinj` | **BOTH HINT8 & HINT4L** (trunk + MTP) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `hc` | `hc_unified_l2_hint8_inj` | **BOTH HINT8 & HINT4L** (trunk + MTP) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `hc` | `hc_unified_l1_q8g64_noinj` | oQ4e (trunk + MTP) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `hc` | `hc_unified_l1_q8g64_inj` | oQ4e (trunk + MTP) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `hc` | `hc_unified_l1_q8g64_write_noinj` | oQ4e (trunk + MTP) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `hc` | `hc_unified_l1_q8g64_write_inj` | oQ4e (trunk + MTP) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `hc` | `hc_unified_l2_q8g64_noinj` | oQ4e (trunk + MTP) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
| `hc` | `hc_unified_l2_q8g64_inj` | oQ4e (trunk + MTP) | `M = 1..16` (`<=8`-row slices `>8`) | `src/routes/forward_dataflow.zig`; `src/shared/drafter_mtp.zig` |
