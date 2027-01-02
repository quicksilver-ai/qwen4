# qwen4 recipe choices: one list

Every choice the engine makes between kernel families, precisions, sizes, or drafting settings has one row here. A choice or env variable in `src/` or `groups/` without a row fails `tests/engine_options_doc_test.zig`.

Update this file with each PR that adds, moves, or removes a choice.

## Rules for a row

1. **Option key**: the name in `route.ENGINE_OPTIONS`, with type, range, and `applies_to`.
2. **Default**: the constant that owns it. `default_json`, `min_int`, and `max_int` are built from that constant, never typed twice. The default equals today's behaviour.
3. **Checked at**:
   - "schema" means `qsrv`'s `checkEngineOptions` plus `route.parseOptionsJsonWithDiag`, before any load. `qsrv` names the recipe file on these refusals.
   - "open" names the function that refuses at open. Its refusal text carries `engine_options.<key>` (or the variable name when the environment set the value), so `qsrv` can name the source.
4. **Env**: a variable stays only as a test override, read once at open, logged to the host and in the startup line when it fits. Diagnostics and test-only variables are listed in Section C.
5. **Routes**: on a route-pinned open (`route != auto`), any explicitly passed option outside `applies_to` is refused fail-closed (`route.checkPinnedOffRoute`). On `route = auto`, off-route options log one startup line (`qwen4: not used on <route>: ...`) and stay inactive.

## A. Engine options (34)

| Choice | Option key | Type / range | Default (owner) | Checked at | Env override | Routes / off-route |
|---|---|---|---|---|---|---|
| Route (hint8, oq4e, rdna_gguf, rdna_hint) | `route` | choice `RequestedRoute` | `auto` | schema; open: `route.resolveRoute` against pack and backend | - | all |
| Prompt chunk size | `prefill_chunk` | int 0..u32 | 0 = auto (`route.PREFILL_CHUNKS`, memory) | schema; open: prefill chunk resolve + memory plan | - | all; AMD caps per chip |
| Prompt MoE router precision | `prefill_router` | choice `PrefillRouter` | `route.DEFAULT_PREFILL_ROUTER` | schema; open: `effectivePrefillRouter` | - | hint8; refused if route pinned elsewhere, logged on `route=auto` |
| Prompt step interleave | `prefill_interleave` | choice `PrefillInterleave` | `route.DEFAULT_PREFILL_INTERLEAVE` (burst) | schema | - | all |
| PLE table place | `ple_mode` | choice `PleModeOption` | `auto` (`load_policy.choose`) | schema; open: `ple_storage.pleModeForRoute` | - | hint8, oq4e, rdna_gguf, rdna_hint (`cached` refused on `rdna_gguf`) |
| PLE cache size | `ple_cache_mb` | int 0..u32 | `ple_storage.DEFAULT_PLE_CACHE_MB` | schema | - | hint8, oq4e, rdna_hint |
| Draft model folder | `draft_model` | path | "" | schema; open: `route.resolveDraftModelPath`; validates on `oq4e` (DFlash2 disabled); refused on `rdna_hint` | - | hint8, oq4e, rdna_gguf |
| DFlash2 window | `drafter_window` | int 0..u32 | 0 | schema; open: `route.resolveDrafterWindowChecked`; refused on rdna_hint, logged if no DFlash2 loaded | - | DFlash2 drafters |
| Prompt cache reuse | `prompt_reuse` | bool | true | schema | - | hint8, oq4e |
| Prompt precision | `prefill_precision` | choice `PrefillPrecision` | `auto` | schema; open: `DecoderProfile.validatePrecisionOptions` | - | hint8, oq4e, rdna_gguf, rdna_hint (only `auto` wired on RDNA) |
| KV cache precision | `kv_cache` | choice auto, bf16 | `auto` | schema; open: `DecoderProfile.validatePrecisionOptions` | - | hint8, oq4e, rdna_gguf, rdna_hint |
| Decode precision | `decode_precision` | choice `DecodePrecision` | `auto` | schema; open: `DecoderProfile.validatePrecisionOptions` | - | hint8, oq4e, rdna_gguf, rdna_hint (`q4_0` refused outside `rdna_gguf`) |
| Prompt logits file (diagnostic) | `prompt_logits_dump` | path | "" | schema; open: file mode checks | - | all |
| Prompt logits from group steps (test only) | `prompt_logits_group` | int 0..SERVED_STEP_ROWS | 0 | schema; open: `engine_entry` refusal (needs hint8, dump, `group_rows >= value`) | - | hint8 |
| Copy trace (diagnostic) | `copy_trace` | bool | false | schema | - | all |
| Most rows of a group step | `group_rows` | int 16..128 | `step_kernels.BatchGroupPolicy.DEFAULT_HINT8_GROUP_ROWS` (32) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_ROWS` | hint8; refused if route pinned elsewhere, logged on `route=auto` |
| Most rows of a step with drafts | `group_draft_rows` | int 16..128 | `step_kernels.BatchGroupPolicy.DRAFT_GROUP_MAX_ROWS` (16) | schema; open: `step_kernels.resolveGroupOptions` (`<= group_rows`) | `MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS` (clamps) | hint8 |
| Requests that draft together | `group_draft_requests` | int 1..256 | `step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_REQUESTS` (2) | schema; open: `step_kernels.resolveGroupOptions` (`<= group_rows`, `<= group_draft_rows`) | `MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS` (clamps) | hint8 |
| Dense layers of a group step | `group_dense` | choice pieces, bf16, int8 | `step_kernels.GroupDense.DEFAULT_SERVED` (int8) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_DENSE` 0/1/2 | hint8 |
| Wide HC | `group_hc` | bool | `step_kernels.GroupHcPolicy.DEFAULT_SERVED` (true) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_HC` | hint8 (JHS trunk) |
| MoE experts of a group step | `group_experts` | choice unified, regdirect | `step_kernels.GroupExperts.DEFAULT_SERVED` (regdirect) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_EXPERTS` | hint8 (HINT4v2 >= `group_regdirect_min_m`) |
| Q2 LM head of a group step | `group_q2_head` | bool | `step_kernels.Q2LmHeadPolicy.GROUP_Q2_HEAD_SERVED` (false) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_Q2_HEAD` | hint8 (packs with `lm_head_q2`) |
| GDN INT8 out_proj of a group step | `group_gdn_quant` | bool | `step_kernels.GroupGdnQuantPolicy.DEFAULT_SERVED` (false) | schema; open: `step_kernels.resolveGroupOptions` (needs `group_dense=int8`) | `MLX_SERVE_QWEN4_GROUP_GDN_QUANT` | hint8 |
| Wide HC minimum row count | `group_hc_min_rows` | int 17..128 (proven wide HC range) | `step_kernels.GroupHcPolicy.MIN_ROWS` (17) | schema; open: `step_kernels.resolveGroupOptions` -> `Caps.fromBorders` -> `step_forms` + `forward_dataflow` + `served_capture` | - | hint8 |
| RegDirect MoE minimum row count | `group_regdirect_min_m` | int 24..128 (proven `turbonax#416` bit-exact range) | `step_kernels.MoeServingPolicy.HINT4V2_REGDIRECT_CANDIDATE_MIN_M` (24) | schema; open: `step_kernels.resolveGroupOptions` -> `Caps.fromBorders` -> `step_forms` + `forward_dataflow` + `served_capture` | - | hint8 |
| Group Q2 LM head minimum row count | `group_q2_head_min_m` | int 16..128 (proven wide Q2 range) | `step_kernels.Q2LmHeadPolicy.GROUP_Q2_HEAD_MIN_M` (16) | schema; open: `step_kernels.resolveGroupOptions` -> `Caps.fromBorders` -> `step_forms` + `forward_dataflow` + `served_capture` | - | hint8 |
| HINT8 unified MoE maximum M | `hint8_unified_max_m` | int 0..4 (`FUSED_MID_S2_MAX_M`) | `step_kernels.MoeServingPolicy.HINT8_UNIFIED_MAX_M` (4) | schema; open: `step_kernels.resolveGroupOptions` -> `Caps.fromBorders` -> `step_forms` + `forward_dataflow` + `drafter_mtp` + FC prewarm | - | hint8 (single-request decode/verify & batches; can change rounding vs 4) |
| HINT8 fused router-in-S1 row set | `hint8_fused_router_rows` | string (unique CSV in 1..4 or "") | `step_kernels.MoeServingPolicy.HINT8_FUSED_ROUTER_ROWS_DEFAULT` ("1,2,4") | schema + `route.parseOptionsJsonWithDiag`; open: `Caps.fromBorders` -> `step_forms` + `forward_dataflow` + `drafter_mtp` | - | hint8 (0-ULP vs standalone; single-request decode/verify & batches; rows above `hint8_unified_max_m` are ignored) |
| Packed HINT fused router-in-S1 row set | `packed_fused_router_rows` | string (unique CSV in 1..8 or "") | `step_kernels.MoeServingPolicy.PACKED_FUSED_ROUTER_ROWS_DEFAULT` ("1,2,3,4,5,6,7,8") | schema + `route.parseOptionsJsonWithDiag`; open: `Caps.fromBorders` -> `step_forms` + `forward_dataflow` + `drafter_mtp` | - | hint8 (0-ULP vs standalone; single-request decode/verify & batches) |
| PLE n-gram table folder | `ngram_table` | path | `""` (`config.json` / sibling folder) | schema; open: `draft_options.resolveDraftLoadOptions` + `openExternalPleIndex` (recipe path relative to `model_dir`; env var relative to CWD; refuses missing/empty naming `engine_options.ngram_table` or env var) | `MLX_SERVE_QWEN4_NGRAM_TABLE` | hint8, oq4e, rdna_hint (logs inactive if pack embeds its own PLE table or has no PLE layers) |
| MTP weights form | `mtp_quant` | choice `MtpQuant` (`q4`, `bf16`) | `draft_options.MtpQuant.DEFAULT` (`q4`) | schema; open: `draft_options.resolveDraftLoadOptions` | `MLX_SERVE_QWEN4_MTP_Q4` (strict: 0/1/true/false/on/off) | hint8, oq4e |
| MTP speculative depth | `mtp_depth` | int -1..7 | `draft_options.MTP_DEPTH_AUTO` (-1: 4 on `oq4e`, 0 on `hint8`) | schema; open: `draft_options.resolveDraftLoadOptions` + `metal_executor.planOpenForPleMode` | `MLX_SERVE_QWEN4_MTP_DEPTH` (strict: -1 or >= 0, clamps > 7) | hint8, oq4e |
| DFlash2 weight bits | `dflash2_bits` | int 4 or 16 | `draft_options.DFLASH2_BITS_DEFAULT` (4) | schema + `route.parseOptionsJsonWithDiag` (refuses values != 4, 16); open: `draft_options.resolveDraftLoadOptions` | `MLX_SERVE_QWEN4_DFLASH2_BITS` (strict: 4/16/0) | hint8 |
| DFlash2 most drafts | `dflash2_max_draft` | int 0..7 | `draft_options.DFLASH2_MAX_DRAFT_DEFAULT` (0 = drafter `config.json` default) | schema; open: `draft_options.resolveDraftLoadOptions` -> `MetalExecutor` / `RdnaDFlash2State` | `MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT` (strict: 0..7) | hint8, rdna_gguf |

## B. Planned engine options

None. Candidate Batch 2 borders stay named constants in `src/shared/step_forms.zig` unless measured data justifies exposing them (`quicksilver#2455`).

## C. Variables that stay variables

- Diagnostics (read once at open, never a kernel choice):
  - `MLX_SERVE_QWEN4_FALLBACK_DEBUG`
  - `MLX_SERVE_QWEN4_VERIFY_PROFILE`
  - `MLX_SERVE_QWEN4_COMMIT_PROFILE`
  - `MLX_SERVE_QWEN4_MTP_ROUND_TRACE`
  - `MLX_SERVE_QWEN4_KERNEL_LOG`
  - `MLX_SERVE_QWEN4_ROUND_LADDER`
- Internal/experimental tuning overrides (test-only; not exposed as recipe `ENGINE_OPTIONS` per `quicksilver#2455`):
  - `MLX_SERVE_QWEN4_GROUP_W2`
  - `MLX_SERVE_QWEN4_GROUP_W4`
  - `MLX_SERVE_QWEN4_GROUP_W8`
  - `MLX_SERVE_QWEN4_GROUP_W16`
  - `MLX_SERVE_QWEN4_GROUP_W32`
  - `MLX_SERVE_QWEN4_GROUP_W64`
  - `MLX_SERVE_QWEN4_GROUP_W128`
  - `MLX_SERVE_QWEN4_GROUP_W256`
  - `MLX_SERVE_QWEN4_GROUP_AUTO_W`
  - `MLX_SERVE_QWEN4_GROUP_RAGGED_PAD`
  - `MLX_SERVE_QWEN4_GROUP_MAX_COPY_W`
  - `MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M`
  - `MLX_SERVE_QWEN4_H4L_INLINE_S1_MAX_M`
  - `MLX_SERVE_QWEN4_H4L_INLINE_S2_MAX_M`
  - `MLX_SERVE_QWEN4_Q2_RERANK_K`
  - `MLX_SERVE_QWEN4_DFLASH2_TAP`
  - `MLX_SERVE_QWEN4_DFLASH2_LAYER_SHIFT`
  - `MLX_SERVE_QWEN4_DFLASH2_TREE_W`
  - `MLX_SERVE_QWEN4_DFLASH2_TREE_MAX_CH`
  - `MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W`
  - `MLX_SERVE_QWEN4_DFLASH2_EV_STEP_MS`
  - `MLX_SERVE_QWEN4_DFLASH2_EV_BASE_MS`
  - `MLX_SERVE_QWEN4_DFLASH2_CALIB_SLOPE`
  - `MLX_SERVE_QWEN4_DFLASH2_CALIB_DECAY`
  - `MLX_SERVE_QWEN4_DFLASH2_TRUE_MASS`
- Tests and build only:
  - `QWEN4_HOST_TEST`
  - `QWEN4_RDNA_HSACO_PATH` (build-time only in `build.zig`)
  - `MLX_SERVE_QWEN4_MTP_FORCE_FILE`

## D. Choices without a recipe key (kernel borders owned by step_forms, not by a recipe)

Kernel contract limits (`HC_DEC_MAX_M`, `OQ4E_FUSED_MAX_ROWS`, `SOLO_JOINED_PREP_MAX_S`, `full_nax_sdpa_min_m`, `MTP_OQ4E_PREP_QK_DYN_MAX_ROWS`, and within-family `turbonax_*` selectors) are owned by kernel groups and `step_forms`, not recipes. No recipe may raise them; values exceeding them are refused at open.

## E. Enforcement

`tests/engine_options_doc_test.zig` verifies on every `zig build test` that:
1. Every `route.ENGINE_OPTIONS` key appears exactly once in Section A above (and in `README.md` under `### Engine Options (`).
2. Every `"MLX_SERVE_QWEN4_*"` and `"QWEN4_*"` string literal in `src/` and `groups/` appears in Section A or Section C above, and every runtime variable listed in Section A or Section C exists in `src/` or `groups/`.
