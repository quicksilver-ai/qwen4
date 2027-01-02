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
5. **Routes**: on a route outside `applies_to` the value is ignored (forced to the route default and logged when explicitly set) or refused. The row says which.

## A. Engine options (47)

| Choice | Option key | Type / range | Default (owner) | Checked at | Env override | Routes / off-route |
|---|---|---|---|---|---|---|
| Route (hint8, oq4e, rdna_gguf, rdna_hint) | `route` | choice `RequestedRoute` | `auto` | schema; open: `route.resolveRoute` against pack and backend | - | all |
| Prompt chunk size | `prefill_chunk` | int 0..u32 | 0 = auto (`route.PREFILL_CHUNKS`, memory) | schema; open: prefill chunk resolve + memory plan | - | all; AMD caps per chip |
| Prompt MoE router precision | `prefill_router` | choice `PrefillRouter` | `route.DEFAULT_PREFILL_ROUTER` | schema; open: `effectivePrefillRouter` | - | hint8; startup line says "does not apply" elsewhere |
| Prompt step interleave | `prefill_interleave` | choice `PrefillInterleave` | `route.DEFAULT_PREFILL_INTERLEAVE` (burst) | schema | - | all |
| PLE table place | `ple_mode` | choice `PleModeOption` | `auto` (`load_policy.choose`) | schema; open: `ple_storage.pleModeForRoute` | - | hint8, oq4e, rdna_hint; cached refused on rdna_gguf |
| PLE cache size | `ple_cache_mb` | int 0..u32 | `ple_storage.DEFAULT_PLE_CACHE_MB` | schema | - | hint8, oq4e, rdna_hint |
| Draft model folder | `draft_model` | path | "" | schema; open: `route.resolveDraftModelPath`; refused on rdna_hint | - | hint8, rdna_gguf |
| DFlash2 window | `drafter_window` | int 0..u32 | 0 | schema; open: `route.resolveDrafterWindowChecked`; refused with MTP | - | DFlash2 drafters |
| Prompt cache reuse | `prompt_reuse` | bool | true | schema | - | hint8, oq4e |
| Prompt precision | `prefill_precision` | choice `PrefillPrecision` | `auto` | schema; open: `DecoderProfile.validatePrecisionOptions` | - | hint8, oq4e |
| KV cache precision | `kv_cache` | choice auto, bf16 | `auto` | schema; open: `DecoderProfile.validatePrecisionOptions` | - | hint8, oq4e |
| Decode precision | `decode_precision` | choice `DecodePrecision` | `auto` | schema; open: `DecoderProfile.validatePrecisionOptions` | - | hint8, oq4e, rdna_gguf |
| Prompt logits file (diagnostic) | `prompt_logits_dump` | path | "" | schema; open: file mode checks | - | all |
| Prompt logits from group steps (test only) | `prompt_logits_group` | int 0..SERVED_STEP_ROWS | 0 | schema; open: `engine_entry` refusal (needs hint8, dump, `group_rows >= value`) | - | hint8 |
| Copy trace (diagnostic) | `copy_trace` | bool | false | schema | - | all |
| Most rows of a group step | `group_rows` | int 16..128 | `step_kernels.BatchGroupPolicy.DEFAULT_HINT8_GROUP_ROWS` (32) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_ROWS` | hint8; oq4e forced 16 |
| Most rows of a step with drafts | `group_draft_rows` | int 16..128 | `step_kernels.BatchGroupPolicy.DRAFT_GROUP_MAX_ROWS` (16) | schema; open: `step_kernels.resolveGroupOptions` (`<= group_rows`) | `MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS` (clamps) | hint8; oq4e forced 16 |
| Requests that draft together | `group_draft_requests` | int 1..256 | `step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_REQUESTS` (2) | schema; open: `step_kernels.resolveGroupOptions` (`<= group_rows`, `<= group_draft_rows`) | `MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS` (clamps) | hint8; oq4e forced 1 |
| Dense layers of a group step | `group_dense` | choice pieces, bf16, int8 | `step_kernels.GroupDense.DEFAULT_SERVED` (int8) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_DENSE` 0/1/2 | hint8; oq4e forced pieces |
| Wide HC | `group_hc` | bool | `step_kernels.GroupHcPolicy.DEFAULT_SERVED` (true) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_HC` | hint8 (JHS trunk); oq4e forced off |
| MoE experts of a group step | `group_experts` | choice unified, regdirect | `step_kernels.GroupExperts.DEFAULT_SERVED` (regdirect) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_EXPERTS` | hint8 (HINT4v2 >= 24r); oq4e forced unified |
| Q2 LM head of a group step | `group_q2_head` | bool | `step_kernels.Q2LmHeadPolicy.GROUP_Q2_HEAD_SERVED` (false) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_Q2_HEAD` | hint8 (packs with `lm_head_q2`; logs if absent); oq4e forced off |
| GDN INT8 out_proj of a group step | `group_gdn_quant` | bool | `step_kernels.GroupGdnQuantPolicy.DEFAULT_SERVED` (false) | schema; open: `step_kernels.resolveGroupOptions` (needs `group_dense=int8`) | `MLX_SERVE_QWEN4_GROUP_GDN_QUANT` | hint8; oq4e forced off |
| Group draft width bucket 2 | `group_w2` | int 0..4 | `step_kernels.GROUP_WIDTH_DEFAULT` (0 = family default 4) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_W2` (clamps) | hint8; oq4e forced 0 |
| Group draft width bucket 4 | `group_w4` | int 0..4 | `step_kernels.GROUP_WIDTH_DEFAULT` (0 = family default 4 hint8 / 3 hint4l+HINTv2) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_W4` (clamps) | hint8; oq4e forced 0 |
| Group draft width bucket 8 | `group_w8` | int 0..4 | `step_kernels.GROUP_WIDTH_DEFAULT` (0 = family default 4) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_W8` (clamps) | hint8; oq4e forced 0 |
| Group draft width bucket 16 | `group_w16` | int 0..4 | `step_kernels.GROUP_WIDTH_DEFAULT` (0 = family default 4) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_W16` (clamps) | hint8; oq4e forced 0 |
| Group draft width bucket 32 | `group_w32` | int 0..4 | `step_kernels.GROUP_WIDTH_DEFAULT` (0 = family default 4) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_W32` (clamps) | hint8; oq4e forced 0 |
| Group draft width bucket 64 | `group_w64` | int 0..4 | `step_kernels.GROUP_WIDTH_DEFAULT` (0 = family default 4) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_W64` (clamps) | hint8; oq4e forced 0 |
| Group draft width bucket 128 | `group_w128` | int 0..4 | `step_kernels.GROUP_WIDTH_DEFAULT` (0 = family default 4) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_W128` (clamps) | hint8; oq4e forced 0 |
| Group draft width bucket 256 | `group_w256` | int 0..4 | `step_kernels.GROUP_WIDTH_DEFAULT` (0 = family default 2) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_W256` (clamps) | hint8; oq4e forced 0 |
| Online group width auto-planner | `group_auto_w` | bool | `step_kernels.GROUP_AUTO_W_DEFAULT` (false) | schema; open: `step_kernels.resolveGroupOptions` (refuses with any `group_wN > 0`) | `MLX_SERVE_QWEN4_GROUP_AUTO_W` | hint8; oq4e forced false |
| Right-pad ragged linear chains | `group_ragged_pad` | bool | `step_kernels.GROUP_RAGGED_PAD_DEFAULT` (true) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_RAGGED_PAD` | hint8; oq4e forced true |
| Group copy-draft width budget | `group_max_copy_w` | int -1..8 | `step_kernels.GROUP_MAX_COPY_W_DEFAULT` (-1 = target width; 0 = uncap to 8) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_GROUP_MAX_COPY_W` (clamps) | hint8; oq4e forced -1 |
| HINT4L Coop/unpack minimum M | `h4l_unpack_min_m` | int 1..u32 | `step_kernels.HINT4L_UNPACK_MIN_M` (512) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M` | hint8 (HINT4L only; HINT4v2 ignores); oq4e forced 512 |
| HINT4L inline Stage-1 max M | `h4l_inline_s1_max_m` | int 0..5120 | `step_kernels.HINT4L_INLINE_S1_MAX_M` (5120) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_H4L_INLINE_S1_MAX_M` (clamps) | hint8 (HINT4L only); oq4e forced 5120 |
| HINT4L inline Stage-2 max M | `h4l_inline_s2_max_m` | int 0..7168 | `step_kernels.HINT4L_INLINE_S2_MAX_M` (7168) | schema; open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_H4L_INLINE_S2_MAX_M` (clamps) | hint8 (HINT4L only); oq4e forced 7168 |
| Q2 Pass-2 rerank candidate K | `q2_rerank_k` | int 16 or 32 | `step_kernels.Q2_RERANK_K_DEFAULT` (32) | schema + `route.parseOptionsJsonWithDiag` (refuses 17..31); open: `step_kernels.resolveGroupOptions` | `MLX_SERVE_QWEN4_Q2_RERANK_K` | hint8; oq4e forced 32 |
| PLE n-gram table folder | `ngram_table` | path | `""` (`config.json` / sibling folder) | schema; open: `draft_options.resolveDraftLoadOptions` + `metal_executor.openExternalPleIndex` / `rdna_hint_weights.openExternalPleIndex` (relative paths resolve against `model_dir`, matching `draft_model`; refuses missing/empty naming `engine_options.ngram_table` or env var) | `MLX_SERVE_QWEN4_NGRAM_TABLE` | hint8, oq4e, rdna_hint (logs inactive if pack embeds its own PLE table or has no PLE layers); ignored (logged) on rdna_gguf |
| MTP weights form | `mtp_quant` | choice `MtpQuant` (`q4`, `bf16`) | `draft_options.MtpQuant.DEFAULT` (`q4`) | schema; open: `draft_options.resolveDraftLoadOptions` | `MLX_SERVE_QWEN4_MTP_Q4` (strict: 0/1/true/false/on/off) | hint8, oq4e; ignored (logged) on rdna_gguf, rdna_hint |
| MTP speculative depth | `mtp_depth` | int -1..7 | `draft_options.MTP_DEPTH_AUTO` (-1: 4 on `oq4e`, 0 on `hint8`) | schema; open: `draft_options.resolveDraftLoadOptions` + `metal_executor.planOpenForPleMode` (refuses `> 0` on non-verifiable pack naming `engine_options.mtp_depth` or env var) | `MLX_SERVE_QWEN4_MTP_DEPTH` (strict: -1 or >= 0, clamps > 7) | hint8, oq4e; ignored (logged) on rdna_gguf, rdna_hint |
| DFlash2 weight bits | `dflash2_bits` | int 4 or 16 | `draft_options.DFLASH2_BITS_DEFAULT` (4) | schema + `route.parseOptionsJsonWithDiag` (refuses values != 4, 16); open: `draft_options.resolveDraftLoadOptions` | `MLX_SERVE_QWEN4_DFLASH2_BITS` (strict: 4/16/0) | hint8; ignored (logged) elsewhere |
| DFlash2 most drafts | `dflash2_max_draft` | int 0..7 | `draft_options.DFLASH2_MAX_DRAFT_DEFAULT` (0 = drafter `config.json` default) | schema; open: `draft_options.resolveDraftLoadOptions` -> `MetalExecutor` / `RdnaDFlash2State` | `MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT` (strict: 0..7) | hint8, rdna_gguf; ignored (logged) on oq4e, rdna_hint |
| DFlash2 trunk tap mode | `dflash2_tap` | choice `DFlash2TapMode` (`attn_mix`, `mlp_mix`, `mean`, `sum`, `stream0`) | `draft_options.DFLASH2_TAP_DEFAULT` (`attn_mix`) | schema; open: `draft_options.resolveDraftLoadOptions` | `MLX_SERVE_QWEN4_DFLASH2_TAP` (strict) | hint8; ignored (logged) elsewhere |
| DFlash2 layer index shift | `dflash2_layer_shift` | int -4..4 | `draft_options.DFLASH2_LAYER_SHIFT_DEFAULT` (1) | schema; open: `draft_options.resolveDraftLoadOptions` -> `DFlash2Config.validateTrunkLayers` | `MLX_SERVE_QWEN4_DFLASH2_LAYER_SHIFT` (strict: -4..4) | hint8, rdna_gguf; ignored (logged) on oq4e, rdna_hint |
| DFlash2 selector tree max nodes | `dflash2_tree_w` | int 2..8 | `draft_options.DFLASH2_TREE_W_DEFAULT` (8) | schema; open: `draft_options.resolveDraftLoadOptions` -> `drafter_dflash2.configuredSelectorWithDraftOptions` | `MLX_SERVE_QWEN4_DFLASH2_TREE_W` (strict: 2..8) | hint8; ignored (logged) elsewhere |
| DFlash2 selector tree max children | `dflash2_tree_max_ch` | int 1..8 | `draft_options.DFLASH2_TREE_MAX_CH_DEFAULT` (3) | schema; open: `draft_options.resolveDraftLoadOptions` -> `drafter_dflash2.configuredSelectorWithDraftOptions` | `MLX_SERVE_QWEN4_DFLASH2_TREE_MAX_CH` (strict: 1..8) | hint8; ignored (logged) elsewhere |

## B. Planned engine options

None. All Section B options have moved to Section A; the 6 DFlash2 EV/calibration float tuning constants stay named constants in code (`src/shared/drafter_dflash2.zig`) with test-only env overrides listed in Section C (read once at open and logged via `draft_env=`).

## C. Variables that stay variables

- Diagnostics (read once at open, never a kernel choice):
  - `MLX_SERVE_QWEN4_FALLBACK_DEBUG`
  - `MLX_SERVE_QWEN4_VERIFY_PROFILE`
  - `MLX_SERVE_QWEN4_COMMIT_PROFILE`
  - `MLX_SERVE_QWEN4_MTP_ROUND_TRACE`
  - `MLX_SERVE_QWEN4_KERNEL_LOG`
  - `MLX_SERVE_QWEN4_ROUND_LADDER`
- DFlash2 EV/calibration float tuning overrides (test-only; named constants in `src/shared/drafter_dflash2.zig`, read once at open and logged in `draft_env=`):
  - `MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W`
  - `MLX_SERVE_QWEN4_DFLASH2_EV_STEP_MS` (per machine, becomes an option when a cell shows another value, needs a range for `number` in the schema first)
  - `MLX_SERVE_QWEN4_DFLASH2_EV_BASE_MS` (per machine, becomes an option when a cell shows another value, needs a range for `number` in the schema first)
  - `MLX_SERVE_QWEN4_DFLASH2_CALIB_SLOPE`
  - `MLX_SERVE_QWEN4_DFLASH2_CALIB_DECAY`
  - `MLX_SERVE_QWEN4_DFLASH2_TRUE_MASS`
- Tests and build only:
  - `QWEN4_HOST_TEST`
  - `QWEN4_RDNA_HSACO_PATH` (build-time only in `build.zig`)
  - `MLX_SERVE_QWEN4_MTP_FORCE_FILE`

## D. Choices without a recipe key (kernel borders owned by step_forms, not by a recipe)

Kernel contract limits (`HC_DEC_MAX_M`, `OQ4E_FUSED_MAX_ROWS`, `SOLO_JOINED_PREP_MAX_S`, `full_nax_sdpa_min_m`, `MTP_OQ4E_PREP_QK_DYN_MAX_ROWS`, and `StepForm` heuristics) are owned by `step_forms`, not recipes. No recipe may raise them; values exceeding them are refused at open.

## E. Enforcement

`tests/engine_options_doc_test.zig` verifies on every `zig build test` that:
1. Every `route.ENGINE_OPTIONS` key appears exactly once in Section A above (and in `README.md` under `### Engine Options (`).
2. Every `"MLX_SERVE_QWEN4_*"` and `"QWEN4_*"` string literal in `src/` and `groups/` appears in Section A or Section C above, and every runtime variable listed in Section A or Section C exists in `src/` or `groups/`.
