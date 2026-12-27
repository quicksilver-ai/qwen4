#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Deterministic AOT HSACO bundle builder for `quicksilver-ai/qwen4` (`routes/rdna`, #9).
#
# Links all Form B native RDNA assembly kernels (`rdna_matmul`, `rdna_moe`, `rdna_recurrent`,
# `rdna_attn`, `rdna_sampling`, `rdna_drafter`) and all Form A portable C++14 kernels
# (`fusion`, `formats`, `llm`) from a `quicksilver` tree into a single verified AMDGPU COv6
# HSACO archive (`qwen4_rdna_<chip>.hsaco`) for `gfx1151` (Strix Halo) or `gfx1201` (R9700).
#
# Usage:
#   scripts/build-rdna-hsaco.sh <quicksilver_root> <gfx1151|gfx1201> <output.hsaco>
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "usage: $0 <quicksilver_root> <gfx1151|gfx1201> <output.hsaco>" >&2
    exit 2
fi

QS_ROOT="$1"
CHIP="$2"
OUT_HSACO="$3"

case "$CHIP" in
    gfx1151|gfx1201) ;;
    *)
        echo "error: unsupported RDNA target chip '$CHIP' (expected gfx1151 or gfx1201)" >&2
        exit 2
        ;;
esac

CLANG="${CLANG:-$(command -v clang-19 || command -v clang)}"
LLVM_MC="${LLVM_MC:-$(command -v llvm-mc-19 || command -v llvm-mc)}"
LD_LLD="${LD_LLD:-$(command -v ld.lld-19 || command -v ld.lld)}"
LLVM_READELF="${LLVM_READELF:-$(command -v llvm-readelf-19 || command -v llvm-readelf)}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

OBJS=()

# 1. Assemble all Form B native `.s` kernels for $CHIP
ASM_GROUPS=(
    "rdna_sampling"
    "rdna_attn"
    "rdna_recurrent"
    "rdna_drafter"
    "rdna_matmul"
    "rdna_moe"
)

for grp in "${ASM_GROUPS[@]}"; do
    dir="$QS_ROOT/packages/groups/$grp/kernels/$CHIP"
    if [ ! -d "$dir" ]; then
        echo "error: missing Form B kernel directory: $dir" >&2
        exit 1
    fi
    for sfile in "$dir"/*.s; do
        [ -f "$sfile" ] || continue
        base="${grp}_$(basename "$sfile" .s)"
        obj="$TMP_DIR/${base}.o"
        "$LLVM_MC" -triple=amdgcn-amd-amdhsa -mcpu="$CHIP" -filetype=obj "$sfile" -o "$obj"
        OBJS+=("$obj")
    done
done

# 2. Compile all Form A portable C++14 `.qk.hpp` units for $CHIP (freestanding, precise, 0-spill)
FORM_A_UNITS=(
    "packages/groups/formats/kernels/qs_formats_quant.qk.hpp"
    "packages/groups/llm/kernels/qs_llm_argmax_partials.qk.hpp"
    "packages/groups/llm/kernels/qs_llm_core.qk.hpp"
    "packages/groups/fusion/kernels/qs_fusion_moe_group_dedup.qk.hpp"
    "packages/groups/fusion/kernels/qs_fusion_head_pick.qk.hpp"
    "packages/groups/fusion/kernels/qs_fusion_rdna_decode_ops.qk.hpp"
    "packages/groups/fusion/kernels/qs_fusion_rdna_qwen4_aux.qk.hpp"
)

for rel in "${FORM_A_UNITS[@]}"; do
    src="$QS_ROOT/$rel"
    if [ ! -f "$src" ]; then
        echo "error: missing Form A kernel unit: $src" >&2
        exit 1
    fi
    base="forma_$(basename "$rel" .qk.hpp)"
    s_out="$TMP_DIR/${base}.s"
    obj="$TMP_DIR/${base}.o"
    "$CLANG" -x hip --offload-arch="$CHIP" --cuda-device-only --no-offload-new-driver \
        -S -nogpulib -nogpuinc -O3 -Wall -Wextra -Werror \
        -fno-fast-math -ffp-contract=off \
        -I "$QS_ROOT/packages/groups/common/include" \
        -I "$(dirname "$src")" \
        "$src" -o "$s_out"
    "$LLVM_MC" -triple=amdgcn-amd-amdhsa -mcpu="$CHIP" -filetype=obj "$s_out" -o "$obj"
    OBJS+=("$obj")
done

# 3. Link single AOT HSACO bundle
mkdir -p "$(dirname "$OUT_HSACO")"
"$LD_LLD" -shared "${OBJS[@]}" -o "$OUT_HSACO"

# 4. Verify all 74 required Qwen4 + DFlash-2 kernel symbols are present in the final HSACO
REQUIRED_SYMBOLS=(
    pf_gemm_gdn_in_c512 pf_gemm_gdn_in_q8_c512 pf_gemm_gdn_ba_c512
    pf_gemm_qsa_in_c512 pf_gemm_qsa_in_q8_c512 pf_gemm_out_c512 pf_gemm_out_q8_c512
    pf_gemm_hc_dn_c512 pf_gemm_hc_up_c512
    pf_gemm_shexp_gu_c512 pf_gemm_shexp_gu_q8_c512 pf_gemm_shexp_dn_c512 pf_gemm_shexp_dn_q8_c512
    pf_gemm_bf16_router_c512 pf_gemm_bf16_ple_c512 pf_gemm_bf16_indexer_c512
    pf_gemm_moe_gu_iq4xs_c512 pf_gemm_moe_gu_q4k_c512 pf_gemm_moe_gu_q5k_c512
    pf_gemm_moe_dn_q5k_c512 pf_gemm_moe_dn_q6k_c512 pf_gemm_moe_combine
    k_moe_gu_iq4xs_b8_sr_q8 k_moe_gu_q4k_b8_sr_q8 k_moe_gu_q5k_b8_sr_q8
    k_moe_dn_q5k_b8_pipe k_moe_dn_q6k_b8_pipe
    k_gemv_q4_0_b8_fast k_gemv_q4_0_b8_k512 k_gemv_q8 k_gemv_q8_b8_fast k_gemv_q8_b8_k8192
    k_hc_up_mix_b8 k_shexp_gu_q4_0_b8 k_lmhead_q4_0_b8_r128
    pf_gdn_scan k_delta128_b8_fast k_delta128_b8_sparse k_delta128_cb
    k_qsa_score k_qsa_topk k_qsa_attn k_qsa_combine k_qsa_attn_pf k_qsa_samp_topk
    k_df_causal_gqa k_df_dyn_conv k_df_gemv_q4_0_b8 k_df_gemv_q8_b8
    k_df_lmhead_q4_0_b7_topk16_r128 k_df_topk16_s2_r128
    qs_fmt_quant_q8_1_f32 qs_llm_argmax_partials_f32
    qs_fusion_pf_gemm_moe_group_u32 qs_fusion_moe_dedup_u32 qs_fusion_head_pick_toph_f32
    qs_fusion_gdn_norm_gate_q8_f32 qs_fusion_ple_conv_add_f32 qs_fusion_hc_comb_norm_q8_f32
    qs_fusion_init_hc_f32 qs_fusion_hc_norm_q8_f32 qs_fusion_hc_pre_mix_q8_f32
    qs_fusion_scale_silu_q8_f32 qs_fusion_conv4_silu_f32 qs_fusion_ple_gate_f32
    qs_fusion_qsa_qk_rope_f32 qs_fusion_qsa_iprep_f32 qs_fusion_qsa_pool_f16
    qs_fusion_moe_router_f32 qs_fusion_swiglu_q8_f32 qs_fusion_rowdot_f32
    qs_fusion_gemv_bf16_f32 qs_fusion_gemv_f32_f32 qs_fusion_rmsnorm_q8_f32 qs_fusion_df_qk_norm_rope_f32
    qs_fusion_copy_strided_f32 qs_llm_greedy_argmax_f32
)

SYMS="$("$LLVM_READELF" --dyn-syms "$OUT_HSACO" | awk '{print $NF}')"
MISSING=0
for sym in "${REQUIRED_SYMBOLS[@]}"; do
    if ! printf '%s\n' "$SYMS" | grep -qx "${sym}\.kd"; then
        echo "error: missing required HSACO kernel descriptor '${sym}.kd' in $OUT_HSACO" >&2
        MISSING=$((MISSING + 1))
    fi
done
if [ "$MISSING" -ne 0 ]; then
    exit 1
fi

echo "OK: built $OUT_HSACO for $CHIP (${#OBJS[@]} object files, all ${#REQUIRED_SYMBOLS[@]} required Qwen4 symbols verified)"
