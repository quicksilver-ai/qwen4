#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Deterministic AOT HSACO bundle builder for `quicksilver-ai/qwen4` (`routes/rdna`, #9).
#
# Links all Form B native RDNA assembly kernels (`rdna_matmul`, `rdna_moe`, `rdna_recurrent`,
# `rdna_attn`, `rdna_sampling`, `rdna_drafter`) and all Form A portable C++14 kernels
# (`fusion`, `formats`, `llm`, including Quicksilver's KGDAG-generated
# `qs_fus__llm_greedy_argmax_f32`) from a `quicksilver` tree into a single verified AMDGPU COv6
# HSACO archive (`qwen4_rdna_<chip>.hsaco`) for `gfx1151` (Strix Halo) or `gfx1201` (R9700).
#
# Usage:
#   scripts/build-rdna-hsaco.sh <quicksilver_root> <gfx1151|gfx1201> <output.hsaco> [argmax_unit.qk.hpp]
#
# If `[argmax_unit.qk.hpp]` is omitted and `zig` is installed, this script generates
# `qs_fus__llm_greedy_argmax_f32` directly from `<quicksilver_root>` via `qs-fusion-gen`.
# On hosts without `zig`, generate it once from `qwen4` with `zig build rdna-argmax-unit`
# (`zig-out/share/qs_fus__llm_greedy_argmax_f32.qk.hpp`) and pass it as the 4th argument.
set -euo pipefail

if [ "$#" -lt 3 ] || [ "$#" -gt 5 ]; then
    echo "usage: $0 <quicksilver_root> <gfx1151|gfx1201> <output.hsaco> [argmax_unit.qk.hpp] [hint_qs_root]" >&2
    exit 2
fi

QS_ROOT="$1"
CHIP="$2"
OUT_HSACO="$3"
ARGMAX_UNIT="${4:-}"
HINT_QS_ROOT="${5:-$QS_ROOT}"

case "$CHIP" in
    gfx1151|gfx1201) ;;
    *)
        echo "error: unsupported RDNA target chip '$CHIP' (expected gfx1151 or gfx1201)" >&2
        exit 2
        ;;
esac

if [ ! -f "$QS_ROOT/src/metal/qs_nonfinite.h" ]; then
    echo "error: missing required header: $QS_ROOT/src/metal/qs_nonfinite.h" >&2
    exit 1
fi

# Resolve a matched LLVM toolchain (`clang` + `llvm-mc` + `ld.lld` + `llvm-readelf`) from
# the same bin directory so assembler directives always match the compiler version.
if [ -z "${CLANG:-}" ]; then
    if command -v clang-19 >/dev/null 2>&1; then
        CLANG="$(command -v clang-19)"
    elif [ -x /opt/rocm/llvm/bin/clang ]; then
        CLANG="/opt/rocm/llvm/bin/clang"
    else
        CLANG="$(command -v clang)"
    fi
fi
LLVM_BIN_DIR="$(dirname "$CLANG")"
LLVM_SUFFIX=""
case "$(basename "$CLANG")" in
    clang-*) LLVM_SUFFIX="-${CLANG##*-}" ;;
esac
resolve_llvm_tool() {
    local name="$1"
    if [ -x "$LLVM_BIN_DIR/${name}${LLVM_SUFFIX}" ]; then
        printf '%s\n' "$LLVM_BIN_DIR/${name}${LLVM_SUFFIX}"
    elif [ -x "$LLVM_BIN_DIR/${name}" ]; then
        printf '%s\n' "$LLVM_BIN_DIR/${name}"
    else
        command -v "${name}${LLVM_SUFFIX}" || command -v "$name"
    fi
}
LLVM_MC="${LLVM_MC:-$(resolve_llvm_tool llvm-mc)}"
LD_LLD="${LD_LLD:-$(resolve_llvm_tool ld.lld)}"
LLVM_READELF="${LLVM_READELF:-$(resolve_llvm_tool llvm-readelf)}"

export LC_ALL=C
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
        if [ "$CHIP" = "gfx1151" ]; then
            "$LLVM_MC" -triple=amdgcn-amd-amdhsa -mcpu="$CHIP" -mattr=+wavefrontsize32 -filetype=obj "$sfile" -o "$obj"
        else
            "$LLVM_MC" -triple=amdgcn-amd-amdhsa -mcpu="$CHIP" -filetype=obj "$sfile" -o "$obj"
        fi
        OBJS+=("$obj")
    done
done

# 2. Compile all Form A portable C++14 `.qk.hpp` units for $CHIP (freestanding, precise, 0-spill)
FORM_A_UNITS=(
    "packages/groups/formats/kernels/qs_formats_quant.qk.hpp"
    "packages/groups/llm/kernels/qs_llm_argmax_partials.qk.hpp"
    "packages/groups/fusion/kernels/qs_fusion_moe_group_dedup.qk.hpp"
    "packages/groups/fusion/kernels/qs_fusion_head_pick.qk.hpp"
    "packages/groups/fusion/kernels/qs_fusion_rdna_decode_ops.qk.hpp"
    "packages/groups/fusion/kernels/qs_fusion_rdna_qwen4_aux.qk.hpp"
)

compile_form_a() {
    local src="$1"
    local base="$2"
    local extra_inc="${3:-$QS_ROOT/packages/groups/formats/kernels}"
    local common_inc="${4:-$QS_ROOT/packages/groups/common/include}"
    local denorm_flag="${5:-}"
    local s_out="$TMP_DIR/${base}.s"
    local obj="$TMP_DIR/${base}.o"
    local extra_flags=()
    if [ -n "$denorm_flag" ]; then
        extra_flags+=("$denorm_flag")
    fi
    "$CLANG" -x hip --offload-arch="$CHIP" --cuda-device-only --no-offload-new-driver \
        -cuid="$base" \
        -S -nogpulib -nogpuinc -O3 -Wall -Wextra -Werror \
        -fno-fast-math -ffp-contract=off "${extra_flags[@]}" \
        -I "$common_inc" \
        -I "$QS_ROOT/src/metal" \
        -I "$extra_inc" \
        -I "$(dirname "$src")" \
        "$src" -o "$s_out"
    "$LLVM_MC" -triple=amdgcn-amd-amdhsa -mcpu="$CHIP" -filetype=obj "$s_out" -o "$obj"
    OBJS+=("$obj")
}

for rel in "${FORM_A_UNITS[@]}"; do
    src="$QS_ROOT/$rel"
    if [ ! -f "$src" ]; then
        echo "error: missing Form A kernel unit: $src" >&2
        exit 1
    fi
    compile_form_a "$src" "forma_$(basename "$rel" .qk.hpp)"
done

# 2a. Assemble HF-head-order GDN kernels (`pf_gdn_scan_hf`, `k_delta128_{cb,b4_fast}_hf`)
#     when split from $QS_ROOT, and compile HINT2-8 v2 + universal INT8 WMMA Form A units
if [ "$HINT_QS_ROOT" != "$QS_ROOT" ]; then
    for hf_k in pf_gdn_scan_hf k_delta128_cb_hf k_delta128_b4_fast_hf; do
        rel="packages/groups/rdna_recurrent/kernels/$CHIP/${hf_k}.s"
        [ -f "$QS_ROOT/$rel" ] && continue
        HINT_ASM_S="$HINT_QS_ROOT/$rel"
        if [ ! -f "$HINT_ASM_S" ]; then
            echo "error: missing HINT Form B kernel: $HINT_ASM_S" >&2
            exit 1
        fi
        HINT_ASM_OBJ="$TMP_DIR/hint_${hf_k}.o"
        if [ "$CHIP" = "gfx1151" ]; then
            "$LLVM_MC" -triple=amdgcn-amd-amdhsa -mcpu="$CHIP" -mattr=+wavefrontsize32 -filetype=obj "$HINT_ASM_S" -o "$HINT_ASM_OBJ"
        else
            "$LLVM_MC" -triple=amdgcn-amd-amdhsa -mcpu="$CHIP" -filetype=obj "$HINT_ASM_S" -o "$HINT_ASM_OBJ"
        fi
        OBJS+=("$HINT_ASM_OBJ")
    done
    if [ "$CHIP" = "gfx1151" ]; then
        HINT_GFX1151_ASM_PATHS=(
            "packages/groups/rdna_recurrent/kernels/gfx1151/pf_gdn_scan_h_hf_f32.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_gemm_wmma_b2_i8_w256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_gemm_wmma_b3_i8_w256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_gemm_wmma_b4_i8_w256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_gemm_wmma_b5_i8_w256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_gemm_wmma_b6_i8_w256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_gemm_wmma_b8_i8_w256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_gemm_wmma_b4_i8_n256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_gemm_wmma_b5_i8_n256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_gemm_wmma_b6_i8_n256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_gemm_wmma_b8_i8_n256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b4_i8_w256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b5_i8_w256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b6_i8_w256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b8_i8_w256.s"
            "packages/groups/rdna_matmul/kernels/gfx1151/pf_gemm_bf16_ba_c2048.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b2_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b3_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b4_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b5_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b6_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b8_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b2_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b3_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b4_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b5_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b6_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b8_i8_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b2_y16_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b3_y16_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b4_y16_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b5_y16_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b6_y16_w256.s"
            "packages/groups/rdna_moe/kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b8_y16_w256.s"
        )
        for rel in "${HINT_GFX1151_ASM_PATHS[@]}"; do
            [ -f "$QS_ROOT/$rel" ] && continue
            HINT_ASM_S="$HINT_QS_ROOT/$rel"
            if [ ! -f "$HINT_ASM_S" ]; then
                echo "error: missing HINT gfx1151 wave-tile Form B kernel: $HINT_ASM_S" >&2
                exit 1
            fi
            HINT_ASM_OBJ="$TMP_DIR/hint_$(basename "$rel" .s).o"
            "$LLVM_MC" -triple=amdgcn-amd-amdhsa -mcpu="$CHIP" -mattr=+wavefrontsize32 -filetype=obj "$HINT_ASM_S" -o "$HINT_ASM_OBJ"
            OBJS+=("$HINT_ASM_OBJ")
        done
    fi
fi

HINT_FORM_A_UNITS=(
    "packages/groups/formats/kernels/qs_formats_hint_v2_unpack.qk.hpp"
    "packages/groups/formats/kernels/qs_formats_hint_rot.qk.hpp"
    "packages/groups/rdna_matmul/kernels/qs_rdna_hint_gemv.qk.hpp"
    "packages/groups/rdna_matmul/kernels/qs_rdna_hint_wmma_i8.qk.hpp"
    "packages/groups/rdna_moe/kernels/qs_rdna_hint_moe_dec.qk.hpp"
    "packages/groups/rdna_moe/kernels/qs_rdna_hint_moe_wmma_i8.qk.hpp"
)

for rel in "${HINT_FORM_A_UNITS[@]}"; do
    src="$HINT_QS_ROOT/$rel"
    if [ ! -f "$src" ]; then
        echo "error: missing HINT Form A kernel unit: $src" >&2
        exit 1
    fi
    base="hint_$(basename "$rel" .qk.hpp)"
    compile_form_a "$src" "$base" "$HINT_QS_ROOT/packages/groups/formats/kernels" "$HINT_QS_ROOT/packages/groups/common/include" "-fdenormal-fp-math=ieee"
    s_out="$TMP_DIR/${base}.s"
    spills="$(grep -c 'private_segment_fixed_size: [^0]' "$s_out" || true)"
    if [ "$spills" -ne 0 ]; then
        echo "error: HINT kernel unit $rel has $spills non-zero spill descriptors on $CHIP" >&2
        exit 1
    fi
    n_k="$(grep -c '\.amdhsa_kernel ' "$s_out" || true)"
    n_d3="$(grep -c '\.amdhsa_float_denorm_mode_16_64 3' "$s_out" || true)"
    if [ "$n_k" -eq 0 ] || [ "$n_k" -ne "$n_d3" ]; then
        echo "error: HINT kernel unit $rel missing .amdhsa_float_denorm_mode_16_64 3 ($n_d3/$n_k) on $CHIP" >&2
        exit 1
    fi
done

# 2b. Compile Quicksilver's KGDAG-generated `qs_fus__llm_greedy_argmax_f32` unit
if [ -n "$ARGMAX_UNIT" ]; then
    if [ ! -f "$ARGMAX_UNIT" ]; then
        echo "error: missing generated argmax unit: $ARGMAX_UNIT" >&2
        exit 1
    fi
else
    if ! command -v zig >/dev/null 2>&1; then
        echo "error: zig not in PATH and no 4th arg [argmax_unit.qk.hpp] provided; run 'zig build rdna-argmax-unit' in qwen4 and pass zig-out/share/qs_fus__llm_greedy_argmax_f32.qk.hpp" >&2
        exit 1
    fi
    GEN_DIR="$TMP_DIR/qs_fusion_gen_out"
    ONLY_LIST="$TMP_DIR/argmax_only.txt"
    printf 'qs_fus__llm_greedy_argmax_f32\n' > "$ONLY_LIST"
    (cd "$QS_ROOT" && zig build qs-fusion-gen -Dprecompile-metal=false --prefix "$TMP_DIR/qs_prefix")
    "$TMP_DIR/qs_prefix/bin/qs-fusion-gen" --device-msl "$GEN_DIR" \
        --backend metal --only-file "$ONLY_LIST" \
        "$QS_ROOT/packages/groups/llm/kernels/llm_core.qkh.hpp"
    ARGMAX_UNIT="$GEN_DIR/llm_greedy_argmax_f32_metal.metal"
    if [ ! -f "$ARGMAX_UNIT" ]; then
        echo "error: qs-fusion-gen did not emit $ARGMAX_UNIT" >&2
        exit 1
    fi
fi

if ! grep -q "qs_fus__llm_greedy_argmax_f32" "$ARGMAX_UNIT"; then
    echo "error: argmax unit '$ARGMAX_UNIT' does not define qs_fus__llm_greedy_argmax_f32" >&2
    exit 1
fi
compile_form_a "$ARGMAX_UNIT" "forma_qs_fus__llm_greedy_argmax_f32"

# 3. Link single AOT HSACO bundle
mkdir -p "$(dirname "$OUT_HSACO")"
"$LD_LLD" -shared "${OBJS[@]}" -o "$OUT_HSACO"

# 4. Verify all required Qwen4 + DFlash-2 kernel symbols are present in the final HSACO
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
    k_gemv_q4_0_b8_fast k_gemv_q4_0_b8_k512 k_gemv_q8 k_gemv_q8_b8_exact k_gemv_q8_b8_fast k_gemv_q8_b8_k8192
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
    qs_fusion_copy_strided_f32 qs_fus__llm_greedy_argmax_f32
    # HINT2-8 v2 unpack, served FWHT-256 rot/quant/aux, W8A8 decode GEMV/MoE, and universal INT8 WMMA
    pf_gdn_scan_hf k_delta128_cb_hf k_delta128_b4_fast_hf
    qs_fmt_hint_v2_unpack_b2_i8 qs_fmt_hint_v2_unpack_b3_i8 qs_fmt_hint_v2_unpack_b4_i8
    qs_fmt_hint_v2_unpack_b5_i8 qs_fmt_hint_v2_unpack_b6_i8
    qs_fmt_hint_fwht256_quant_i8_w4 qs_fmt_hint_swiglu_fwht256_quant_i8_w4 qs_fmt_hint_swiglu_fwht256_quant_i8_w1
    qs_fmt_hint_scale_silu_fwht256_quant_i8 qs_fmt_hint_gdn_norm_gate_fwht256_q8
    qs_fmt_hint_hc_comb_norm_f32 qs_fmt_hint_hc_comb_norm_fwht256_q8
    qs_fmt_hint_hc_comb_norm_inj_f32 qs_fmt_hint_hc_comb_norm_fwht256_inj_q8
    qs_fmt_hint_hc_comb_moe16_norm_fwht256_inj_q8 qs_fmt_hint_hc_comb_moe16_norm_inj_f32
    qs_fmt_hint_gemm_f32_f32 qs_fmt_hint_mtp_eh_add_f32 qs_fmt_hint_embed_bf16_idx_f32
    qs_fmt_hint_inject_f32 qs_fmt_hint_gemm_bf16_tall qs_fmt_hint_router_bf16_m4
    qs_rdna_hint_gemv_q8_b4_m1 qs_rdna_hint_gemv_q8_b5_m1 qs_rdna_hint_gemv_q8_b6_m1 qs_rdna_hint_gemv_q8_b8_m1
    qs_rdna_hint_gemv_q8_b4_f32 qs_rdna_hint_gemv_q8_b5_f32 qs_rdna_hint_gemv_q8_b6_f32 qs_rdna_hint_gemv_q8_b8_f32
    qs_rdna_hint_gemv_q8_b4_k64 qs_rdna_hint_gemv_q8_b5_k64 qs_rdna_hint_gemv_q8_b6_k64 qs_rdna_hint_gemv_q8_b8_k64
    qs_rdna_hint_hc_up_mix_q8_b4_m1 qs_rdna_hint_hc_up_mix_q8_b5_m1 qs_rdna_hint_hc_up_mix_q8_b6_m1 qs_rdna_hint_hc_up_mix_q8_b8_m1
    qs_rdna_hint_hc_up_mix_q8_b4_m4 qs_rdna_hint_hc_up_mix_q8_b5_m4 qs_rdna_hint_hc_up_mix_q8_b6_m4 qs_rdna_hint_hc_up_mix_q8_b8_m4
    qs_rdna_hint_hc_up_mix_q8_b4_f32 qs_rdna_hint_hc_up_mix_q8_b5_f32 qs_rdna_hint_hc_up_mix_q8_b6_f32 qs_rdna_hint_hc_up_mix_q8_b8_f32
    qs_rdna_hint_pack_lmh_s4 qs_rdna_hint_pack_lmh_s4_b4 qs_rdna_hint_pack_lmh_s4_b5 qs_rdna_hint_pack_lmh_s4_b6
    qs_rdna_hint_lmh_draft_s4_m1 qs_rdna_hint_lmh_draft_s4_argmax_m1
    qs_rdna_hint_lmhead_argmax_b4 qs_rdna_hint_lmhead_argmax_b5 qs_rdna_hint_lmhead_argmax_b6 qs_rdna_hint_lmhead_argmax_b8
    qs_rdna_hint_lmhead_argmax_reduce
    qs_rdna_hint_gemm_wmma_b4_i8 qs_rdna_hint_gemm_wmma_b5_i8 qs_rdna_hint_gemm_wmma_b6_i8 qs_rdna_hint_gemm_wmma_b8_i8
    qs_rdna_hint_gemm_wmma_b4_i8_t128 qs_rdna_hint_gemm_wmma_b5_i8_t128 qs_rdna_hint_gemm_wmma_b6_i8_t128 qs_rdna_hint_gemm_wmma_b8_i8_t128
    qs_rdna_hint_gemm_wmma_b4_i8_m128_k256
    qs_rdna_hint_hc_up_mix_b4_i8 qs_rdna_hint_hc_up_mix_b5_i8 qs_rdna_hint_hc_up_mix_b6_i8 qs_rdna_hint_hc_up_mix_b8_i8
    qs_rdna_hint_hc_up_mix_rn_b4_i8 qs_rdna_hint_hc_up_mix_rn_b5_i8 qs_rdna_hint_hc_up_mix_rn_b6_i8 qs_rdna_hint_hc_up_mix_rn_b8_i8
    qs_rdna_hint_moe_gu_q8_b2_k64 qs_rdna_hint_moe_gu_q8_b3_k64 qs_rdna_hint_moe_gu_q8_b4_k64
    qs_rdna_hint_moe_gu_q8_b5_k64 qs_rdna_hint_moe_gu_q8_b6_k64 qs_rdna_hint_moe_gu_q8_b8_k64
    qs_rdna_hint_moe_gu_dedup_q8_b2_r4 qs_rdna_hint_moe_gu_dedup_q8_b3_r4 qs_rdna_hint_moe_gu_dedup_q8_b4_r4
    qs_rdna_hint_moe_gu_dedup_q8_b5_r4 qs_rdna_hint_moe_gu_dedup_q8_b6_r4 qs_rdna_hint_moe_gu_dedup_q8_b8_r4
    qs_rdna_hint_moe_dn_q8_b2_w1 qs_rdna_hint_moe_dn_q8_b3_w1 qs_rdna_hint_moe_dn_q8_b4_w1
    qs_rdna_hint_moe_dn_q8_b5_w1 qs_rdna_hint_moe_dn_q8_b6_w1 qs_rdna_hint_moe_dn_q8_b8_w1
    qs_rdna_hint_moe_dn_dedup_q8_b2_k32 qs_rdna_hint_moe_dn_dedup_q8_b3_k32 qs_rdna_hint_moe_dn_dedup_q8_b4_k32
    qs_rdna_hint_moe_dn_dedup_q8_b5_k32 qs_rdna_hint_moe_dn_dedup_q8_b6_k32 qs_rdna_hint_moe_dn_dedup_q8_b8_k32
    qs_rdna_hint_moe_tiles qs_rdna_hint_moe_group_any
    qs_rdna_hint_moe_gu_wmma_b2_i8_k256 qs_rdna_hint_moe_gu_wmma_b3_i8_k256 qs_rdna_hint_moe_gu_wmma_b4_i8_k256
    qs_rdna_hint_moe_gu_wmma_b5_i8_k256 qs_rdna_hint_moe_gu_wmma_b6_i8_k256 qs_rdna_hint_moe_gu_wmma_b8_i8_k256
    qs_rdna_hint_moe_dn_wmma_b2_i8_k256 qs_rdna_hint_moe_dn_wmma_b3_i8_k256 qs_rdna_hint_moe_dn_wmma_b4_i8_k256
    qs_rdna_hint_moe_dn_wmma_b5_i8_k256 qs_rdna_hint_moe_dn_wmma_b6_i8_k256 qs_rdna_hint_moe_dn_wmma_b8_i8_k256
    qs_rdna_hint_moe_gu_wmma_b2_i8_t32_k256 qs_rdna_hint_moe_gu_wmma_b3_i8_t32_k256 qs_rdna_hint_moe_gu_wmma_b4_i8_t32_k256
    qs_rdna_hint_moe_gu_wmma_b5_i8_t32_k256 qs_rdna_hint_moe_gu_wmma_b6_i8_t32_k256 qs_rdna_hint_moe_gu_wmma_b8_i8_t32_k256
    qs_rdna_hint_moe_dn_wmma_b2_i8_t32_k256 qs_rdna_hint_moe_dn_wmma_b3_i8_t32_k256 qs_rdna_hint_moe_dn_wmma_b4_i8_t32_k256
    qs_rdna_hint_moe_dn_wmma_b5_i8_t32_k256 qs_rdna_hint_moe_dn_wmma_b6_i8_t32_k256 qs_rdna_hint_moe_dn_wmma_b8_i8_t32_k256
    qs_rdna_hint_moe_gu_wmma_b2_i8_t64_n128_k128 qs_rdna_hint_moe_gu_wmma_b3_i8_t64_n128_k128 qs_rdna_hint_moe_gu_wmma_b4_i8_t64_n128_k128
    qs_rdna_hint_moe_gu_wmma_b5_i8_t64_n128_k128 qs_rdna_hint_moe_gu_wmma_b6_i8_t64_n128_k128 qs_rdna_hint_moe_gu_wmma_b8_i8_t64_n128_k128
    qs_rdna_hint_moe_dn_wmma_b2_i8_t64_n128_k128 qs_rdna_hint_moe_dn_wmma_b3_i8_t64_n128_k128 qs_rdna_hint_moe_dn_wmma_b4_i8_t64_n128_k128
    qs_rdna_hint_moe_dn_wmma_b5_i8_t64_n128_k128 qs_rdna_hint_moe_dn_wmma_b6_i8_t64_n128_k128 qs_rdna_hint_moe_dn_wmma_b8_i8_t64_n128_k128
    qs_rdna_hint_moe_dn_wmma_b2_y16_t64_n128_k128 qs_rdna_hint_moe_dn_wmma_b3_y16_t64_n128_k128 qs_rdna_hint_moe_dn_wmma_b4_y16_t64_n128_k128
    qs_rdna_hint_moe_dn_wmma_b5_y16_t64_n128_k128 qs_rdna_hint_moe_dn_wmma_b6_y16_t64_n128_k128 qs_rdna_hint_moe_dn_wmma_b8_y16_t64_n128_k128
    qs_rdna_hint_moe_gu_wmma_b2_i8_t128_n128_k64 qs_rdna_hint_moe_gu_wmma_b3_i8_t128_n128_k64 qs_rdna_hint_moe_gu_wmma_b4_i8_t128_n128_k64
    qs_rdna_hint_moe_gu_wmma_b5_i8_t128_n128_k64 qs_rdna_hint_moe_gu_wmma_b6_i8_t128_n128_k64 qs_rdna_hint_moe_gu_wmma_b8_i8_t128_n128_k64
    qs_rdna_hint_moe_dn_wmma_b2_i8_t128_n128_k64 qs_rdna_hint_moe_dn_wmma_b3_i8_t128_n128_k64 qs_rdna_hint_moe_dn_wmma_b4_i8_t128_n128_k64
    qs_rdna_hint_moe_dn_wmma_b5_i8_t128_n128_k64 qs_rdna_hint_moe_dn_wmma_b6_i8_t128_n128_k64 qs_rdna_hint_moe_dn_wmma_b8_i8_t128_n128_k64
    qs_rdna_hint_moe_dn_wmma_b2_y16_t128_n128_k64 qs_rdna_hint_moe_dn_wmma_b3_y16_t128_n128_k64 qs_rdna_hint_moe_dn_wmma_b4_y16_t128_n128_k64
    qs_rdna_hint_moe_dn_wmma_b5_y16_t128_n128_k64 qs_rdna_hint_moe_dn_wmma_b6_y16_t128_n128_k64 qs_rdna_hint_moe_dn_wmma_b8_y16_t128_n128_k64
)

if [ "$CHIP" = "gfx1151" ]; then
    REQUIRED_SYMBOLS+=(
        # Wave 1A ROCm/plasm 63fd4bb FP16-WMMA prefill (21 gfx1151 kernels)
        pf_gemm_h16o_gdn_in_c2048 pf_gemm_h16o_gdn_in_q8_c2048
        pf_gemm_h16_qsa_in_c2048 pf_gemm_h16_qsa_in_q8_c2048
        pf_gemm_h16_out_c2048 pf_gemm_h16_out_q8_c2048
        pf_gemm_h16_shexp_gu_c2048 pf_gemm_h16_shexp_gu_q8_c2048
        pf_gemm_h16a_shexp_dn_c2048 pf_gemm_h16a_shexp_dn_q8_c2048
        pf_gemm_ba_c2048 pf_gemm_hc_dn_c2048 pf_gemm_hc_upmix_c2048
        pf_gemm_bf16_router_c2048 pf_gemm_bf16_ple_c2048 pf_gemm_bf16_indexer_c2048
        pf_gemm_moe_hgu_iq4xs_c2048 pf_gemm_moe_hgu_q4k_c2048 pf_gemm_moe_hgu_q5k_c2048
        pf_gemm_moe_hdn_q5k_y16_c2048 pf_gemm_moe_hdn_q6k_y16_c2048
        # Wave 1B ROCm/plasm 63fd4bb auxiliary prefill & KV16 QSA (11 gfx1151 kernels)
        pf_gdn_scan_h pf_conv_c pf_hc_cn pf_hc_silu
        pf_misc_ple_gate pf_misc_ple_conv pf_misc_rowdot pf_misc_rowcopy
        pf_qsa_fattn_kv16 k_qsa_qk_rope_kv16 k_qsa_attn_kv16
        # Wave 1.5 ROCm/plasm 63fd4bb prefill MoE routing (2 gfx1151 kernels)
        pf_moe_group pf_moe_topk
        # Wave 2A ROCm/plasm 63fd4bb A B B A-proven decode winners (6 gfx1151 kernels)
        k_gemv_bf16 k_gemv_q8_b4_k256 k_dec_q8hc_k8192 k_gemv_q4_0_b4_fast
        k_dec_hc_comb_norm k_dec_router_dedup
        # Wave 2C ROCm/plasm 63fd4bb built-in blk.40 MTP=3 Q5_K prefill + decode (6 gfx1151 kernels)
        pf_misc_mtp_pack pf_gemm_mtp_eh_c2048 pf_gemm_mtp_hc_dn_c2048
        pf_gemm_mtp_hc_up_c2048 pf_gemm_mtp_kv_c2048 k_gemv_q5k
        # Wave 2D ROCm/plasm 63fd4bb B<=4 verify winner (1 gfx1151 kernel)
        k_delta128_b4_fast
        # Wave 2F ROCm/plasm 63fd4bb 64K MTP draft-only LM-head screen (2 gfx1151 kernels; drafts only)
        k_lmh_screen_b1 k_lmh_pick
        # Wave 2G ROCm/plasm 63fd4bb native router_dedup_b8, dec_hc_norm & GPU Q5_K embed (3 kernels)
        k_router_dedup_b8 k_dec_hc_norm qs_fusion_embed_q5k_idx_f32
        # Wave 2H ROCm/plasm 63fd4bb draft LM-head pick (1 kernel)
        k_head_pick_toph
        # Wave 2L ROCm/plasm 63fd4bb B=2..8 BF16 GEMV b8_fast (1 kernel)
        k_gemv_bf16_b8_fast
        # Wave 2M ROCm/plasm 63fd4bb direct FP16-WMMA QSA prefill attention on F16 KV (1 kernel)
        k_qsa_attn_pf_i8_kv16
        # Wave 2N native gfx1151 4-stream Q5_K GEMV (1 kernel)
        k_gemv_q5k_b4
        # Wave 2P native gfx1151 B<=4 BF16 GEMV b4_fast (1 kernel)
        k_gemv_bf16_b4_fast
        # Wave 2S ROCm/plasm 63fd4bb gfx1151 B<=4 LM-head + Q8 B4 (2 kernels)
        k_lmhead_q4_0_b4_r128 k_gemv_q8_b4_fast
        # Wave 4 gfx1151 hand-written wave-tile w256/n256/hc_up_mix/ba HINT2-8 & fused HF GDN (34 kernels)
        pf_gdn_scan_h_hf_f32 pf_gemm_bf16_ba_c2048
        qs_rdna_hint_gemm_wmma_b2_i8_w256 qs_rdna_hint_gemm_wmma_b3_i8_w256 qs_rdna_hint_gemm_wmma_b4_i8_w256
        qs_rdna_hint_gemm_wmma_b5_i8_w256 qs_rdna_hint_gemm_wmma_b6_i8_w256 qs_rdna_hint_gemm_wmma_b8_i8_w256
        qs_rdna_hint_gemm_wmma_b4_i8_n256 qs_rdna_hint_gemm_wmma_b5_i8_n256 qs_rdna_hint_gemm_wmma_b6_i8_n256 qs_rdna_hint_gemm_wmma_b8_i8_n256
        qs_rdna_hint_hc_up_mix_rn_b4_i8_w256 qs_rdna_hint_hc_up_mix_rn_b5_i8_w256 qs_rdna_hint_hc_up_mix_rn_b6_i8_w256 qs_rdna_hint_hc_up_mix_rn_b8_i8_w256
        qs_rdna_hint_moe_gu_wmma_b2_i8_w256 qs_rdna_hint_moe_gu_wmma_b3_i8_w256 qs_rdna_hint_moe_gu_wmma_b4_i8_w256
        qs_rdna_hint_moe_gu_wmma_b5_i8_w256 qs_rdna_hint_moe_gu_wmma_b6_i8_w256 qs_rdna_hint_moe_gu_wmma_b8_i8_w256
        qs_rdna_hint_moe_dn_wmma_b2_i8_w256 qs_rdna_hint_moe_dn_wmma_b3_i8_w256 qs_rdna_hint_moe_dn_wmma_b4_i8_w256
        qs_rdna_hint_moe_dn_wmma_b5_i8_w256 qs_rdna_hint_moe_dn_wmma_b6_i8_w256 qs_rdna_hint_moe_dn_wmma_b8_i8_w256
        qs_rdna_hint_moe_dn_wmma_b2_y16_w256 qs_rdna_hint_moe_dn_wmma_b3_y16_w256 qs_rdna_hint_moe_dn_wmma_b4_y16_w256
        qs_rdna_hint_moe_dn_wmma_b5_y16_w256 qs_rdna_hint_moe_dn_wmma_b6_y16_w256 qs_rdna_hint_moe_dn_wmma_b8_y16_w256
    )
elif [ "$CHIP" = "gfx1201" ]; then
    REQUIRED_SYMBOLS+=(
        # R9700 (gfx1201) ROCm/plasm 63fd4bb served kernels (26 kernels)
        k_qsa_qk_rope_kv16 k_qsa_attn_kv16 k_qsa_attn_pf_kv16
        pf_conv_c pf_misc_ple_gate pf_misc_ple_conv pf_misc_rowdot pf_misc_rowcopy pf_misc_mtp_pack
        pf_gemm_moe_group_c512 pf_gemm_mtp_eh_c512 pf_gemm_mtp_hc_dn_c512 pf_gemm_mtp_hc_up_c512 pf_gemm_mtp_qsa_in_c512
        k_gemv_q5k k_gemv_q4_0_b4_fast k_gemv_q8_b4_fast k_gemv_q8_b4_k8192
        k_gemv_bf16_b8_fast k_delta128_b4_fast
        k_hc_comb_norm k_hc_norm k_router_dedup_b8
        k_lmhead_q4_0_b4_r128 k_lmhead_q4_0_b1_r128 qs_fusion_embed_q5k_idx_f32
    )
fi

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
