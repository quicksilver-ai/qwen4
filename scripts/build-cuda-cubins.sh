#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reproducible AOT `.cubin` builder for `quicksilver-ai/qwen4` CUDA Qwen4-35B-A3B NVFP4 executor.
#
# Compiles every CUDA translation unit required by `src/cuda_executor.zig`, `src/cuda_prefill.zig`,
# and `src/cuda_mtp.zig` from a Basalt v0.11.0 (`14a54d72`, MIT — see `THIRD-PARTY-BASALT.txt`)
# source tree with the exact per-file `--use_fast_math` flags specified in Basalt's
# `cmake/core_libs.cmake` and `cmake/cpu_prefill_libs.cmake`.
#
# Usage:
#   scripts/build-cuda-cubins.sh <basalt_src_dir> <output_cubin_dir> [sm_120a]
#
# Environment overrides:
#   NVCC  Path to `nvcc` (defaults to `nvcc` on PATH)
#   JOBS  Parallel compile jobs (defaults to nproc / 8)
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "usage: $0 <basalt_src_dir> <output_cubin_dir> [arch=sm_120a]" >&2
    exit 2
fi

BASALT_SRC="$1"
OUT_DIR="$2"
ARCH="${3:-sm_120a}"
NVCC="${NVCC:-$(command -v nvcc)}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"

if [ ! -f "$BASALT_SRC/cmake/core_libs.cmake" ]; then
    echo "error: '$BASALT_SRC' does not look like a Basalt source tree" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

COMMON_FLAGS=(
    -std=c++20
    -O3
    --cubin
    -arch="$ARCH"
    --extended-lambda
    -I"$BASALT_SRC/include"
    -I"$BASALT_SRC/src"
    -I"$BASALT_SRC/src/models/qwen4exp/kernels"
    -I"$BASALT_SRC/src/models/qwen4exp/prefill"
    -I"$BASALT_SRC/src/kernels/cuda"
    -I"$BASALT_SRC/src/prefill"
)

# Exact per-file `--use_fast_math` contract from Basalt v0.11.0 `cmake/core_libs.cmake`
# and `cmake/cpu_prefill_libs.cmake`. Files not listed here MUST be compiled with strict IEEE
# arithmetic (`kernels.cu`, `qsa_select.cu`, `qsa_topk_part.cu`, `qsa_prompt_union.cu`, etc.).
FAST_MATH_UNITS=(
    "src/kernels/cuda/native_bf16.cu"
    "src/kernels/cuda/native_mmvq.cu"
    "src/models/qwen4exp/kernels/native_gr_postops.cu"
    "src/models/qwen4exp/kernels/native_moe.cu"
    "src/models/qwen4exp/kernels/native_ple_postops.cu"
    "src/models/qwen4exp/kernels/native_qsa.cu"
    "src/models/qwen4exp/kernels/native_qsa_indexer.cu"
    "src/models/qwen4exp/kernels/native_router.cu"
    "src/models/qwen4exp/kernels/q5k_head.cu"
    "src/models/qwen4exp/kernels/qsa_dec_fused.cu"
    "src/models/qwen4exp/prefill/moe_fused.cu"
    "src/prefill/mmq/instances/mmq_q8_0.cu"
    "src/prefill/mmq/quantize.cu"
)

STRICT_UNITS=(
    "src/kernels/cuda/gdn_prompt.cu"
    "src/kernels/cuda/gdn_window.cu"
    "src/kernels/cuda/iq_kernels.cu"
    "src/kernels/cuda/moe_tile.cu"
    "src/kernels/cuda/quantize_act.cu"
    "src/kernels/cuda/sampler.cu"
    "src/models/qwen4exp/kernels/dense_sk.cu"
    "src/models/qwen4exp/kernels/dense_w8a8.cu"
    "src/models/qwen4exp/kernels/hc_fp8_mix.cu"
    "src/models/qwen4exp/kernels/i8p_head.cu"
    "src/models/qwen4exp/kernels/mid_chain_a3b.cu"
    "src/models/qwen4exp/kernels/qsa_dec_attn.cu"
    "src/models/qwen4exp/kernels/qsa_prompt_union.cu"
    "src/models/qwen4exp/kernels/qsa_select.cu"
    "src/models/qwen4exp/kernels/qsa_topk_part.cu"
    "src/models/qwen4exp/kernels/s2_expert_grouped.cu"
    "src/models/qwen4exp/kernels/shared_expert.cu"
    "src/models/qwen4exp/kernels/verify_kernels.cu"
    "src/models/qwen4exp/prefill/gemm.cu"
    "src/models/qwen4exp/prefill/kernels.cu"
    "src/kernels/cuda/fp8_gemm.cu"
    "src/prefill/i8_gemm.cu"
    "src/prefill/moe_fp4.cu"
)

compile_one() {
    local rel="$1"
    local fm="$2"
    local src="$BASALT_SRC/$rel"
    local stem
    stem="$(basename "$rel" .cu)"
    local out="$OUT_DIR/${stem}.cubin"
    if [ ! -f "$src" ]; then
        echo "error: missing CUDA source: $src" >&2
        return 1
    fi
    if [ "$fm" = "1" ]; then
        "$NVCC" "${COMMON_FLAGS[@]}" --use_fast_math -o "$out" "$src"
    else
        "$NVCC" "${COMMON_FLAGS[@]}" -o "$out" "$src"
    fi
}

pids=()
run_unit() {
    local rel="$1"
    local fm="$2"
    compile_one "$rel" "$fm" &
    pids+=($!)
    if [ "${#pids[@]}" -ge "$JOBS" ]; then
        wait "${pids[0]}"
        pids=("${pids[@]:1}")
    fi
}

for u in "${FAST_MATH_UNITS[@]}"; do
    run_unit "$u" 1
done
for u in "${STRICT_UNITS[@]}"; do
    run_unit "$u" 0
done

for pid in "${pids[@]}"; do
    wait "$pid"
done

echo "Built $(( ${#FAST_MATH_UNITS[@]} + ${#STRICT_UNITS[@]} )) cubins in $OUT_DIR ($ARCH)"
