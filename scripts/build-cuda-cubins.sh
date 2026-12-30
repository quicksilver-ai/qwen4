#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reproducible AOT `.cubin` builder for `quicksilver-ai/qwen4` CUDA executors (NVFP4 + HINT2-HINT8 v2).
#
# Compiles:
#   1. All 36 Basalt v0.11.0 (`14a54d72`, MIT — see `THIRD-PARTY-BASALT.txt`) CUDA translation
#      units with the exact per-file `--use_fast_math` contract from `cmake/core_libs.cmake`
#      and `cmake/cpu_prefill_libs.cmake` (skipped when `--hint-only` is passed).
#   2. All 4 in-repo HINT2–HINT8 v2 CUDA translation units (`groups/qwen4_cuda/kernels/hint_*.cu`)
#      strictly with IEEE-754 arithmetic (NEVER `--use_fast_math`), supporting universal SM75+
#      WMMA INT8 as well as Blackwell `sm_120a` (RTX 5090 / PRO 6000) and `sm_121a` (DGX Spark GB10).
#
# Usage:
#   scripts/build-cuda-cubins.sh <basalt_src_dir> <output_cubin_dir> [sm_120a|sm_121a|sm_75]
#   scripts/build-cuda-cubins.sh --hint-only <output_cubin_dir> [sm_120a|sm_121a|sm_75]
#
# Environment overrides:
#   NVCC  Path to `nvcc` (defaults to `nvcc` on PATH)
#   JOBS  Parallel compile jobs (defaults to nproc / 8)
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "usage: $0 <basalt_src_dir|--hint-only> <output_cubin_dir> [arch=sm_120a]" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BASALT_SRC="$1"
OUT_DIR="$2"
ARCH="${3:-sm_120a}"
NVCC="${NVCC:-$(command -v nvcc)}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"

HINT_ONLY=0
if [ "$BASALT_SRC" = "--hint-only" ]; then
    HINT_ONLY=1
elif [ ! -f "$BASALT_SRC/cmake/core_libs.cmake" ]; then
    echo "error: '$BASALT_SRC' does not look like a Basalt source tree (pass --hint-only to build only HINT2-8 cubins)" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

# Strict-IEEE in-repo HINT2–HINT8 v2 units (NEVER `--use_fast_math`; portable SM75+ / sm_120a / sm_121a).
HINT_STRICT_FLAGS=(
    -std=c++20
    -O3
    --cubin
    -arch="$ARCH"
    -I"$REPO_ROOT/groups/qwen4_cuda/kernels"
)

HINT_STRICT_UNITS=(
    "groups/qwen4_cuda/kernels/hint_fwht256_quant.cu"
    "groups/qwen4_cuda/kernels/hint_dense.cu"
    "groups/qwen4_cuda/kernels/hint_moe.cu"
    "groups/qwen4_cuda/kernels/hint_ple_v2.cu"
    "groups/qwen4_cuda/kernels/hint_ops.cu"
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

compile_hint_one() {
    local rel="$1"
    local src="$REPO_ROOT/$rel"
    local stem
    stem="$(basename "$rel" .cu)"
    local out="$OUT_DIR/${stem}.cubin"
    if [ ! -f "$src" ]; then
        echo "error: missing HINT2-8 CUDA source: $src" >&2
        return 1
    fi
    "$NVCC" "${HINT_STRICT_FLAGS[@]}" -o "$out" "$src"
}

compile_basalt_one() {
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
    local common_flags=(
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
    if [ "$fm" = "1" ]; then
        "$NVCC" "${common_flags[@]}" --use_fast_math -o "$out" "$src"
    else
        "$NVCC" "${common_flags[@]}" -o "$out" "$src"
    fi
}

pids=()
enqueue() {
    "$@" &
    pids+=($!)
    if [ "${#pids[@]}" -ge "$JOBS" ]; then
        wait "${pids[0]}"
        pids=("${pids[@]:1}")
    fi
}

built_count=0
for u in "${HINT_STRICT_UNITS[@]}"; do
    enqueue compile_hint_one "$u"
    built_count=$((built_count + 1))
done

if [ "$HINT_ONLY" = "0" ]; then
    for u in "${FAST_MATH_UNITS[@]}"; do
        enqueue compile_basalt_one "$u" 1
        built_count=$((built_count + 1))
    done
    for u in "${STRICT_UNITS[@]}"; do
        enqueue compile_basalt_one "$u" 0
        built_count=$((built_count + 1))
    done
fi

for pid in "${pids[@]}"; do
    wait "$pid"
done

echo "Built $built_count cubins in $OUT_DIR ($ARCH)"
