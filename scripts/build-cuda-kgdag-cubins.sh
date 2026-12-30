#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Builds AOT SM120 (Blackwell) `.cubin`s from the quickgroup_fusion-generated
# Qwen4 CUDA KGDAG shaders (`qwen4_cuda_kgdag_bundle.cu`).
set -euo pipefail

ARCH="${CUDA_ARCH:-sm_120a}"
SRC_CU="${1:?usage: build-cuda-kgdag-cubins.sh <qwen4_cuda_kgdag_bundle.cu> <out_dir>}"
OUT_DIR="${2:?usage: build-cuda-kgdag-cubins.sh <qwen4_cuda_kgdag_bundle.cu> <out_dir>}"
NVCC="${NVCC:-nvcc}"

mkdir -p "$OUT_DIR"
OUT_CUBIN="$OUT_DIR/qwen4_cuda_kgdag.cubin"

echo "[qwen4-cuda-kgdag] compiling $SRC_CU -> $OUT_CUBIN ($ARCH)"
"$NVCC" -std=c++17 -arch="$ARCH" --cubin -O3 -lineinfo -DQS_FP_CONTRACT_ON=1 -diag-suppress 177 "$SRC_CU" -o "$OUT_CUBIN"
echo "[qwen4-cuda-kgdag] built $OUT_CUBIN ($(wc -c < "$OUT_CUBIN") bytes)"
