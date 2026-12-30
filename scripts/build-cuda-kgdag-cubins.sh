#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Builds AOT SM120 / SM121 (Blackwell) `.cubin`s from the quickgroup_fusion-generated
# Qwen4 CUDA KGDAG shaders (`qwen4_cuda_kgdag_bundle.cu`) and updates `cubin.manifest`.
set -euo pipefail

SRC_CU="${1:?usage: build-cuda-kgdag-cubins.sh <qwen4_cuda_kgdag_bundle.cu> <out_dir> [sm_120a|sm_121a|auto]}"
OUT_DIR="${2:?usage: build-cuda-kgdag-cubins.sh <qwen4_cuda_kgdag_bundle.cu> <out_dir> [sm_120a|sm_121a|auto]}"
ARCH_ARG="${3:-${CUDA_ARCH:-auto}}"
NVCC="${NVCC:-nvcc}"
BASALT_COMMIT="14a54d72"

if [ "$ARCH_ARG" = "auto" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
        case "$cc" in
            12.0) ARCH="sm_120a" ;;
            12.1) ARCH="sm_121a" ;;
            *)    ARCH="sm_120a" ;;
        esac
    else
        ARCH="sm_120a"
    fi
else
    ARCH="$ARCH_ARG"
fi

mkdir -p "$OUT_DIR"
OUT_CUBIN="$OUT_DIR/qwen4_cuda_kgdag.cubin"

echo "[qwen4-cuda-kgdag] compiling $SRC_CU -> $OUT_CUBIN ($ARCH)"
"$NVCC" -std=c++17 -arch="$ARCH" --cubin -O3 -lineinfo -DQS_FP_CONTRACT_ON=1 -diag-suppress 177 "$SRC_CU" -o "$OUT_CUBIN"
echo "[qwen4-cuda-kgdag] built $OUT_CUBIN ($(wc -c < "$OUT_CUBIN") bytes)"

# Refresh pinned SHA-256 manifest in $OUT_DIR so qwen4_cuda_kgdag.cubin is always pinned.
MANIFEST="$OUT_DIR/cubin.manifest"
{
    echo "# qwen4-cuda-cubin-manifest v1"
    echo "basalt_commit $BASALT_COMMIT"
    echo "arch $ARCH"
    (
        cd "$OUT_DIR"
        LC_ALL=C ls -1 *.cubin | while IFS= read -r f; do
            if command -v sha256sum >/dev/null 2>&1; then
                sha256sum "$f"
            else
                shasum -a 256 "$f"
            fi
        done
    )
} > "$MANIFEST"
echo "[qwen4-cuda-kgdag] updated $MANIFEST ($ARCH)"
