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

# Update pinned SHA-256 manifest in $OUT_DIR: require an existing manifest produced by
# scripts/build-cuda-cubins.sh (from a verified clean Basalt 14a54d72 tree) so this script
# never fabricates a basalt_commit claim, then refresh qwen4_cuda_kgdag.cubin's digest.
MANIFEST="$OUT_DIR/cubin.manifest"
if [ ! -f "$MANIFEST" ]; then
    echo "error: '$MANIFEST' missing; run scripts/build-cuda-cubins.sh first to generate a verified Basalt manifest" >&2
    exit 1
fi
MANIFEST_COMMIT="$(awk '$1 == "basalt_commit" { print $2; exit }' "$MANIFEST")"
MANIFEST_ARCH="$(awk '$1 == "arch" { print $2; exit }' "$MANIFEST")"
if [ "$MANIFEST_COMMIT" != "$BASALT_COMMIT" ]; then
    echo "error: '$MANIFEST' basalt_commit is '${MANIFEST_COMMIT:-<missing>}', expected '$BASALT_COMMIT'" >&2
    exit 1
fi
if [ "$MANIFEST_ARCH" != "$ARCH" ]; then
    echo "error: '$MANIFEST' arch is '${MANIFEST_ARCH:-<missing>}', expected '$ARCH'" >&2
    exit 1
fi
if command -v sha256sum >/dev/null 2>&1; then
    KGDAG_LINE="$(cd "$OUT_DIR" && sha256sum qwen4_cuda_kgdag.cubin)"
else
    KGDAG_LINE="$(cd "$OUT_DIR" && shasum -a 256 qwen4_cuda_kgdag.cubin)"
fi
TMP_MANIFEST="${MANIFEST}.tmp.$$"
{
    awk '$2 != "qwen4_cuda_kgdag.cubin"' "$MANIFEST"
    echo "$KGDAG_LINE"
} > "$TMP_MANIFEST"
mv "$TMP_MANIFEST" "$MANIFEST"
echo "[qwen4-cuda-kgdag] updated $MANIFEST ($ARCH)"
