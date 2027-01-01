#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reproducible AOT `.cubin` builder for `quicksilver-ai/qwen4` CUDA executors (NVFP4 + HINT2-HINT8 v2).
#
# Compiles:
#   1. All 36 Basalt v0.11.0 (`14a54d72`, MIT — see `THIRD-PARTY-BASALT.txt`) CUDA translation
#      units with the exact per-file `--use_fast_math` flags specified in Basalt's
#      `cmake/core_libs.cmake` and `cmake/cpu_prefill_libs.cmake` (skipped with `--hint-only`).
#   2. All 5 in-repo HINT2–HINT8 v2 CUDA translation units (`groups/qwen4_cuda/kernels/hint_*.cu`)
#      strictly with IEEE-754 arithmetic (NEVER `--use_fast_math`), supporting universal SM75+
#      WMMA INT8 as well as Blackwell `sm_120a` (RTX 5090 / PRO 6000) and `sm_121a` (DGX Spark GB10).
#
# Usage:
#   scripts/build-cuda-cubins.sh [--verified-tarball] [--with-kgdag <bundle.cu>] <basalt_src_dir> <output_cubin_dir> [sm_120a|sm_121a|auto|all]
#   scripts/build-cuda-cubins.sh --hint-only <output_cubin_dir> [sm_120a|sm_121a|sm_75|auto|all]
#
# Targets:
#   sm_120a  NVIDIA RTX 5090 / RTX PRO 6000 Blackwell (compute_cap 12.0)
#   sm_121a  NVIDIA DGX Spark GB10 Blackwell (compute_cap 12.1)
#   auto     Auto-detect active GPU compute capability via nvidia-smi (default if omitted)
#   all      Build both `<output_cubin_dir>/sm_120a` and `<output_cubin_dir>/sm_121a`
#
# Environment overrides:
#   NVCC  Path to `nvcc` (defaults to `nvcc` on PATH)
#   JOBS  Parallel compile jobs (defaults to nproc)
set -euo pipefail

VERIFIED_TARBALL=0
KGDAG_BUNDLE=""
DFLASH2_SRC=""
EXTRA_FLAGS=()
HINT_ONLY=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --hint-only)
            HINT_ONLY=1
            shift
            ;;
        --verified-tarball)
            VERIFIED_TARBALL=1
            EXTRA_FLAGS+=("--verified-tarball")
            shift
            ;;
        --with-kgdag)
            if [ "$#" -lt 2 ]; then
                echo "error: --with-kgdag requires a path to qwen4_cuda_kgdag_bundle.cu" >&2
                exit 2
            fi
            KGDAG_BUNDLE="$2"
            EXTRA_FLAGS+=("--with-kgdag" "$2")
            shift 2
            ;;
        --with-dflash2)
            if [ "$#" -lt 2 ]; then
                echo "error: --with-dflash2 requires a path to dflash2.cu" >&2
                exit 2
            fi
            DFLASH2_SRC="$2"
            EXTRA_FLAGS+=("--with-dflash2" "$2")
            shift 2
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "error: unknown flag '$1'" >&2
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

if [ "$HINT_ONLY" = "1" ]; then
    if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
        echo "usage: $0 --hint-only <output_cubin_dir> [arch=auto|sm_120a|sm_121a|all]" >&2
        exit 2
    fi
    BASALT_SRC="--hint-only"
    OUT_DIR="$1"
    ARCH_ARG="${2:-auto}"
else
    if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
        echo "usage: $0 [--verified-tarball] [--with-kgdag <bundle.cu>] <basalt_src_dir> <output_cubin_dir> [arch=auto|sm_120a|sm_121a|all]" >&2
        exit 2
    fi
    BASALT_SRC="$1"
    OUT_DIR="$2"
    ARCH_ARG="${3:-auto}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -z "${NVCC:-}" ]; then
    NVCC="$(command -v nvcc || true)"
fi
if [ -z "$NVCC" ]; then
    echo "error: nvcc not found on PATH (install CUDA 13.x toolkit or set NVCC=/path/to/nvcc)" >&2
    exit 1
fi
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
BASALT_COMMIT="14a54d72"
EXPECTED_NVCC_VERSION="V13.2.78"

NVCC_VER_OUT="$("$NVCC" --version 2>&1 || true)"
if [ "$VERIFIED_TARBALL" = "1" ]; then
    case "$NVCC_VER_OUT" in
        *"V13."*) ;;
        *)
            echo "error: nvcc version mismatch: expected CUDA 13.x (V13.*) for Blackwell sm_120a/sm_121a, got: $NVCC_VER_OUT" >&2
            exit 1
            ;;
    esac
else
    case "$NVCC_VER_OUT" in
        *"$EXPECTED_NVCC_VERSION"*) ;;
        *)
            echo "error: nvcc version mismatch: expected '$EXPECTED_NVCC_VERSION' (CUDA 13.2 matching committed reference digests), got: $NVCC_VER_OUT" >&2
            exit 1
            ;;
    esac
fi

BASALT_COMMIT_FULL="14a54d72362ff3c92d15acc19fd3054cf20bc3b6"
if [ "$VERIFIED_TARBALL" = "1" ] && [ ! -f "$BASALT_SRC/cmake/core_libs.cmake" ] && [ -f "$BASALT_SRC/basalt-$BASALT_COMMIT_FULL/cmake/core_libs.cmake" ]; then
    BASALT_SRC="$BASALT_SRC/basalt-$BASALT_COMMIT_FULL"
fi

if [ "$HINT_ONLY" = "0" ]; then
    if [ ! -f "$BASALT_SRC/cmake/core_libs.cmake" ]; then
        echo "error: '$BASALT_SRC' does not look like a Basalt source tree (pass --hint-only for HINT2-8 cubins)" >&2
        exit 1
    fi

    # Verify Basalt source provenance fail-closed: exact pinned commit and clean working tree
    # (skipped only when `--verified-tarball` is passed by `zig build` for the content-hashed
    # `.basalt` tarball in `build.zig.zon`).
    if [ "$VERIFIED_TARBALL" = "0" ]; then
        if ! command -v git >/dev/null 2>&1; then
            echo "error: git is required to verify Basalt commit $BASALT_COMMIT" >&2
            exit 1
        fi
        ACTUAL_COMMIT="$(git -C "$BASALT_SRC" rev-parse --verify HEAD 2>/dev/null || true)"
        case "$ACTUAL_COMMIT" in
            "$BASALT_COMMIT"*) ;;
            *)
                echo "error: '$BASALT_SRC' is at commit '${ACTUAL_COMMIT:-<not-a-git-repo>}', expected prefix '$BASALT_COMMIT'" >&2
                exit 1
                ;;
        esac
        DIRTY_FILES="$(git -C "$BASALT_SRC" status --porcelain 2>/dev/null || true)"
        if [ -n "$DIRTY_FILES" ]; then
            echo "error: '$BASALT_SRC' has uncommitted changes; cubins must be built from a clean $BASALT_COMMIT tree" >&2
            exit 1
        fi
    fi
fi

if [ "$ARCH_ARG" = "all" ]; then
    "$0" "${EXTRA_FLAGS[@]}" "$BASALT_SRC" "$OUT_DIR/sm_120a" sm_120a
    "$0" "${EXTRA_FLAGS[@]}" "$BASALT_SRC" "$OUT_DIR/sm_121a" sm_121a
    exit 0
fi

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

case "$ARCH" in
    sm_75|sm_80|sm_86|sm_89|sm_90|sm_120|sm_120a|sm_121|sm_121a) ;;
    *)
        echo "error: unsupported CUDA arch '$ARCH' (expected sm_120a, sm_121a, or sm_75+ for --hint-only)" >&2
        exit 2
        ;;
esac

mkdir -p "$OUT_DIR"
OUT_DIR_ABS="$(cd "$OUT_DIR" && pwd -P)"

# Strict-IEEE in-repo HINT2–HINT8 v2 units (5 units, NEVER `--use_fast_math`; relative paths for determinism).
HINT_STRICT_FLAGS=(
    -std=c++20
    -O3
    --cubin
    -arch="$ARCH"
    -I.
)

HINT_STRICT_UNITS=(
    "hint_fwht256_quant.cu"
    "hint_dense.cu"
    "hint_moe.cu"
    "hint_ple_v2.cu"
    "hint_ops.cu"
)

# Use strictly relative include and source paths from `$BASALT_SRC` so `nvcc` anonymous-namespace
# hashes and embedded paths are 100% directory-independent and bit-for-bit reproducible.
COMMON_FLAGS=(
    -std=c++20
    -O3
    --cubin
    -arch="$ARCH"
    --extended-lambda
    -Iinclude
    -Isrc
    -Isrc/models/qwen4exp/kernels
    -Isrc/models/qwen4exp/prefill
    -Isrc/kernels/cuda
    -Isrc/prefill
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
    local stem
    stem="$(basename "$rel" .cu)"
    local out="$OUT_DIR_ABS/${stem}.cubin"
    if [ ! -f "$BASALT_SRC/$rel" ]; then
        echo "error: missing CUDA source: $BASALT_SRC/$rel" >&2
        return 1
    fi
    if [ "$fm" = "1" ]; then
        (cd "$BASALT_SRC" && "$NVCC" "${COMMON_FLAGS[@]}" --frandom-seed="$rel" --use_fast_math -o "$out" "$rel")
    else
        (cd "$BASALT_SRC" && "$NVCC" "${COMMON_FLAGS[@]}" --frandom-seed="$rel" -o "$out" "$rel")
    fi
}

compile_hint_one() {
    local name="$1"
    local src_dir="$REPO_ROOT/groups/qwen4_cuda/kernels"
    local stem="${name%.cu}"
    local out="$OUT_DIR_ABS/${stem}.cubin"
    if [ ! -f "$src_dir/$name" ]; then
        echo "error: missing HINT2-8 CUDA source: $src_dir/$name" >&2
        return 1
    fi
    (cd "$src_dir" && "$NVCC" "${HINT_STRICT_FLAGS[@]}" -o "$out" "$name")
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

run_hint_unit() {
    local name="$1"
    compile_hint_one "$name" &
    pids+=($!)
    if [ "${#pids[@]}" -ge "$JOBS" ]; then
        wait "${pids[0]}"
        pids=("${pids[@]:1}")
    fi
}

if [ "$HINT_ONLY" = "0" ]; then
    for u in "${FAST_MATH_UNITS[@]}"; do
        run_unit "$u" 1
    done
    for u in "${STRICT_UNITS[@]}"; do
        run_unit "$u" 0
    done
fi
for u in "${HINT_STRICT_UNITS[@]}"; do
    run_hint_unit "$u"
done

for pid in "${pids[@]}"; do
    wait "$pid"
done

if [ "$HINT_ONLY" = "1" ]; then
    echo "Built ${#HINT_STRICT_UNITS[@]} strict-IEEE HINT2-8 cubins in $OUT_DIR ($ARCH)"
    exit 0
fi

# Optionally compile the quickgroup_fusion CUDA KGDAG bundle in the same output directory so
# `cubin.manifest` hashes all cubins (36 Basalt + 5 strict-IEEE HINT2-8 + 1 KGDAG) atomically
# (used by `zig build -Dprecompile-cuda=true`).
if [ -n "$KGDAG_BUNDLE" ]; then
    if [ ! -f "$KGDAG_BUNDLE" ]; then
        echo "error: missing KGDAG bundle: $KGDAG_BUNDLE" >&2
        exit 1
    fi
    KGDAG_DIR="$(cd "$(dirname "$KGDAG_BUNDLE")" && pwd -P)"
    KGDAG_BASE="$(basename "$KGDAG_BUNDLE")"
    (cd "$KGDAG_DIR" && "$NVCC" -std=c++17 -arch="$ARCH" --cubin -O3 -DQS_FP_CONTRACT_ON=1 -diag-suppress 177 "$KGDAG_BASE" -o "$OUT_DIR_ABS/qwen4_cuda_kgdag.cubin")
fi

# Optionally compile the native DFlash2 + 1-bit sign-sketch lm_head kernels (`dflash2.cu`) with
# strict IEEE arithmetic (NO `--use_fast_math`) so `cubin.manifest` pins `dflash2.cubin` too.
if [ -n "$DFLASH2_SRC" ]; then
    if [ ! -f "$DFLASH2_SRC" ]; then
        echo "error: missing DFlash2 CUDA source: $DFLASH2_SRC" >&2
        exit 1
    fi
    DF2_DIR="$(cd "$(dirname "$DFLASH2_SRC")" && pwd -P)"
    DF2_BASE="$(basename "$DFLASH2_SRC")"
    (cd "$DF2_DIR" && "$NVCC" -std=c++20 -arch="$ARCH" --cubin -O3 --frandom-seed="$DF2_BASE" "$DF2_BASE" -o "$OUT_DIR_ABS/dflash2.cubin")
fi

# Write pinned SHA-256 manifest (includes any already-built KGDAG/DFlash2/HINT2-8 cubins in $OUT_DIR).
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

TOTAL_CUBINS=$(( ${#FAST_MATH_UNITS[@]} + ${#STRICT_UNITS[@]} + ${#HINT_STRICT_UNITS[@]} + $([ -n "$KGDAG_BUNDLE" ] && echo 1 || echo 0) + $([ -n "$DFLASH2_SRC" ] && echo 1 || echo 0) ))
echo "Built $TOTAL_CUBINS cubins + $MANIFEST ($ARCH)"
