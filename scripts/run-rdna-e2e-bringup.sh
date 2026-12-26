#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Physical AMD RDNA 3.5 (Strix Halo, gfx1151) Zero-Install, Zero-Compile Hardware Bring-Up Script.
#
# Runs ONLY on an approved Linux RDNA box under the box GPU lock (never unprompted).
# Guarantees:
#   - Zero package installs, zero compiler/Zig invocations, zero file deletions (`rm`/`mktemp` unused).
#   - Writes ONLY inside `--out-dir` (never modifies `$HOME`, system paths, or repo checkouts).
#   - External cryptographic pinning BEFORE executing any script or binary from either bundle:
#     verifies `sha256(bundle.sha256)` against `--parity-bundle-manifest-sha256` and
#     `--sweep-bundle-manifest-sha256`, verifies every required bundle file is listed in
#     `bundle.sha256`, and runs `sha256sum -c` / `shasum -a 256 -c` on both manifests.
#   - Direct-ROCr HSA only (checks `libhsa-runtime64.so` + `ldd` forbids `libamdhip64`/`libvulkan`/`libcuda`).
#   - Stages:
#       1. Platform pre-flight (`/dev/kfd` R/W, Direct ROCr `libhsa-runtime64.so`, clocks/memory snapshot)
#       2. External SHA-256 verification of both bundle manifests + bundle contents + HSACO + `libqwen4.so` (`ldd` guard)
#       3. Live Direct-ROCr HSA kernel parity + planted wrong-kernel mutant gate (`run-rdna-hsa-parity.sh --prebuilt-dir`, #207/#316)
#       4. QST1 4-op unary transcendental capture (`run-rdna-transcendental-sweep.sh --prebuilt-dir`, #316)
#       5. Optional read-only GGUF model directory presence check (`--model-dir`)
#       6. Summary
set -euo pipefail
export PATH="/usr/sbin:/sbin:${PATH}"

PARITY_BUNDLE=""
PARITY_MANIFEST_SHA=""
EXPECTED_SAMP_TOPK_SHA=""
EXPECTED_Q8_SHA=""
EXPECTED_ATTN_TOPK_SHA=""
SWEEP_BUNDLE=""
SWEEP_MANIFEST_SHA=""
HSACO_PATH=""
HSACO_SHA=""
LIBQWEN4_PATH=""
LIBQWEN4_SHA=""
MODEL_DIR=""
OUT_DIR=""
HSA_LIB=""
PREFLIGHT_ONLY=0
KERNEL_TIMEOUT_SEC="60"
OP_TIMEOUT_SEC="300"

PARITY_REQUIRED_FILES=(
    "run-rdna-hsa-parity.sh"
    "bin/qs-rdna-hsa-parity"
    "hsacos/samp_topk.hsaco"
    "hsacos/samp_topk_wrong.hsaco"
    "hsacos/q8.hsaco"
    "hsacos/q8_wrong.hsaco"
    "hsacos/attn_topk.hsaco"
    "hsacos/attn_topk_wrong.hsaco"
)

SWEEP_REQUIRED_FILES=(
    "run-rdna-transcendental-sweep.sh"
    "bin/qs-rdna-transcendental-sweep"
    "hsacos/sweep_rcp_f32.hsaco"
    "hsacos/sweep_rsq_f32.hsaco"
    "hsacos/sweep_exp_f32.hsaco"
    "hsacos/sweep_log_f32.hsaco"
)

usage() {
    cat >&2 <<'EOF'
usage: scripts/run-rdna-e2e-bringup.sh \
  --parity-bundle <dir> \
  --parity-bundle-manifest-sha256 <64-hex> \
  --expected-samp-topk-sha256 <64-hex> \
  --expected-q8-sha256 <64-hex> \
  --expected-attn-topk-sha256 <64-hex> \
  --sweep-bundle <dir> \
  --sweep-bundle-manifest-sha256 <64-hex> \
  --hsaco <path/to/qwen4_rdna_gfx1151.hsaco> \
  --hsaco-sha256 <64-hex> \
  --libqwen4 <path/to/libqwen4.so> \
  --libqwen4-sha256 <64-hex> \
  --out-dir <dir> \
  [--model-dir <readonly-gguf-dir>] \
  [--hsa-lib /opt/rocm/lib/libhsa-runtime64.so.1] \
  [--kernel-timeout-sec 60] \
  [--op-timeout-sec 300] \
  [--preflight-only]
EOF
    exit 2
}

require_arg() {
    if [ "$1" -lt 2 ] || [ -z "${2:-}" ]; then
        usage
    fi
}

validate_sha64() {
    local label="$1"
    local val="$2"
    if ! [[ "$val" =~ ^[0-9a-f]{64}$ ]]; then
        echo "[rdna-bringup] ERROR: ${label} must be 64 lowercase hex digits (got '${val}')" >&2
        exit 2
    fi
}

file_sha256() {
    local path="$1"
    if [ ! -f "$path" ]; then
        echo "[rdna-bringup] ERROR: missing file: ${path}" >&2
        return 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$path" | awk '{print $1}'
    else
        shasum -a 256 "$path" | awk '{print $1}'
    fi
}

verify_pinned_bundle() {
    local label="$1"
    local bdir="$2"
    local expected_manifest_sha="$3"
    shift 3
    local required_files=("$@")

    local manifest="${bdir}/bundle.sha256"
    if [ ! -f "$manifest" ] || [ ! -r "$manifest" ]; then
        echo "FATAL: ${label} missing bundle.sha256: ${manifest}" >&2
        exit 1
    fi

    local actual_manifest_sha
    actual_manifest_sha="$(file_sha256 "$manifest")"
    if [ "$actual_manifest_sha" != "$expected_manifest_sha" ]; then
        echo "FATAL: ${label} bundle.sha256 mismatch: expected=${expected_manifest_sha} actual=${actual_manifest_sha}" >&2
        exit 1
    fi

    local req
    for req in "${required_files[@]}"; do
        if ! grep -Eq "^[0-9a-f]{64}  ${req}\$" "$manifest"; then
            echo "FATAL: ${label} bundle.sha256 missing required entry: ${req}" >&2
            exit 1
        fi
    done

    if command -v sha256sum >/dev/null 2>&1; then
        (cd "$bdir" && sha256sum -c "bundle.sha256")
    else
        (cd "$bdir" && shasum -a 256 -c "bundle.sha256")
    fi
    echo "OK: ${label} pinned manifest & all bundle files verified (${actual_manifest_sha})"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --parity-bundle) require_arg "$#" "${2:-}"; PARITY_BUNDLE="$2"; shift 2 ;;
        --parity-bundle-manifest-sha256) require_arg "$#" "${2:-}"; PARITY_MANIFEST_SHA="$2"; shift 2 ;;
        --expected-samp-topk-sha256) require_arg "$#" "${2:-}"; EXPECTED_SAMP_TOPK_SHA="$2"; shift 2 ;;
        --expected-q8-sha256) require_arg "$#" "${2:-}"; EXPECTED_Q8_SHA="$2"; shift 2 ;;
        --expected-attn-topk-sha256) require_arg "$#" "${2:-}"; EXPECTED_ATTN_TOPK_SHA="$2"; shift 2 ;;
        --sweep-bundle) require_arg "$#" "${2:-}"; SWEEP_BUNDLE="$2"; shift 2 ;;
        --sweep-bundle-manifest-sha256) require_arg "$#" "${2:-}"; SWEEP_MANIFEST_SHA="$2"; shift 2 ;;
        --hsaco) require_arg "$#" "${2:-}"; HSACO_PATH="$2"; shift 2 ;;
        --hsaco-sha256) require_arg "$#" "${2:-}"; HSACO_SHA="$2"; shift 2 ;;
        --libqwen4) require_arg "$#" "${2:-}"; LIBQWEN4_PATH="$2"; shift 2 ;;
        --libqwen4-sha256) require_arg "$#" "${2:-}"; LIBQWEN4_SHA="$2"; shift 2 ;;
        --model-dir) require_arg "$#" "${2:-}"; MODEL_DIR="$2"; shift 2 ;;
        --out-dir) require_arg "$#" "${2:-}"; OUT_DIR="$2"; shift 2 ;;
        --hsa-lib) require_arg "$#" "${2:-}"; HSA_LIB="$2"; shift 2 ;;
        --kernel-timeout-sec) require_arg "$#" "${2:-}"; KERNEL_TIMEOUT_SEC="$2"; shift 2 ;;
        --op-timeout-sec) require_arg "$#" "${2:-}"; OP_TIMEOUT_SEC="$2"; shift 2 ;;
        --preflight-only) PREFLIGHT_ONLY=1; shift ;;
        -h|--help) usage ;;
        *) echo "[rdna-bringup] ERROR: unknown argument: $1" >&2; usage ;;
    esac
done

if [ -z "$PARITY_BUNDLE" ] || [ -z "$SWEEP_BUNDLE" ] || [ -z "$HSACO_PATH" ] || [ -z "$LIBQWEN4_PATH" ] || [ -z "$OUT_DIR" ]; then
    usage
fi

validate_sha64 "--parity-bundle-manifest-sha256" "$PARITY_MANIFEST_SHA"
validate_sha64 "--expected-samp-topk-sha256" "$EXPECTED_SAMP_TOPK_SHA"
validate_sha64 "--expected-q8-sha256" "$EXPECTED_Q8_SHA"
validate_sha64 "--expected-attn-topk-sha256" "$EXPECTED_ATTN_TOPK_SHA"
validate_sha64 "--sweep-bundle-manifest-sha256" "$SWEEP_MANIFEST_SHA"
validate_sha64 "--hsaco-sha256" "$HSACO_SHA"
validate_sha64 "--libqwen4-sha256" "$LIBQWEN4_SHA"

if ! [[ "$KERNEL_TIMEOUT_SEC" =~ ^[0-9]+$ ]] || [ "$KERNEL_TIMEOUT_SEC" -lt 1 ]; then
    echo "[rdna-bringup] ERROR: --kernel-timeout-sec must be positive integer" >&2
    exit 2
fi
if ! [[ "$OP_TIMEOUT_SEC" =~ ^[0-9]+$ ]] || [ "$OP_TIMEOUT_SEC" -lt 1 ]; then
    echo "[rdna-bringup] ERROR: --op-timeout-sec must be positive integer" >&2
    exit 2
fi

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/bringup.log"
exec > >(tee "$LOG") 2>&1

echo "=== [1/6] Platform Pre-Flight (Direct ROCr HSA, gfx1151) ==="
uname -a
if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
    echo "FATAL: /dev/kfd is not readable and writable" >&2
    exit 1
fi
if [ -n "$HSA_LIB" ]; then
    [ -r "$HSA_LIB" ] || { echo "FATAL: --hsa-lib unreadable: $HSA_LIB" >&2; exit 1; }
    echo "hsa_lib=$HSA_LIB"
else
    ldconfig -p | grep -E 'libhsa-runtime64\.so' || { echo "FATAL: libhsa-runtime64.so missing" >&2; exit 1; }
fi
if [ -r /sys/class/drm/card0/device/gpu_busy_percent ]; then
    echo "gpu_busy_percent=$(cat /sys/class/drm/card0/device/gpu_busy_percent)"
fi
free -h
df -h "$OUT_DIR"

echo "=== [2/6] Verify Externally Pinned Bundle Manifests, HSACO & libqwen4.so ==="
verify_pinned_bundle "parity-bundle" "$PARITY_BUNDLE" "$PARITY_MANIFEST_SHA" "${PARITY_REQUIRED_FILES[@]}"
verify_pinned_bundle "sweep-bundle" "$SWEEP_BUNDLE" "$SWEEP_MANIFEST_SHA" "${SWEEP_REQUIRED_FILES[@]}"
printf '%s  parity-bundle/bundle.sha256\n%s  sweep-bundle/bundle.sha256\n' \
    "$PARITY_MANIFEST_SHA" "$SWEEP_MANIFEST_SHA" > "$OUT_DIR/bundle-manifests.sha256"

ACTUAL_HSACO_SHA="$(file_sha256 "$HSACO_PATH")"
if [ "$ACTUAL_HSACO_SHA" != "$HSACO_SHA" ]; then
    echo "FATAL: HSACO SHA-256 mismatch: expected=$HSACO_SHA actual=$ACTUAL_HSACO_SHA" >&2
    exit 1
fi
printf '%s  %s\n' "$ACTUAL_HSACO_SHA" "$(basename "$HSACO_PATH")" > "$OUT_DIR/qwen4_rdna_gfx1151.sha256"

ACTUAL_LIB_SHA="$(file_sha256 "$LIBQWEN4_PATH")"
if [ "$ACTUAL_LIB_SHA" != "$LIBQWEN4_SHA" ]; then
    echo "FATAL: libqwen4.so SHA-256 mismatch: expected=$LIBQWEN4_SHA actual=$ACTUAL_LIB_SHA" >&2
    exit 1
fi
printf '%s  %s\n' "$ACTUAL_LIB_SHA" "$(basename "$LIBQWEN4_PATH")" > "$OUT_DIR/libqwen4.sha256"

if command -v ldd >/dev/null 2>&1; then
    ldd "$LIBQWEN4_PATH" | tee "$OUT_DIR/libqwen4.ldd"
    if grep -qE 'libamdhip64|libvulkan|libcuda' "$OUT_DIR/libqwen4.ldd"; then
        echo "FATAL: forbidden runtime dependency detected in libqwen4.so" >&2
        exit 1
    fi
fi

HSA_ARGS=()
if [ -n "$HSA_LIB" ]; then
    HSA_ARGS+=(--hsa-lib "$HSA_LIB")
fi
PF_ARGS=()
if [ "$PREFLIGHT_ONLY" -eq 1 ]; then
    PF_ARGS+=(--preflight-only)
fi

echo "=== [3/6] Live Direct-ROCr HSA Kernel Parity + Planted Mutant Gate (#207/#316) ==="
bash "${PARITY_BUNDLE}/run-rdna-hsa-parity.sh" \
    --prebuilt-dir "$PARITY_BUNDLE" \
    --expected-samp-topk-sha256 "$EXPECTED_SAMP_TOPK_SHA" \
    --expected-q8-sha256 "$EXPECTED_Q8_SHA" \
    --expected-attn-topk-sha256 "$EXPECTED_ATTN_TOPK_SHA" \
    --chip gfx1151 \
    --kernel-timeout-sec "$KERNEL_TIMEOUT_SEC" \
    --out-dir "$OUT_DIR/hsa-parity" \
    "${HSA_ARGS[@]}" \
    "${PF_ARGS[@]}"

echo "=== [4/6] QST1 4-Op Unary Transcendental Capture (#316) ==="
bash "${SWEEP_BUNDLE}/run-rdna-transcendental-sweep.sh" \
    --prebuilt-dir "$SWEEP_BUNDLE" \
    --chip gfx1151 \
    --op-timeout-sec "$OP_TIMEOUT_SEC" \
    --out-dir "$OUT_DIR/qst1" \
    "${HSA_ARGS[@]}" \
    "${PF_ARGS[@]}"

echo "=== [5/6] Optional Read-Only GGUF Model Directory Check ==="
if [ -n "$MODEL_DIR" ]; then
    if [ ! -d "$MODEL_DIR" ]; then
        echo "FATAL: model directory not found: $MODEL_DIR" >&2
        exit 1
    fi
    ls -lh "$MODEL_DIR"/*.gguf | tee "$OUT_DIR/model-gguf-shards.txt"
else
    echo "skipped (--model-dir not supplied)"
fi

echo "=== [6/6] Summary ==="
echo "OK: zero-install bring-up complete (preflight_only=${PREFLIGHT_ONLY}); all outputs contained under ${OUT_DIR}"
