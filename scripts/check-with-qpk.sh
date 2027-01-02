#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# The checks of this repository that the installed command `qpk` makes. `zig build test` runs both.
#   scan: `qpk scan` finds nothing HIGH in the source tree, so that `qpk install` of qwen4 is not refused.
#   lock: quickpack.lock fits quickpack.yaml, and the packages in .quickpack are those of the lock, for the Mac
#         section and for the AMD section.
set -euo pipefail

if [ "$#" -ne 2 ] || { [ "$1" != "scan" ] && [ "$1" != "lock" ]; }; then
  echo "usage: scripts/check-with-qpk.sh scan|lock <qpk>" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
QPK="$2"
if ! command -v "$QPK" > /dev/null; then
  echo "check-with-qpk.sh: no command '$QPK'; install qpk, or give its path with -Dqpk=<path>" >&2
  exit 1
fi

# Shows the whole output only if qpk fails.
run_qpk() {
  local out
  if ! out="$("$QPK" "$@" 2>&1)"; then
    printf '%s\n' "$out" >&2
    echo "check-with-qpk.sh: FAIL qpk $1" >&2
    exit 1
  fi
  printf '%s\n' "${out##*$'\n'}"
}

if [ "$1" = "scan" ]; then
  shopt -s dotglob
  targets=()
  for entry in *; do
    case "$entry" in
      .git | .zig-cache | zig-out | zig-pkg | .quickpack | .claude | .DS_Store) ;;
      *) targets+=("$entry") ;;
    esac
  done
  run_qpk scan "${targets[@]}"
  exit 0
fi

# With a device file for each, one computer checks both sections.
TMP="$(cd "$(mktemp -d "${TMPDIR:-/tmp}/check-with-qpk.XXXXXX")" && pwd -P)"
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/metal.yaml" <<'EOF'
schema_version: 1
device_id: apple-m5
vendor: apple
os: macos
arch: arm64
gpu_family: apple10
endpoints: [metal, metal4, cpu]
features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
driver_version: "Metal 4.1"
runtime_abi: qs-1
unified_memory: true
EOF
cat > "$TMP/rdna4.yaml" <<'EOF'
schema_version: 1
device_id: amd-strix-halo-gfx1151
os: linux
arch: x86_64
vendor: amd
gpu_family: gfx1151
endpoints: [rdna4, hip, cpu]
features: [rdna35, wmma_bf16, wmma_int8, wave32]
vram_gb: 128
unified_memory: true
driver_version: "ROCm 6.10"
runtime_abi: qs-1
EOF
for endpoint in metal rdna4; do
  echo "$endpoint:"
  run_qpk verify --endpoint "$endpoint" --device "$TMP/$endpoint.yaml"
done
