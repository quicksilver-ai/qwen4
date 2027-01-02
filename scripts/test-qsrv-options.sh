#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# End-to-end test of the engine options with a real qsrv and the release archive
# (quicksilver#1656). scripts/test-package-qwen4.sh --native runs it before a release.
# It needs no model and opens no GPU device.
#   Q1: `qsrv recipe help --engine qwen4` lists every option that the library declares, with the
#       value and the recipe that sets it.
#   Q2: qsrv refuses a wrong option name, value or type before it reads the model folder.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: scripts/test-qsrv-options.sh <qsrv> <qwen4 archive.tar.gz>" >&2
  exit 2
fi
OS_NAME="$(uname -s)"
if [ "$OS_NAME" != "Darwin" ] && [ "$OS_NAME" != "Linux" ]; then
  echo "test-qsrv-options.sh requires macOS or Linux (got $OS_NAME)" >&2
  exit 2
fi

QSRV="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-qsrv-options.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

# A project with the package installed, as `qpk install` leaves it.
PKG="$TMP/project/.quickpack/models/qwen4"
mkdir -p "$PKG" "$TMP/empty-model"
tar -xzf "$2" -C "$PKG"

if [ "$OS_NAME" = "Darwin" ]; then
  LIB="$PKG/zig-out/lib/libqwen4.dylib"
  ENDPOINT="metal"
  RECIPE="metal/apple10-m5-ultra-512"
  EXPECT_CHUNK="18432"
  EXPECT_ROUTE="auto"
  # qsrv refuses a device file with another memory size than that of this Mac.
  cat > "$TMP/device.yaml" <<EOF
device_id: apple-m5-ultra
name: Apple M5 Ultra
vendor: apple
os: macos
arch: arm64
gpu_family: apple10
vram_gb: $(($(/usr/sbin/sysctl -n hw.memsize) / 1024 / 1024 / 1024))
unified_memory: true
features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
endpoints: [metal, cpu]
EOF
else
  LIB="$PKG/zig-out/lib/libqwen4.so"
  ENDPOINT="rdna4"
  RECIPE="rdna4/gfx1151-strix-halo"
  EXPECT_CHUNK="0"
  EXPECT_ROUTE="auto"
  cat > "$TMP/device.yaml" <<'EOF'
device_id: amd-strix-halo-gfx1151
name: AMD Strix Halo (gfx1151)
vendor: amd
os: linux
arch: x86_64
gpu_family: gfx1151
unified_memory: true
features: [rdna35, wmma_bf16, wmma_int8, wave32]
endpoints: [rdna4, hip, cpu]
EOF
fi

run_qsrv() {
  (
    cd "$TMP/project"
    env -u QPK_DEVICE -u QSRV_RECIPE -u QSRV_MEMORY_BUDGET_MB \
      QUICKDEVICE_FILE="$TMP/device.yaml" QUICKSILVER_ENDPOINT="$ENDPOINT" \
      "$QSRV" "$@"
  ) > "$TMP/qsrv.log" 2>&1
}

fail() {
  echo "FAIL $1" >&2
  cat "$TMP/qsrv.log" >&2
  exit 1
}

run_qsrv recipe help --engine qwen4 --recipe "$RECIPE" || fail "Q1 recipe help exited with an error"
python3 - "$LIB" "$TMP/qsrv.log" "$RECIPE" "$EXPECT_CHUNK" "$EXPECT_ROUTE" <<'PY' || fail "Q1 recipe help output"
import ctypes, json, re, sys

lib_path, log_path, recipe, expect_chunk, expect_route = sys.argv[1:6]
schema_fn = ctypes.CDLL(lib_path).qs_engine_options_schema_v1
schema_fn.restype = ctypes.c_size_t
schema_fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
size = schema_fn(None, 0)
buf = ctypes.create_string_buffer(size)
assert schema_fn(buf, size) == size
options = json.loads(buf.raw)["options"]
assert options, "the library declares no options"

lines = open(log_path, encoding="utf-8").read().splitlines()
source = {}
for opt in options:
    row = [l for l in lines if re.match(rf"\s+{re.escape(opt['name'])}\s+{opt['type']}\s", l)]
    assert len(row) == 1, f"option {opt['name']}: expected one row, got {row}"
    source[opt["name"]] = row[0]
    assert any(opt["help"] in l for l in lines), f"option {opt['name']}: help text is missing"

chunk = source.pop("prefill_chunk")
assert re.search(rf"\s{re.escape(expect_chunk)}\s+from {re.escape(recipe)}$", chunk), f"wrong value or source: {chunk}"
if expect_route:
    rrow = source.pop("route")
    assert re.search(rf"\s{re.escape(expect_route)}\s+from ", rrow), f"wrong route value or source: {rrow}"
if recipe.startswith("metal/"):
    for name in ("prefill_precision", "kv_cache", "decode_precision"):
        row = source.pop(name)
        assert re.search(r"\s\S+\s+from metal/default$", row), f"wrong source: {row}"
    draft = source.pop("draft_model")
    assert re.search(r'\s"?Qwen4-35B-A3B-Dflash2"?\s+from metal/apple10$', draft), f"wrong value or source: {draft}"
    for name in ("prefill_router", "group_dense", "group_hc", "group_experts", "group_gdn_quant"):
        row = source.pop(name)
        assert re.search(r"\s\S+\s+from metal/apple10$", row), f"wrong source: {row}"
    for name in ("group_rows", "group_draft_rows", "group_draft_requests", "group_q2_head"):
        row = source.pop(name)
        assert re.search(rf"\s\S+\s+from {re.escape(recipe)}$", row), f"wrong source: {row}"
elif recipe.startswith("rdna4/"):
    row = source.pop("decode_precision")
    assert re.search(r"\sauto\s+from rdna4/default$", row), f"wrong value or source: {row}"
for row in source.values():
    assert re.search(r"\sdefault$", row), f"expected the default: {row}"
PY
echo "PASS Q1 recipe help lists every declared option with its value and source"

refuse() {
  local options="$1" expected="$2"
  if run_qsrv --engine qwen4 --model "$TMP/empty-model" --host 127.0.0.1 --port 0 --engine-options "$options"; then
    fail "Q2 qsrv accepted $options"
  fi
  grep -Fq -- "$expected" "$TMP/qsrv.log" || fail "Q2 $options: expected '$expected'"
  if grep -Fq "tokenizer" "$TMP/qsrv.log"; then
    fail "Q2 $options: qsrv read the model folder first"
  fi
}
refuse '{"prefil_chunk":1}' 'unknown engine option "prefil_chunk"; the engine accepts: route, prefill_chunk'
refuse '{"prefill_chunk":-1}' 'engine option "prefill_chunk" must be an integer, at least 0, at most 4294967295, got -1'
refuse '{"prefill_chunk":"512"}' 'engine option "prefill_chunk" must be an integer, at least 0, at most 4294967295, got "512"'
refuse '{"route":"fast"}' 'engine option "route" must be one of: auto, hint8, oq4e, rdna_gguf, got "fast"'

# The same command with a valid option gets past the check and stops at the empty model folder.
if run_qsrv --engine qwen4 --model "$TMP/empty-model" --host 127.0.0.1 --port 0 --engine-options '{"prefill_chunk":1}'; then
  fail "Q2 qsrv started without a model"
fi
grep -Fq "tokenizer" "$TMP/qsrv.log" || fail "Q2 a valid option did not reach the model folder"
echo "PASS Q2 a wrong option is refused before the model folder is read"
