#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Regression tests for scripts/package-qwen4.sh (#1641):
# - unit mode (default): compiles a tiny real arm64 Mach-O stub dylib exporting
#   qs_engine_plugin_init_v2 and verifies happy path, determinism, LC_ID_DYLIB
#   normalization, locked #1641 .meta.json schema, zero-Zig/zero-Xcode dlopen smoke,
#   and fail-closed negative checks (non-system dylib dep, library or kernel archives
#   for another macOS than min_os, missing LC_CODE_SIGNATURE, wrong binary header,
#   disabled/0-unit AOT receipt, ABI mismatch, path of the build folder in the library).
# - --native mode: runs real scripts/package-qwen4.sh on Darwin-arm64, then
#   scripts/test-qsrv-options.sh on the archive with the given qsrv, then builds the
#   same source in another folder and compares the two archives.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

MODE="unit"
QSRV=""
if [ "$#" -gt 0 ]; then
  if [ "$#" -eq 2 ] && [ "$1" = "--native" ]; then
    MODE="native"
    QSRV="$2"
  else
    echo "usage: scripts/test-package-qwen4.sh [--native <qsrv>]" >&2
    exit 2
  fi
fi

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

HOST_KEY="$(uname -s)-$(uname -m)"
VERSION="$(awk '/^  version: / {print $2; exit}' "$ROOT/quickpack.yaml")"

if [ "$HOST_KEY" != "Darwin-arm64" ]; then
  if [ "$HOST_KEY" != "Linux-x86_64" ]; then
    if [ "$MODE" = "native" ]; then
      echo "SKIP test-package-qwen4 --native (requires Darwin-arm64 or Linux-x86_64, got $HOST_KEY)"
      exit 0
    fi
    rc=0
    out="$(bash "$ROOT/scripts/package-qwen4.sh" 2>&1)" || rc=$?
    if [ "$rc" -eq 2 ] && grep -Fq "requires a Darwin-arm64 host" <<< "$out"; then
      pass "L1 package-qwen4.sh fails closed on unsupported host ($HOST_KEY)"
    else
      fail "L1 non-Darwin refusal" "rc=$rc out=$out"
    fi
    echo "package-qwen4 tests: ${PASS} passed, ${FAIL} failed"
    [ "$FAIL" -eq 0 ]
    exit 0
  fi

  TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-package-qwen4.XXXXXX")"
  trap 'chmod -R u+rwx "$TMP" 2>/dev/null || true; rm -rf "$TMP"' EXIT

  check_layout_linux() {
    local repo="$1" archive="$2" listed
    listed="$(bash "$repo/scripts/package-qwen4.sh" --list-files linux-x86_64-rdna4-gfx1151-gfx1201)"
    python3 - "$repo" "$archive" "$listed" <<'PY'
import pathlib, sys, tarfile

repo, archive, listed = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3].splitlines()
with tarfile.open(archive, "r:gz") as tf:
    names = [m.name for m in tf.getmembers()]
    assert names == listed, f"archive has {names}, the script lists {listed}"
    source = {p.relative_to(repo).as_posix(): p.read_bytes() for p in (repo / "recipes").rglob("*") if p.suffix in (".yaml", ".yml")}
    packed = {n: tf.extractfile(n).read() for n in names if n.startswith("recipes/")}
    assert "recipes/rdna4/default.yaml" in source
    assert packed == source, f"packed recipes {sorted(packed)}, source tree {sorted(source)}"
    assert "chat_template.jinja" in names, "the archive has no chat_template.jinja"
    assert tf.extractfile("chat_template.jinja").read() == (repo / "chat_template.jinja").read_bytes()
PY
  }

  if [ "$MODE" = "native" ]; then
    OUT_DIR="$TMP/out"
    rc=0
    out="$(bash "$ROOT/scripts/package-qwen4.sh" --out-dir "$OUT_DIR" linux-x86_64-rdna4-gfx1151-gfx1201 2>&1)" || rc=$?
    printf '%s\n' "$out"
    archive="$OUT_DIR/qwen4-${VERSION}-linux-x86_64-rdna4-gfx1151-gfx1201.tar.gz"
    if [ "$rc" -eq 0 ] && [ -f "$archive" ] && [ -f "${archive}.sha256" ] && [ -f "${archive}.meta.json" ]; then
      check_layout_linux "$ROOT" "$archive"
      python3 - "$archive" "${archive}.meta.json" <<'PY'
import hashlib, json, sys, tarfile

archive, meta_path = sys.argv[1], sys.argv[2]
meta = json.loads(open(meta_path, "r", encoding="utf-8").read())

h = hashlib.sha256()
with open(archive, "rb") as f:
    for chunk in iter(lambda: f.read(65536), b""):
        h.update(chunk)
assert meta["sha256"] == h.hexdigest()
assert meta["os"] == "linux"
assert meta["arch"] == "x86_64"
assert "min_os" not in meta
assert meta["backend"] == "rdna4"
assert meta["gpu_families"] == ["gfx1151", "gfx1201"]
assert meta["required_features"] == ["wave32", "wmma_bf16", "wmma_int8"]
assert meta["abi"] == {"engine_abi": 2, "model_abi": 3}
assert len(meta["binaries"]) == 1
assert meta["binaries"][0]["path"] == "zig-out/lib/libqwen4.so"
assert meta["toolchain"]["cpu"] == "x86_64_v3"
assert len(meta["toolchain"]["aot_rdna_bundles"]) == 2
assert isinstance(meta["toolchain"].get("compiler_version"), str) and meta["toolchain"]["compiler_version"]
assert isinstance(meta["toolchain"].get("clang_bin_sha256"), str) and len(meta["toolchain"]["clang_bin_sha256"]) == 64

with tarfile.open(archive, "r:gz") as tf:
    for m in tf.getmembers():
        assert m.isfile() and not m.issym() and not m.islnk()
    plasm_notice = tf.extractfile("THIRD-PARTY-PLASM.txt").read().decode("utf-8")
    assert "Advanced Micro Devices, Inc." in plasm_notice
    assert "Plasm Contributors" in plasm_notice
    assert "Permission is hereby granted, free of charge" in plasm_notice
    so_bytes = tf.extractfile("zig-out/lib/libqwen4.so").read()
    assert hashlib.sha256(so_bytes).hexdigest() == meta["binaries"][0]["sha256"]
PY
      pass "N1 native Linux package-qwen4.sh built, verified ELF64/embedded HSACOs/dlopen smoke, and matched #1641 schema"
      if bash "$ROOT/scripts/test-qsrv-options.sh" "$QSRV" "$archive"; then
        pass "N2 a real qsrv lists and checks the engine options of the Linux archive"
      else
        fail "N2 Linux engine options with a real qsrv" "see above"
      fi
    else
      fail "N1 native Linux package-qwen4.sh" "rc=$rc"
    fi
    echo "package-qwen4 tests: ${PASS} passed, ${FAIL} failed"
    [ "$FAIL" -eq 0 ]
    exit 0
  fi

  # Unit mode on Linux-x86_64:
  # L1: default Darwin target still fails closed on Linux.
  rc=0
  out="$(bash "$ROOT/scripts/package-qwen4.sh" 2>&1)" || rc=$?
  if [ "$rc" -eq 2 ] && grep -Fq "requires a Darwin-arm64 host" <<< "$out"; then
    pass "L1 package-qwen4.sh default Metal target fails closed on Linux ($HOST_KEY)"
  else
    fail "L1 non-Darwin refusal" "rc=$rc out=$out"
  fi

  # L2..L5: isolated sandbox + real compiled ELF64 x86_64 stub .so.
  SANDBOX="$TMP/repo"
  mkdir -p "$SANDBOX/scripts"
  cp "$ROOT/scripts/package-qwen4.sh" "$SANDBOX/scripts/package-qwen4.sh"
  chmod 755 "$SANDBOX/scripts/package-qwen4.sh"
  cp "$ROOT/quickpack.yaml" "$SANDBOX/quickpack.yaml"
  cp "$ROOT/LICENSE" "$SANDBOX/LICENSE"
  cp "$ROOT/NOTICE" "$SANDBOX/NOTICE"
  cp "$ROOT/THIRD-PARTY-MLX.txt" "$SANDBOX/THIRD-PARTY-MLX.txt"
  cp "$ROOT/THIRD-PARTY-PLASM.txt" "$SANDBOX/THIRD-PARTY-PLASM.txt"
  cp "$ROOT/chat_template.jinja" "$SANDBOX/chat_template.jinja"
  cp -R "$ROOT/recipes" "$SANDBOX/recipes"

  FIXTURES="$TMP/fixtures"
  mkdir -p "$FIXTURES"
  cat > "$FIXTURES/stub.c" <<'EOF'
#include <stdint.h>
#include <string.h>
typedef struct {
    uint32_t size;
    uint32_t version;
    uint64_t reserved[8];
} FakeEngine;
/* Minimal 64-byte ELF64 LE EM_AMDGPU (224 = 0xe0) marker payload for unit test. */
#define AMDGPU_ELF { 0x7f,'E','L','F', 2,1,1,0, 0,0,0,0,0,0,0,0, 3,0, 0xe0,0, 1,0,0,0 }
#ifdef WITH_HSACO
__attribute__((used)) static const uint8_t hsaco_1[64] = AMDGPU_ELF;
__attribute__((used)) static const uint8_t hsaco_2[64] = AMDGPU_ELF;
#endif
#ifndef NO_CPU_GATE
__attribute__((used)) static const char cpu_gate[] = "this ready-built library needs a processor with AVX2";
#endif
#ifdef NEW_GLIBC
/* Puts the name of a symbol version into the dynamic string table. */
int new_glibc(void) __asm__(NEW_GLIBC);
int new_glibc(void) { return 0; }
#endif
int qs_engine_plugin_init_v2(void* out_table, uint32_t cap, uint32_t* out_written) {
    if (!out_table || !out_written || cap < sizeof(FakeEngine)) return -1;
    FakeEngine e;
    memset(&e, 0, sizeof(e));
    e.size = (uint32_t)sizeof(FakeEngine);
    e.version = ENGINE_VERSION;
    memcpy(out_table, &e, sizeof(e));
    *out_written = (uint32_t)sizeof(FakeEngine);
    return 0;
}
EOF

  # Some distributions switch on packed relocations, which need glibc 2.36.
  stub() { # <library> <options of the compiler...>
    local lib="$1"
    shift
    /usr/bin/cc -shared -fPIC -Wl,-z,nopack-relative-relocs "$@" -o "$FIXTURES/$lib" "$FIXTURES/stub.c"
  }
  stub libqwen4_ok.so -DENGINE_VERSION=2 -DWITH_HSACO
  stub libqwen4_no_hsaco.so -DENGINE_VERSION=2
  stub libqwen4_bad_abi.so -DENGINE_VERSION=1 -DWITH_HSACO
  stub libqwen4_bad_rpath.so -Wl,-rpath,/opt/forbidden -DENGINE_VERSION=2 -DWITH_HSACO
  stub libqwen4_new_glibc.so '-DNEW_GLIBC="GLIBC_2.999"' -DENGINE_VERSION=2 -DWITH_HSACO
  stub libqwen4_glibc_marker.so '-DNEW_GLIBC="GLIBC_ABI_DT_RELR"' -DENGINE_VERSION=2 -DWITH_HSACO
  stub libqwen4_no_cpu_gate.so -DNO_CPU_GATE -DENGINE_VERSION=2 -DWITH_HSACO

  python3 - "$FIXTURES" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
(d / "rdna_aot_ok.json").write_text(json.dumps({
    "enabled": True,
    "engine_abi": 2,
    "model_abi": 3,
    "engine_struct_size": 72,
    "compiler_version": "clang version 19.1.1 (mock)",
    "clang_bin_sha256": "c" * 64,
    "bundles": [
        {"chip": "gfx1151", "name": "qwen4_rdna_gfx1151.hsaco", "bytes": 64, "sha256": "a" * 64},
        {"chip": "gfx1201", "name": "qwen4_rdna_gfx1201.hsaco", "bytes": 64, "sha256": "b" * 64},
    ],
}, indent=2) + "\n", encoding="utf-8")
(d / "rdna_aot_disabled.json").write_text(json.dumps({
    "enabled": False,
    "engine_abi": 2,
    "model_abi": 3,
    "engine_struct_size": 72,
    "bundles": [],
}, indent=2) + "\n", encoding="utf-8")
(d / "THIRD-PARTY-TURBONAX-NOTICE.txt").write_text("TurboNAX NOTICE (mock)\nmlx-serve\n", encoding="utf-8")
(d / "LICENSE-MIT").write_text("MIT License (mock)\n", encoding="utf-8")
PY

  FAKE_ZIG="$TMP/fake-zig"
  cat > "$FAKE_ZIG" <<'SH'
#!/bin/sh
set -eu
if [ "${1:-}" = "version" ]; then
  echo "0.17.1-mock"
  exit 0
fi
if [ -n "${FAKE_ZIG_ARGS_LOG:-}" ]; then
  printf '%s\n' "$@" > "$FAKE_ZIG_ARGS_LOG"
fi
prefix=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--prefix" ]; then
    prefix="$2"
    shift 2
  else
    shift
  fi
done
mkdir -p "$prefix/lib" "$prefix/share/qwen4"
cp "$FAKE_ZIG_SO" "$prefix/lib/libqwen4.so"
chmod 755 "$prefix/lib/libqwen4.so"
cp "$FAKE_ZIG_AOT_JSON" "$prefix/share/qwen4/rdna-aot-identity.json"
cp "$(dirname "$FAKE_ZIG_AOT_JSON")/THIRD-PARTY-TURBONAX-NOTICE.txt" "$prefix/share/qwen4/THIRD-PARTY-TURBONAX-NOTICE.txt"
cp "$(dirname "$FAKE_ZIG_AOT_JSON")/LICENSE-MIT" "$prefix/share/qwen4/LICENSE-MIT"
SH
  chmod 755 "$FAKE_ZIG"

  OUT1="$TMP/out1"
  OUT2="$TMP/out2"
  ARGS_LOG="$TMP/zig-args.txt"
  rc=0
  out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_SO="$FIXTURES/libqwen4_ok.so" FAKE_ZIG_AOT_JSON="$FIXTURES/rdna_aot_ok.json" FAKE_ZIG_ARGS_LOG="$ARGS_LOG" \
    bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT1" linux-x86_64-rdna4-gfx1151-gfx1201 2>&1)" || rc=$?
  rc2=0
  ZIG="$FAKE_ZIG" FAKE_ZIG_SO="$FIXTURES/libqwen4_ok.so" FAKE_ZIG_AOT_JSON="$FIXTURES/rdna_aot_ok.json" \
    bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT2" linux-x86_64-rdna4-gfx1151-gfx1201 >/dev/null 2>&1 || rc2=$?
  arc1="$OUT1/qwen4-${VERSION}-linux-x86_64-rdna4-gfx1151-gfx1201.tar.gz"
  arc2="$OUT2/qwen4-${VERSION}-linux-x86_64-rdna4-gfx1151-gfx1201.tar.gz"
  if [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ] && cmp "$arc1" "$arc2" \
     && grep -Fqx -- "-Dtarget=x86_64-linux-gnu.2.31" "$ARGS_LOG" \
     && grep -Fqx -- "-Dcpu=x86_64_v3" "$ARGS_LOG" \
     && grep -Fqx -- "-Dprecompile-rdna=true" "$ARGS_LOG" \
     && grep -Fq "dlopen smoke PASS" <<< "$out"; then
    check_layout_linux "$SANDBOX" "$arc1"
    pass "L2 Linux happy path: deterministic archive, exact #1641 .meta.json schema, embedded HSACOs, and dlopen smoke"
  else
    fail "L2 Linux happy path" "rc=$rc rc2=$rc2 out=$out"
  fi

  for pair in \
    "L3:$FIXTURES/libqwen4_no_hsaco.so:$FIXTURES/rdna_aot_ok.json:embedded AMDGPU HSACO bundles" \
    "L4:$FIXTURES/libqwen4_bad_abi.so:$FIXTURES/rdna_aot_ok.json:Engine.version=1, expected 2" \
    "L5:$FIXTURES/libqwen4_bad_rpath.so:$FIXTURES/rdna_aot_ok.json:forbidden DT_RPATH/DT_RUNPATH" \
    "L6:$FIXTURES/libqwen4_ok.so:$FIXTURES/rdna_aot_disabled.json:AOT RDNA HSACO precompilation must be enabled" \
    "L8:$FIXTURES/libqwen4_new_glibc.so:$FIXTURES/rdna_aot_ok.json:needs glibc 2.999, newer than 2.31" \
    "L9:$FIXTURES/libqwen4_glibc_marker.so:$FIXTURES/rdna_aot_ok.json:needs GLIBC_ABI_DT_RELR, newer than glibc 2.31" \
    "L10:$FIXTURES/libqwen4_no_cpu_gate.so:$FIXTURES/rdna_aot_ok.json:does not refuse a processor without x86-64-v3"
  do
    IFS=':' read -r label so_path aot_path want_msg <<< "$pair"
    OUT_NEG="$TMP/out-$label"
    rc=0
    out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_SO="$so_path" FAKE_ZIG_AOT_JSON="$aot_path" \
      bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_NEG" linux-x86_64-rdna4-gfx1151-gfx1201 2>&1)" || rc=$?
    if [ "$rc" -ne 0 ] && [ ! -e "$OUT_NEG/qwen4-${VERSION}-linux-x86_64-rdna4-gfx1151-gfx1201.tar.gz" ] \
       && grep -Fq "$want_msg" <<< "$out"; then
      pass "$label Linux fail-closed check ($want_msg)"
    else
      fail "$label Linux fail-closed check" "rc=$rc out=$out"
    fi
  done

  # L7: B5 fail-closed check — Linux archive refused if AMD/Plasm MIT notice is missing or stripped.
  mv "$SANDBOX/THIRD-PARTY-PLASM.txt" "$TMP/THIRD-PARTY-PLASM.txt.bak"
  printf 'Incomplete notice\n' > "$SANDBOX/THIRD-PARTY-PLASM.txt"
  OUT_L7="$TMP/out-L7"
  rc=0
  out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_SO="$FIXTURES/libqwen4_ok.so" FAKE_ZIG_AOT_JSON="$FIXTURES/rdna_aot_ok.json" \
    bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_L7" linux-x86_64-rdna4-gfx1151-gfx1201 2>&1)" || rc=$?
  mv "$TMP/THIRD-PARTY-PLASM.txt.bak" "$SANDBOX/THIRD-PARTY-PLASM.txt"
  if [ "$rc" -ne 0 ] && [ ! -e "$OUT_L7/qwen4-${VERSION}-linux-x86_64-rdna4-gfx1151-gfx1201.tar.gz" ] \
     && grep -Fq "THIRD-PARTY-PLASM.txt must contain AMD/Plasm MIT copyright lines" <<< "$out"; then
    pass "L7 Linux fail-closed check (AMD/Plasm MIT notice required)"
  else
    fail "L7 AMD/Plasm MIT notice refusal" "rc=$rc out=$out"
  fi

  echo "package-qwen4 tests: ${PASS} passed, ${FAIL} failed"
  [ "$FAIL" -eq 0 ]
  exit 0
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-package-qwen4.XXXXXX")"
trap 'chmod -R u+rwx "$TMP" 2>/dev/null || true; rm -rf "$TMP"' EXIT

# The archive holds exactly the files that the script lists, and every file below recipes/ and the
# chat template of the source tree, unchanged. The second check does not use the list, so a gap in the list is found.
check_layout() {
  local repo="$1" archive="$2" listed
  listed="$(bash "$repo/scripts/package-qwen4.sh" --list-files)"
  python3 - "$repo" "$archive" "$listed" <<'PY'
import pathlib, sys, tarfile

repo, archive, listed = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3].splitlines()
with tarfile.open(archive, "r:gz") as tf:
    names = [m.name for m in tf.getmembers()]
    assert names == listed, f"archive has {names}, the script lists {listed}"
    source = {p.relative_to(repo).as_posix(): p.read_bytes() for p in (repo / "recipes").rglob("*") if p.suffix in (".yaml", ".yml")}
    packed = {n: tf.extractfile(n).read() for n in names if n.startswith("recipes/")}
    assert "recipes/metal/default.yaml" in source
    assert packed == source, f"packed recipes {sorted(packed)}, source tree {sorted(source)}"
    assert "chat_template.jinja" in names, "the archive has no chat_template.jinja"
    assert tf.extractfile("chat_template.jinja").read() == (repo / "chat_template.jinja").read_bytes()
PY
}

if [ "$MODE" = "native" ]; then
  OUT_DIR="$TMP/out"
  rc=0
  out="$(bash "$ROOT/scripts/package-qwen4.sh" --out-dir "$OUT_DIR" darwin-arm64-metal-apple10 2>&1)" || rc=$?
  printf '%s\n' "$out"
  archive="$OUT_DIR/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz"
  if [ "$rc" -eq 0 ] && [ -f "$archive" ] && [ -f "${archive}.sha256" ] && [ -f "${archive}.meta.json" ]; then
    check_layout "$ROOT" "$archive"
    python3 - "$archive" "${archive}.meta.json" <<'PY'
import hashlib, json, sys, tarfile

archive, meta_path = sys.argv[1], sys.argv[2]
meta = json.loads(open(meta_path, "r", encoding="utf-8").read())

h = hashlib.sha256()
with open(archive, "rb") as f:
    for chunk in iter(lambda: f.read(65536), b""):
        h.update(chunk)
assert meta["sha256"] == h.hexdigest()
assert meta["os"] == "macos"
assert meta["arch"] == "arm64"
assert meta["min_os"] == "27.2"
assert meta["backend"] == "metal"
assert meta["gpu_families"] == ["apple10"]
assert meta["min_metal"] == "4.0"
assert meta["required_features"] == ["metal4", "nax_bf16", "nax_int8"]
assert meta["abi"] == {"engine_abi": 2, "model_abi": 3}
assert len(meta["binaries"]) == 1
assert meta["binaries"][0]["path"] == "zig-out/lib/libqwen4.dylib"
assert meta["toolchain"]["aot_unit_count"] > 0

with tarfile.open(archive, "r:gz") as tf:
    for m in tf.getmembers():
        assert m.isfile() and not m.issym() and not m.islnk()
    lic_text = tf.extractfile("LICENSE").read().decode("utf-8")
    assert "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" in lic_text
    assert len(tf.extractfile("LICENSE-MIT").read()) > 100
    assert b"mlx-serve" in tf.extractfile("THIRD-PARTY-TURBONAX-NOTICE.txt").read()
    dylib_bytes = tf.extractfile("zig-out/lib/libqwen4.dylib").read()
    assert hashlib.sha256(dylib_bytes).hexdigest() == meta["binaries"][0]["sha256"]
PY
    pass "N1 native package-qwen4.sh built, verified AOT/Mach-O/LC_CODE_SIGNATURE/dlopen smoke, and matched locked #1641 schema"
    if bash "$ROOT/scripts/test-qsrv-options.sh" "$QSRV" "$archive"; then
      pass "N2 a real qsrv lists and checks the engine options of the archive"
    else
      fail "N2 engine options with a real qsrv" "see above"
    fi
    # The same source, built again in a folder with a longer name (#481). `git ls-files` leaves the build caches out.
    AGAIN="$TMP/the-same-source-in-another-folder"
    mkdir -p "$AGAIN"
    git -C "$ROOT" ls-files -z | tar -C "$ROOT" --null -T - -cf - | tar -xf - -C "$AGAIN"
    # The packages that `qpk install --no-build` put there are not in git.
    mkdir -p "$AGAIN/.quickpack"
    cp -R "$ROOT/.quickpack/libs" "$AGAIN/.quickpack/libs"
    if bash "$AGAIN/scripts/package-qwen4.sh" --out-dir "$TMP/out-again" darwin-arm64-metal-apple10 \
       && cmp "$archive" "$TMP/out-again/$(basename "$archive")"; then
      pass "N3 a build in another folder gives the same archive"
    else
      fail "N3 build in another folder" "see above"
    fi
  else
    fail "N1 native package-qwen4.sh" "rc=$rc"
  fi
  echo "package-qwen4 tests: ${PASS} passed, ${FAIL} failed"
  [ "$FAIL" -eq 0 ]
  exit 0
fi

# Unit mode on Darwin-arm64: isolated sandbox + real compiled arm64 stub dylibs.
SANDBOX="$TMP/repo"
mkdir -p "$SANDBOX/scripts"
cp "$ROOT/scripts/package-qwen4.sh" "$SANDBOX/scripts/package-qwen4.sh"
chmod 755 "$SANDBOX/scripts/package-qwen4.sh"
cp "$ROOT/quickpack.yaml" "$SANDBOX/quickpack.yaml"
cp "$ROOT/LICENSE" "$SANDBOX/LICENSE"
cp "$ROOT/NOTICE" "$SANDBOX/NOTICE"
cp "$ROOT/THIRD-PARTY-MLX.txt" "$SANDBOX/THIRD-PARTY-MLX.txt"
cp "$ROOT/THIRD-PARTY-PLASM.txt" "$SANDBOX/THIRD-PARTY-PLASM.txt"
cp "$ROOT/chat_template.jinja" "$SANDBOX/chat_template.jinja"
cp -R "$ROOT/recipes" "$SANDBOX/recipes"
# quickserve also loads recipes that end in .yml.
cp "$ROOT/recipes/metal/default.yaml" "$SANDBOX/recipes/metal/other.yml"

FIXTURES="$TMP/fixtures"
mkdir -p "$FIXTURES"

cat > "$FIXTURES/stub.c" <<'EOF'
#include <stdint.h>
#include <string.h>
typedef struct {
    uint32_t size;
    uint32_t version;
    uint64_t reserved[8];
} FakeEngine;
/* The start of a Metal kernel archive: macOS major at byte 12 (u16), minor at 14, patch at 15, size 96,
   function list at 88. */
#define ARCHIVE(major, minor, patch) { 'M','T','L','B', 1,0x80, 2,0, 9,0, 0,0x81, major,0, minor,patch, 96,0,0,0,0,0,0,0, 88 }
#ifdef ARCHIVE_1
__attribute__((used)) static const uint8_t archive_1[96] = ARCHIVE_1;
#endif
#ifdef ARCHIVE_2
__attribute__((used)) static const uint8_t archive_2[96] = ARCHIVE_2;
#endif
#ifdef BUILD_PATH
__attribute__((used)) static const char build_path[] = BUILD_PATH;
#endif
#ifdef LOCAL_FUNCTION
__attribute__((used, noinline)) static int local_function(int x) { return x + 1; }
#endif
int qs_engine_plugin_init_v2(void* out_table, uint32_t cap, uint32_t* out_written) {
    if (!out_table || !out_written || cap < sizeof(FakeEngine)) return -1;
    FakeEngine e;
    memset(&e, 0, sizeof(e));
    e.size = (uint32_t)sizeof(FakeEngine);
    e.version = ENGINE_VERSION;
    memcpy(out_table, &e, sizeof(e));
    *out_written = (uint32_t)sizeof(FakeEngine);
    return 0;
}
EOF

# build_stub <name> <minimum macOS> <install name> <cc flag>...
build_stub() {
  local name="$1" macos="$2" install_name="$3"
  shift 3
  /usr/bin/cc -dynamiclib -target "arm64-apple-macos$macos" -install_name "$install_name" "$@" \
    -o "$FIXTURES/libqwen4_$name.dylib" "$FIXTURES/stub.c"
}
ID="@rpath/libqwen4.dylib"
build_stub ok 27.2 "$ID" -DENGINE_VERSION=2 "-DARCHIVE_1=ARCHIVE(27,2,0)"
build_stub bad_id 27.2 /tmp/leaked/build/libqwen4.dylib -DENGINE_VERSION=2 "-DARCHIVE_1=ARCHIVE(27,2,0)"
build_stub bad_abi 27.2 "$ID" -DENGINE_VERSION=1 "-DARCHIVE_1=ARCHIVE(27,2,0)"
build_stub old_minos 26.2 "$ID" -DENGINE_VERSION=2 "-DARCHIVE_1=ARCHIVE(27,2,0)"
build_stub mixed_archives 27.2 "$ID" -DENGINE_VERSION=2 "-DARCHIVE_1=ARCHIVE(27,2,0)" "-DARCHIVE_2=ARCHIVE(26,2,0)"
build_stub patched_archive 27.2 "$ID" -DENGINE_VERSION=2 "-DARCHIVE_1=ARCHIVE(27,2,1)"
build_stub no_archive 27.2 "$ID" -DENGINE_VERSION=2

python3 - "$FIXTURES" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
elf = bytearray(64)
elf[0:6] = b"\x7fELF\x02\x01"
elf[18:20] = b"\xb7\x00"
(d / "libqwen4_elf.dylib").write_bytes(elf)

(d / "aot_ok.json").write_text(json.dumps({
    "enabled": True,
    "unit_count": 41,
    "engine_abi": 2,
    "model_abi": 3,
    "engine_struct_size": 72,
    "admitted_version": "32023.922",
    "compiler_version": "32023.922.4",
    "sdk_version": "27.2",
    "sdk_build_version": "27B100",
    "metal_bin_sha256": "a" * 64,
    "metallib_bin_sha256": "b" * 64,
    "archives": [{"name": "qwen4_served.metallib", "sha256": "c" * 64}],
}, indent=2) + "\n", encoding="utf-8")

(d / "aot_disabled.json").write_text(json.dumps({
    "enabled": False,
    "unit_count": 0,
    "engine_abi": 2,
    "model_abi": 3,
    "engine_struct_size": 72,
    "archives": [],
}, indent=2) + "\n", encoding="utf-8")

(d / "aot_missing_model_abi.json").write_text(json.dumps({
    "enabled": True,
    "unit_count": 41,
    "engine_abi": 2,
    "engine_struct_size": 72,
    "admitted_version": "32023.922",
    "archives": [{"name": "qwen4_served.metallib", "sha256": "c" * 64}],
}, indent=2) + "\n", encoding="utf-8")

(d / "aot_model_abi_4.json").write_text(json.dumps({
    "enabled": True,
    "unit_count": 41,
    "engine_abi": 2,
    "model_abi": 4,
    "engine_struct_size": 72,
    "admitted_version": "32023.922",
    "compiler_version": "32023.922.4",
    "sdk_version": "27.2",
    "sdk_build_version": "27B100",
    "metal_bin_sha256": "a" * 64,
    "metallib_bin_sha256": "b" * 64,
    "archives": [{"name": "qwen4_served.metallib", "sha256": "c" * 64}],
}, indent=2) + "\n", encoding="utf-8")

(d / "aot_unpinned.json").write_text(json.dumps({
    "enabled": True,
    "unit_count": 41,
    "engine_abi": 2,
    "model_abi": 3,
    "engine_struct_size": 72,
    "admitted_version": "unpinned",
    "compiler_version": "32023.922.4",
    "archives": [{"name": "qwen4_served.metallib", "sha256": "c" * 64}],
}, indent=2) + "\n", encoding="utf-8")

(d / "THIRD-PARTY-TURBONAX-NOTICE.txt").write_text("TurboNAX NOTICE (mock)\nmlx-serve\n", encoding="utf-8")
(d / "LICENSE-MIT").write_text("MIT License (mock)\n", encoding="utf-8")
PY

FAKE_ZIG="$TMP/fake-zig"
cat > "$FAKE_ZIG" <<'SH'
#!/bin/sh
set -eu
if [ "${1:-}" = "version" ]; then
  echo "0.17.1-mock"
  exit 0
fi
if [ -n "${FAKE_ZIG_ARGS_LOG:-}" ]; then
  printf '%s\n' "$@" > "$FAKE_ZIG_ARGS_LOG"
fi
prefix=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--prefix" ]; then
    prefix="$2"
    shift 2
  else
    shift
  fi
done
mkdir -p "$prefix/lib" "$prefix/share/qwen4"
cp "$FAKE_ZIG_DYLIB" "$prefix/lib/libqwen4.dylib"
chmod 755 "$prefix/lib/libqwen4.dylib"
cp "$FAKE_ZIG_AOT_JSON" "$prefix/share/qwen4/aot-identity.json"
cp "$(dirname "$FAKE_ZIG_AOT_JSON")/THIRD-PARTY-TURBONAX-NOTICE.txt" "$prefix/share/qwen4/THIRD-PARTY-TURBONAX-NOTICE.txt"
cp "$(dirname "$FAKE_ZIG_AOT_JSON")/LICENSE-MIT" "$prefix/share/qwen4/LICENSE-MIT"
SH
chmod 755 "$FAKE_ZIG"

# P1: happy path + determinism + exact locked #1641 .meta.json schema.
OUT1="$TMP/out1"
OUT2="$TMP/out2"
ARGS_LOG="$TMP/zig-args.txt"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" FAKE_ZIG_ARGS_LOG="$ARGS_LOG" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT1" darwin-arm64-metal-apple10 2>&1)" || rc=$?
rc2=0
ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT2" darwin-arm64-metal-apple10 >/dev/null 2>&1 || rc2=$?

arc1="$OUT1/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz"
arc2="$OUT2/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz"
if [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ] \
   && cmp "$arc1" "$arc2" \
   && grep -Fqx -- "-Dtarget=aarch64-macos.27.2" "$ARGS_LOG" \
   && grep -Fqx -- "-Dprecompile-metal=true" "$ARGS_LOG" \
   && grep -Fq "zero-Zig/zero-Xcode dlopen smoke PASS" <<< "$out"; then
  check_layout "$SANDBOX" "$arc1"
  python3 - "$arc1" "${arc1}.meta.json" <<'PY'
import hashlib, json, sys, tarfile
arc, meta_p = sys.argv[1], sys.argv[2]
meta = json.loads(open(meta_p, "r", encoding="utf-8").read())
allowed_top = {
    "name", "sha256", "os", "arch", "min_os", "backend",
    "gpu_families", "min_metal", "required_features", "abi", "binaries", "toolchain",
}
assert set(meta.keys()) == allowed_top, f"unexpected keys: {set(meta.keys())}"
assert meta["os"] == "macos" and meta["arch"] == "arm64"
assert meta["min_os"] == "27.2" and meta["backend"] == "metal"
assert meta["gpu_families"] == ["apple10"]
assert meta["min_metal"] == "4.0"
assert meta["required_features"] == ["metal4", "nax_bf16", "nax_int8"]
assert meta["abi"] == {"engine_abi": 2, "model_abi": 3}
assert len(meta["binaries"]) == 1 and meta["binaries"][0]["path"] == "zig-out/lib/libqwen4.dylib"
assert meta["toolchain"]["aot_unit_count"] == 41
with tarfile.open(arc, "r:gz") as tf:
    dylib_sha = hashlib.sha256(tf.extractfile("zig-out/lib/libqwen4.dylib").read()).hexdigest()
    assert dylib_sha == meta["binaries"][0]["sha256"]
PY
  pass "P1 happy path: deterministic archive, exact #1641 .meta.json schema, and zero-Zig/zero-Xcode dlopen smoke"
else
  fail "P1 happy path" "rc=$rc rc2=$rc2 out=$out"
fi

# P2: leaked LC_ID_DYLIB auto-normalized to @rpath/libqwen4.dylib and re-signed ad-hoc.
OUT_P2="$TMP/out-p2"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_bad_id.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P2" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -eq 0 ] && grep -Fq "LC_ID_DYLIB @rpath/libqwen4.dylib" <<< "$out"; then
  pass "P2 leaked LC_ID_DYLIB auto-normalized to @rpath/libqwen4.dylib and re-signed"
else
  fail "P2 LC_ID_DYLIB normalization" "rc=$rc out=$out"
fi

# P3: disabled / 0-unit AOT receipt refused (rt_jit == 0 gate).
OUT_P3="$TMP/out-p3"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_disabled.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P3" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P3/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "AOT Metal precompilation must be enabled" <<< "$out"; then
  pass "P3 disabled/0-unit AOT receipt refused"
else
  fail "P3 disabled AOT refusal" "rc=$rc out=$out"
fi

# P4: forbidden non-system otool -L dependency refused.
MOCK_BAD_DEPS="$TMP/mock-bad-deps"
mkdir -p "$MOCK_BAD_DEPS"
cat > "$MOCK_BAD_DEPS/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-L" ]; then
  echo "libqwen4.dylib:"
  echo "	@rpath/libqwen4.dylib (compatibility version 0.0.0, current version 0.0.0)"
  echo "	/opt/homebrew/lib/libzstd.1.dylib (compatibility version 1.0.0, current version 1.5.0)"
  echo "	/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1351.0.0)"
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_BAD_DEPS/otool"
OUT_P4="$TMP/out-p4"
rc=0
out="$(PATH="$MOCK_BAD_DEPS:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P4" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P4/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "forbidden non-system dylib dependency: /opt/homebrew/lib/libzstd.1.dylib" <<< "$out"; then
  pass "P4 forbidden non-system otool -L dependency refused"
else
  fail "P4 non-system otool -L refusal" "rc=$rc out=$out"
fi

# P4b: path-traversal /usr/lib/../../opt/x.dylib dependency refused.
MOCK_TRAV_DEPS="$TMP/mock-trav-deps"
mkdir -p "$MOCK_TRAV_DEPS"
cat > "$MOCK_TRAV_DEPS/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-L" ]; then
  echo "libqwen4.dylib:"
  echo "	@rpath/libqwen4.dylib (compatibility version 0.0.0, current version 0.0.0)"
  echo "	/usr/lib/../../opt/x.dylib (compatibility version 1.0.0, current version 1.0.0)"
  echo "	/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1351.0.0)"
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_TRAV_DEPS/otool"
OUT_P4B="$TMP/out-p4b"
rc=0
out="$(PATH="$MOCK_TRAV_DEPS:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P4B" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P4B/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "forbidden non-system dylib dependency: /usr/lib/../../opt/x.dylib" <<< "$out"; then
  pass "P4b path-traversal /usr/lib/../../opt/x.dylib dependency refused"
else
  fail "P4b path-traversal dependency refusal" "rc=$rc out=$out"
fi

# P5: a library, or one kernel archive in it, for another macOS than min_os is refused.
OUT_P5="$TMP/out-p5"
refuse_macos() {
  local label="$1" stub="$2" message="$3" out rc=0
  out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_$stub.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
    bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P5" darwin-arm64-metal-apple10 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P5/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
     && grep -Fq "$message" <<< "$out"; then
    pass "$label"
  else
    fail "$label" "rc=$rc out=$out"
  fi
}
refuse_macos "P5 library for macOS 26.2 refused" old_minos "minos is '26.2', expected '27.2'"
refuse_macos "P5b one kernel archive for macOS 26.2 refused" mixed_archives "are for macOS ['26.2', '27.2'], expected ['27.2']"
refuse_macos "P5c library without kernel archives refused" no_archive "are for macOS [], expected ['27.2']"

# P5d: a patch version in the archive header is no other macOS version.
OUT_P5D="$TMP/out-p5d"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_patched_archive.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P5D" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -eq 0 ] && grep -Fq "1 embedded kernel archive(s) for macOS 27.2" <<< "$out"; then
  pass "P5d kernel archive for macOS 27.2.1 accepted"
else
  fail "P5d kernel archive for macOS 27.2.1" "rc=$rc out=$out"
fi

# P6: missing LC_CODE_SIGNATURE refused.
MOCK_NO_SIG="$TMP/mock-no-sig"
mkdir -p "$MOCK_NO_SIG"
cat > "$MOCK_NO_SIG/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-l" ]; then
  cat <<'EOF'
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos 27.2
      sdk 27.2
   ntools 1
EOF
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_NO_SIG/otool"
OUT_P6="$TMP/out-p6"
rc=0
out="$(PATH="$MOCK_NO_SIG:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P6" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P6/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "missing LC_CODE_SIGNATURE" <<< "$out"; then
  pass "P6 missing LC_CODE_SIGNATURE refused"
else
  fail "P6 missing LC_CODE_SIGNATURE refusal" "rc=$rc out=$out"
fi

# P7: wrong binary header (ELF) refused.
OUT_P7="$TMP/out-p7"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_elf.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P7" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P7/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "not a Mach-O 64-bit arm64 MH_DYLIB" <<< "$out"; then
  pass "P7 ELF binary masquerading as Mach-O dylib refused"
else
  fail "P7 wrong binary header refusal" "rc=$rc out=$out"
fi

# P8: Engine ABI mismatch in qs_engine_plugin_init_v2 refused at dlopen smoke.
OUT_P8="$TMP/out-p8"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_bad_abi.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P8" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P8/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "Engine.version=1, expected 2" <<< "$out"; then
  pass "P8 qs_engine_plugin_init_v2 ABI mismatch refused at dlopen smoke"
else
  fail "P8 ABI mismatch refusal" "rc=$rc out=$out"
fi

# P9: forbidden absolute LC_RPATH entry fails closed.
MOCK_BAD_RPATH="$TMP/mock-bad-rpath"
mkdir -p "$MOCK_BAD_RPATH"
cat > "$MOCK_BAD_RPATH/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-l" ]; then
  cat <<'EOF'
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos 27.2
      sdk 27.2
   ntools 1
      cmd LC_RPATH
  cmdsize 32
     path /opt/homebrew/lib (offset 12)
      cmd LC_CODE_SIGNATURE
EOF
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_BAD_RPATH/otool"
OUT_P9="$TMP/out-p9"
rc=0
out="$(PATH="$MOCK_BAD_RPATH:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P9" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P9/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "forbidden LC_RPATH entry: /opt/homebrew/lib" <<< "$out"; then
  pass "P9 forbidden absolute LC_RPATH entry refused"
else
  fail "P9 LC_RPATH refusal" "rc=$rc out=$out"
fi

# P9b: `..` in LC_RPATH is refused, as qpk does for a published package.
MOCK_DOTDOT_RPATH="$TMP/mock-dotdot-rpath"
mkdir -p "$MOCK_DOTDOT_RPATH"
cat > "$MOCK_DOTDOT_RPATH/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-l" ]; then
  cat <<'EOF'
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos 27.2
      sdk 27.2
   ntools 1
      cmd LC_RPATH
  cmdsize 32
     path @loader_path/../lib (offset 12)
      cmd LC_CODE_SIGNATURE
EOF
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_DOTDOT_RPATH/otool"
OUT_P9B="$TMP/out-p9b"
rc=0
out="$(PATH="$MOCK_DOTDOT_RPATH:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P9B" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P9B/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "forbidden LC_RPATH entry: @loader_path/../lib" <<< "$out"; then
  pass "P9b LC_RPATH entry with '..' refused"
else
  fail "P9b LC_RPATH '..' refusal" "rc=$rc out=$out"
fi

# P10: bad LC_ID_DYLIB remaining after normalization refused.
MOCK_BAD_ID="$TMP/mock-bad-id"
mkdir -p "$MOCK_BAD_ID"
cat > "$MOCK_BAD_ID/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-D" ]; then
  echo "libqwen4.dylib:"
  echo "/tmp/still-bad/libqwen4.dylib"
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_BAD_ID/otool"
OUT_P10="$TMP/out-p10"
rc=0
out="$(PATH="$MOCK_BAD_ID:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P10" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P10/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "LC_ID_DYLIB is '/tmp/still-bad/libqwen4.dylib', expected '@rpath/libqwen4.dylib'" <<< "$out"; then
  pass "P10 bad LC_ID_DYLIB refused"
else
  fail "P10 bad LC_ID_DYLIB refusal" "rc=$rc out=$out"
fi

# P11: failing codesign --verify --strict refused.
MOCK_BAD_SIGN="$TMP/mock-bad-sign"
mkdir -p "$MOCK_BAD_SIGN"
cat > "$MOCK_BAD_SIGN/codesign" <<'SH'
#!/bin/sh
for arg in "$@"; do
  if [ "$arg" = "--verify" ]; then
    echo "libqwen4.dylib: invalid signature (mock)" >&2
    exit 1
  fi
done
exec /usr/bin/codesign "$@"
SH
chmod 755 "$MOCK_BAD_SIGN/codesign"
OUT_P11="$TMP/out-p11"
rc=0
out="$(PATH="$MOCK_BAD_SIGN:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P11" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P11/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "invalid signature (mock)" <<< "$out"; then
  pass "P11 failing codesign --verify --strict refused"
else
  fail "P11 codesign --verify refusal" "rc=$rc out=$out"
fi

# P12: missing model_abi in AOT build receipt fails closed (no hard-coded ABI fallback).
OUT_P12="$TMP/out-p12"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_missing_model_abi.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P12" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P12/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "missing valid positive integer 'model_abi'" <<< "$out"; then
  pass "P12 missing model_abi in build receipt refused (no hard-coded fallback)"
else
  fail "P12 missing model_abi refusal" "rc=$rc out=$out"
fi

# P13: when build receipt reports model_abi != 3 (e.g. 4), .meta.json carries the reported value.
OUT_P13="$TMP/out-p13"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_model_abi_4.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P13" darwin-arm64-metal-apple10 2>&1)" || rc=$?
meta_p13="$OUT_P13/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz.meta.json"
if [ "$rc" -eq 0 ] && [ -f "$meta_p13" ]; then
  python3 - "$meta_p13" <<'PY'
import json, sys
meta = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
assert meta["abi"] == {"engine_abi": 2, "model_abi": 4}, f"unexpected abi: {meta['abi']}"
PY
  pass "P13 build-reported model_abi=4 propagated to .meta.json (not hard-coded 3)"
else
  fail "P13 model_abi=4 propagation" "rc=$rc out=$out"
fi

# P14: unpinned Metal toolchain receipt fails closed.
OUT_P14="$TMP/out-p14"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_unpinned.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P14" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P14/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "refusing unpinned or missing Metal toolchain admitted_version" <<< "$out"; then
  pass "P14 unpinned Metal toolchain receipt refused"
else
  fail "P14 unpinned toolchain refusal" "rc=$rc out=$out"
fi

# P15: self-referencing LC_LOAD_DYLIB on line 3 of otool -L fails closed (matching binary_inspect.zig).
MOCK_SELF_DEP="$TMP/mock-self-dep"
mkdir -p "$MOCK_SELF_DEP"
cat > "$MOCK_SELF_DEP/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-L" ]; then
  echo "libqwen4.dylib:"
  echo "	@rpath/libqwen4.dylib (compatibility version 0.0.0, current version 0.0.0)"
  echo "	@rpath/libqwen4.dylib (compatibility version 0.0.0, current version 0.0.0)"
  echo "	/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1351.0.0)"
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_SELF_DEP/otool"
OUT_P15="$TMP/out-p15"
rc=0
out="$(PATH="$MOCK_SELF_DEP:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P15" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P15/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "forbidden non-system dylib dependency: @rpath/libqwen4.dylib" <<< "$out"; then
  pass "P15 self-referencing LC_LOAD_DYLIB on line 3+ refused"
else
  fail "P15 self-referencing LC_LOAD_DYLIB refusal" "rc=$rc out=$out"
fi

# P16: a source tree without Metal recipes is refused.
mv "$SANDBOX/recipes/metal" "$SANDBOX/recipes-metal.away"
OUT_P16="$TMP/out-p16"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_ok.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P16" darwin-arm64-metal-apple10 2>&1)" || rc=$?
mv "$SANDBOX/recipes-metal.away" "$SANDBOX/recipes/metal"
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P16/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "no recipes in recipes/metal" <<< "$out"; then
  pass "P16 source tree without Metal recipes refused"
else
  fail "P16 missing recipes refusal" "rc=$rc out=$out"
fi

# P17: the folder of the build is not in the library (#481). The debug entries of these two stubs name their object
# files, in folders with names of different length. The names of local functions stay, for crash reports.
build_debug_stub() {
  local name="$1" folder="$FIXTURES/$2"
  mkdir -p "$folder"
  /usr/bin/cc -g -c -target arm64-apple-macos27.2 -DENGINE_VERSION=2 "-DARCHIVE_1=ARCHIVE(27,2,0)" -DLOCAL_FUNCTION \
    -o "$folder/stub.o" "$FIXTURES/stub.c"
  /usr/bin/cc -dynamiclib -target arm64-apple-macos27.2 -install_name "$ID" -o "$FIXTURES/libqwen4_$name.dylib" "$folder/stub.o"
}
build_debug_stub folder_a a
build_debug_stub folder_b a-folder-with-a-longer-name
OUT_P17="$TMP/out-p17"
rc=0
out=""
for stub in folder_a folder_b; do
  out="$out$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_$stub.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
    bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P17/$stub" darwin-arm64-metal-apple10 2>&1)" || rc=$?
done
P17_A="$OUT_P17/folder_a/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz"
P17_B="$OUT_P17/folder_b/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz"
if cmp -s "$FIXTURES/libqwen4_folder_a.dylib" "$FIXTURES/libqwen4_folder_b.dylib"; then
  fail "P17 build folder" "the two stubs are equal, so this case tests nothing"
elif [ "$rc" -eq 0 ] && cmp "$P17_A" "$P17_B" && mkdir -p "$OUT_P17/x" && tar -xzf "$P17_A" -C "$OUT_P17/x" \
   && names="$(nm -a "$OUT_P17/x/zig-out/lib/libqwen4.dylib")" \
   && grep -Fq " T _qs_engine_plugin_init_v2" <<< "$names" \
   && grep -Fq " t _local_function" <<< "$names" \
   && ! grep -Fq "stub.o" <<< "$names"; then
  pass "P17 builds in two folders give the same archive, and the function names stay"
else
  fail "P17 build folder" "rc=$rc out=$out"
fi

# P18: a library that still holds the path of the build folder is refused.
build_stub leaked_path 27.2 "$ID" -DENGINE_VERSION=2 "-DARCHIVE_1=ARCHIVE(27,2,0)" "-DBUILD_PATH=\"$(cd "$SANDBOX" && pwd -P)/src/root.zig\""
OUT_P18="$TMP/out-p18"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libqwen4_leaked_path.dylib" FAKE_ZIG_AOT_JSON="$FIXTURES/aot_ok.json" \
  bash "$SANDBOX/scripts/package-qwen4.sh" --out-dir "$OUT_P18" darwin-arm64-metal-apple10 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_P18/qwen4-${VERSION}-darwin-arm64-metal-apple10.tar.gz" ] \
   && grep -Fq "the library holds the path of the build folder" <<< "$out"; then
  pass "P18 library with the path of the build folder refused"
else
  fail "P18 path of the build folder" "rc=$rc out=$out"
fi

echo "package-qwen4 tests: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
