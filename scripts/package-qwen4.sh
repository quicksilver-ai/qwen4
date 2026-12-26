#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Build and verify a ready-built `qwen4` archive + `.meta.json` build receipt
# conforming to the locked `#1641` release contract.
#
# Usage:
#   scripts/package-qwen4.sh [--out-dir <dir>] [--target-triple <zig-triple>] [darwin-arm64-metal-apple10]
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

zig="${ZIG:-zig}"
out_dir="$repo_root/zig-out/packages"
target="darwin-arm64-metal-apple10"
target_set=0
triple_override=""

usage() {
  echo "usage: scripts/package-qwen4.sh [--out-dir <dir>] [--target-triple <zig-triple>] [darwin-arm64-metal-apple10]" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      [[ $# -ge 2 && -n "$2" ]] || usage
      out_dir="$2"
      shift 2
      ;;
    --target-triple)
      [[ $# -ge 2 && -n "$2" ]] || usage
      triple_override="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    -*)
      echo "package-qwen4: unknown option: $1" >&2
      usage
      ;;
    *)
      [[ "$target_set" -eq 0 ]] || usage
      target="$1"
      target_set=1
      shift
      ;;
  esac
done

case "$target" in
  darwin-arm64-metal-apple10)
    if [[ "$(uname -s)-$(uname -m)" != "Darwin-arm64" ]]; then
      echo "package-qwen4: darwin-arm64-metal-apple10 requires a Darwin-arm64 host (got $(uname -s)-$(uname -m))" >&2
      exit 2
    fi
    macos_min="26.2"
    triple="${triple_override:-aarch64-macos.${macos_min}}"
    ;;
  *)
    echo "package-qwen4: unsupported target '$target' (expected darwin-arm64-metal-apple10)" >&2
    exit 2
    ;;
esac

manifest_path="quickpack.yaml"
[[ -f "$manifest_path" ]] || { echo "package-qwen4: missing $manifest_path" >&2; exit 1; }
version="$(awk '/^  version: / {print $2; exit}' "$manifest_path")"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "package-qwen4: invalid version '$version' in $manifest_path" >&2
  exit 1
}

# Read canonical ABI versions (Engine ABI v2 / Model ABI v3) from the repo's ABI contract.
engine_abi="2"
model_abi="3"
if [[ -f tests/vtable_abi_test.zig ]]; then
  parsed_engine_abi="$(awk '/QS_ENGINE_ABI_VERSION|engine_abi_version.*==/ { for (i=1;i<=NF;i++) if ($i ~ /^[0-9]+$/) { print $i; exit } }' tests/vtable_abi_test.zig || true)"
  if [[ "$parsed_engine_abi" =~ ^[0-9]+$ ]]; then
    engine_abi="$parsed_engine_abi"
  fi
fi

for req_file in LICENSE NOTICE THIRD-PARTY-MLX.txt; do
  [[ -f "$req_file" ]] || { echo "package-qwen4: missing required license/notice file: $req_file" >&2; exit 1; }
done

mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
stage="$(mktemp -d "$out_dir/.build-qwen4.XXXXXX")"
trap 'rm -rf "$stage"' EXIT

build_out="$stage/build-out"
"$zig" build install aot-identity \
  -Doptimize=ReleaseFast \
  -Dprecompile-metal=true \
  "-Dtarget=$triple" \
  --prefix "$build_out"

built_dylib="$build_out/lib/libqwen4.dylib"
[[ -f "$built_dylib" ]] || {
  echo "package-qwen4: build did not produce $built_dylib" >&2
  exit 1
}

aot_identity_json="$build_out/share/qwen4/aot-identity.json"
[[ -f "$aot_identity_json" ]] || {
  echo "package-qwen4: build did not produce $aot_identity_json" >&2
  exit 1
}

# Fail closed if build-time Metal AOT precompilation was disabled or produced 0 units (rt_jit == 0 gate).
python3 - "$aot_identity_json" <<'PY'
import json, sys
doc = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
if doc.get("enabled") is not True or int(doc.get("unit_count", 0)) <= 0:
    print(f"package-qwen4: AOT Metal precompilation must be enabled with unit_count > 0 (got enabled={doc.get('enabled')}, unit_count={doc.get('unit_count')})", file=sys.stderr)
    sys.exit(1)
archives = doc.get("archives")
if not isinstance(archives, list) or len(archives) == 0:
    print("package-qwen4: AOT identity receipt missing compiled metallib archives", file=sys.stderr)
    sys.exit(1)
print(f"qwen4: AOT Metal receipt verified (units={doc['unit_count']}, archives={len(archives)}, compiler={doc.get('compiler_version', 'unknown')})")
PY

pkg_root="$stage/pkg"
mkdir -p "$pkg_root/zig-out/lib"
cp "$manifest_path" "$pkg_root/quickpack.yaml"
cp LICENSE "$pkg_root/LICENSE"
cp NOTICE "$pkg_root/NOTICE"
cp THIRD-PARTY-MLX.txt "$pkg_root/THIRD-PARTY-MLX.txt"
cp "$built_dylib" "$pkg_root/zig-out/lib/libqwen4.dylib"
chmod 0644 "$pkg_root/quickpack.yaml" "$pkg_root/LICENSE" "$pkg_root/NOTICE" "$pkg_root/THIRD-PARTY-MLX.txt"
chmod 0755 "$pkg_root/zig-out/lib/libqwen4.dylib"

staged_dylib="$pkg_root/zig-out/lib/libqwen4.dylib"
expected_id="@rpath/libqwen4.dylib"

# 1. Verify Mach-O 64-bit arm64 MH_DYLIB header (magic=cffaedfe, cputype=0c000001, filetype=06000000).
verify_macho_arm64_dylib_header() {
  local bin="$1" raw=""
  raw="$(od -An -tx1 -N 20 -- "$bin")"
  raw="${raw//$'\n'/ }"
  local -a b=()
  read -r -a b <<< "$raw"
  if [[ "${#b[@]}" -lt 20 ]]; then
    echo "package-qwen4: $bin is too small for a Mach-O dylib (${#b[@]} bytes)" >&2
    return 1
  fi
  if [[ "${b[0]}${b[1]}${b[2]}${b[3]}" != "cffaedfe" ]] ||
     [[ "${b[4]}${b[5]}${b[6]}${b[7]}" != "0c000001" ]] ||
     [[ "${b[12]}${b[13]}${b[14]}${b[15]}" != "06000000" ]]; then
    echo "package-qwen4: $bin is not a Mach-O 64-bit arm64 MH_DYLIB (bytes: ${b[*]})" >&2
    return 1
  fi
  echo "qwen4: Mach-O 64-bit arm64 MH_DYLIB"
}

verify_macho_arm64_dylib_header "$staged_dylib"

# 2. Normalize LC_ID_DYLIB to @rpath/libqwen4.dylib and ensure valid ad-hoc signature (D1).
current_id="$(otool -D "$staged_dylib" | sed -n '2p' | awk '{print $1}')"
if [[ "$current_id" != "$expected_id" ]]; then
  install_name_tool -id "$expected_id" "$staged_dylib"
  codesign --force --sign - "$staged_dylib"
fi

# 3. Verify LC_ID_DYLIB, system-only otool -L dependencies, minos <= 26.2, and LC_CODE_SIGNATURE.
actual_id="$(otool -D "$staged_dylib" | sed -n '2p' | awk '{print $1}')"
if [[ "$actual_id" != "$expected_id" ]]; then
  echo "package-qwen4: LC_ID_DYLIB is '${actual_id:-missing}', expected '$expected_id'" >&2
  exit 1
fi
echo "qwen4: LC_ID_DYLIB $actual_id"

bad_deps=0
while IFS= read -r dep_line; do
  dep="${dep_line%% (*}"
  dep="$(printf '%s' "$dep" | awk '{$1=$1; print}')"
  [[ -z "$dep" ]] && continue
  if [[ "$dep" == "$expected_id" ]]; then
    continue
  fi
  case "$dep" in
    /usr/lib/*|/System/Library/Frameworks/*) ;;
    *)
      echo "package-qwen4: forbidden non-system dylib dependency: $dep" >&2
      bad_deps=1
      ;;
  esac
done < <(otool -L "$staged_dylib" | tail -n +2)
[[ "$bad_deps" -eq 0 ]] || exit 1
echo "qwen4: otool -L clean (system libs/frameworks only)"

otool_l_out="$(otool -l "$staged_dylib")"
minos="$(awk '/cmd LC_BUILD_VERSION/,/ntools/ { if ($1 == "minos") { print $2; exit } }' <<< "$otool_l_out")"
if [[ -z "$minos" ]] || [[ ! "$minos" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]]; then
  echo "package-qwen4: invalid or missing LC_BUILD_VERSION minos '${minos:-missing}'" >&2
  exit 1
fi
python3 - "$minos" "$macos_min" <<'PY'
import sys
def parse_ver(s: str) -> tuple[int, ...]:
    parts = [int(p) for p in s.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)
got = parse_ver(sys.argv[1])
want = parse_ver(sys.argv[2])
if got > want:
    print(f"package-qwen4: LC_BUILD_VERSION minos is '{sys.argv[1]}', exceeds min_os '{sys.argv[2]}'", file=sys.stderr)
    sys.exit(1)
PY
echo "qwen4: minos $minos (<= $macos_min)"

if ! grep -Fq "cmd LC_CODE_SIGNATURE" <<< "$otool_l_out"; then
  echo "package-qwen4: missing LC_CODE_SIGNATURE load command" >&2
  exit 1
fi
bad_rpaths=0
while IFS= read -r rpath_val; do
  [[ -z "$rpath_val" ]] && continue
  case "$rpath_val" in
    *".."*)
      echo "package-qwen4: forbidden LC_RPATH entry: $rpath_val" >&2
      bad_rpaths=1
      ;;
    @loader_path|@loader_path/*|@executable_path|@executable_path/*) ;;
    *)
      echo "package-qwen4: forbidden LC_RPATH entry: $rpath_val" >&2
      bad_rpaths=1
      ;;
  esac
done < <(awk '/cmd LC_RPATH/,/path / { if ($1 == "path") print $2 }' <<< "$otool_l_out")
[[ "$bad_rpaths" -eq 0 ]] || exit 1
codesign --verify --strict "$staged_dylib"
echo "qwen4: LC_CODE_SIGNATURE verified (ad-hoc D1)"

# 4. Pack deterministic flat-root tarball (`qwen4-<ver>-darwin-arm64-metal-apple10.tar.gz`).
archive="qwen4-${version}-${target}.tar.gz"
python3 - "$pkg_root" "$stage/$archive" <<'PY'
import gzip, os, sys, tarfile

pkg_root = sys.argv[1]
out_path = sys.argv[2]

entries = []
for dirpath, dirnames, filenames in os.walk(pkg_root):
    dirnames.sort()
    filenames.sort()
    for fname in filenames:
        full = os.path.join(dirpath, fname)
        if os.path.islink(full) or not os.path.isfile(full):
            print(f"package-qwen4: refusing non-regular staged file: {full}", file=sys.stderr)
            sys.exit(1)
        rel = os.path.relpath(full, pkg_root).replace(os.sep, "/")
        entries.append((rel, full))

entries.sort(key=lambda x: x[0])

with open(out_path, "wb") as raw_f:
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
        with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            for rel, full in entries:
                ti = tarfile.TarInfo(name=rel)
                st = os.stat(full)
                ti.size = st.st_size
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                ti.mode = 0o755 if rel.endswith(".dylib") else 0o644
                with open(full, "rb") as src:
                    tf.addfile(ti, src)
PY

# 5. Extract and verify byte-exact round-trip + zero extra files/symlinks.
extracted="$stage/extracted"
mkdir -p "$extracted"
tar -xzf "$stage/$archive" -C "$extracted"
for rel in LICENSE NOTICE THIRD-PARTY-MLX.txt quickpack.yaml zig-out/lib/libqwen4.dylib; do
  [[ -f "$extracted/$rel" && ! -L "$extracted/$rel" ]] || {
    echo "package-qwen4: extracted archive missing regular file: $rel" >&2
    exit 1
  }
  cmp "$pkg_root/$rel" "$extracted/$rel"
done

# 6. Zero-Zig, zero-Xcode dlopen + qs_engine_plugin_init_v2 smoke test.
# Resolve the real Python binary so macOS's `/usr/bin/python3` xcrun shim is bypassed
# when `DEVELOPER_DIR=/nonexistent` is enforced.
real_python="$(python3 -c 'import os, sys; print(os.path.realpath(sys.executable))')"
empty_home="$stage/empty-home"
mkdir -p "$empty_home"
env -i \
  PATH=/usr/bin:/bin \
  HOME="$empty_home" \
  DEVELOPER_DIR=/nonexistent \
  "$real_python" - "$extracted/zig-out/lib/libqwen4.dylib" "$engine_abi" <<'PY'
import ctypes, struct, sys

dylib_path = sys.argv[1]
want_engine_abi = int(sys.argv[2])

lib = ctypes.CDLL(dylib_path)
init_fn = lib.qs_engine_plugin_init_v2
init_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
init_fn.restype = ctypes.c_int

# Small-cap refusal check.
small_buf = ctypes.create_string_buffer(8)
written = ctypes.c_uint32(0)
rc_small = init_fn(small_buf, 8, ctypes.byref(written))
if rc_small == 0:
    print("package-qwen4: qs_engine_plugin_init_v2 unexpectedly accepted 8-byte buffer", file=sys.stderr)
    sys.exit(1)

# Normal copy-out check (`Engine`: field 0 = size u32, field 1 = version u32).
eng_buf = ctypes.create_string_buffer(4096)
written = ctypes.c_uint32(0)
rc = init_fn(eng_buf, 4096, ctypes.byref(written))
if rc != 0:
    print(f"package-qwen4: qs_engine_plugin_init_v2 failed with rc={rc}", file=sys.stderr)
    sys.exit(1)
if written.value < 8 or written.value > 4096:
    print(f"package-qwen4: invalid Engine written size {written.value}", file=sys.stderr)
    sys.exit(1)
size_val, ver_val = struct.unpack_from("<II", eng_buf.raw, 0)
if size_val != written.value:
    print(f"package-qwen4: Engine.size={size_val} != written={written.value}", file=sys.stderr)
    sys.exit(1)
if ver_val != want_engine_abi:
    print(f"package-qwen4: Engine.version={ver_val}, expected {want_engine_abi}", file=sys.stderr)
    sys.exit(1)
print(f"qwen4: zero-Zig/zero-Xcode dlopen smoke PASS (engine_abi={ver_val}, table_bytes={written.value})")
PY

# 7. Emit canonical .meta.json build receipt and .sha256 checksum sidecar.
zig_ver="$("$zig" version 2>/dev/null || echo "unknown")"

python3 - \
  "$stage/$archive" \
  "$extracted/zig-out/lib/libqwen4.dylib" \
  "$aot_identity_json" \
  "$stage/${archive}.meta.json" \
  "$archive" \
  "$macos_min" \
  "$engine_abi" \
  "$model_abi" \
  "$zig_ver" \
  "$triple" <<'PY'
import hashlib, json, sys

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

(
    archive_path,
    dylib_path,
    aot_id_path,
    meta_path,
    archive_name,
    min_os,
    engine_abi,
    model_abi,
    zig_ver,
    triple,
) = sys.argv[1:11]

archive_sha = sha256_file(archive_path)
dylib_sha = sha256_file(dylib_path)
aot_id = json.loads(open(aot_id_path, "r", encoding="utf-8").read())

toolchain = {
    "zig": zig_ver,
    "target": triple,
    "aot_unit_count": int(aot_id["unit_count"]),
    "aot_archives": aot_id["archives"],
}
for k in (
    "admitted_version",
    "compiler_version",
    "sdk_version",
    "sdk_build_version",
    "metal_bin_sha256",
    "metallib_bin_sha256",
):
    if k in aot_id and aot_id[k]:
        toolchain[k] = aot_id[k]

meta = {
    "name": archive_name,
    "sha256": archive_sha,
    "os": "macos",
    "arch": "arm64",
    "min_os": min_os,
    "backend": "metal",
    "gpu_families": ["apple10"],
    "min_metal": "4.0",
    "required_features": ["metal4", "nax_bf16", "nax_int8"],
    "abi": {
        "engine_abi": int(engine_abi),
        "model_abi": int(model_abi),
    },
    "binaries": [
        {
            "path": "zig-out/lib/libqwen4.dylib",
            "sha256": dylib_sha,
        }
    ],
    "toolchain": toolchain,
}

with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PY

(
  cd "$stage"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$archive" > "${archive}.sha256"
  else
    shasum -a 256 "$archive" > "${archive}.sha256"
  fi
)

mv "$stage/$archive" "$out_dir/$archive"
mv "$stage/${archive}.sha256" "$out_dir/${archive}.sha256"
mv "$stage/${archive}.meta.json" "$out_dir/${archive}.meta.json"
echo "qwen4: wrote $out_dir/$archive (+ .sha256, .meta.json)"
