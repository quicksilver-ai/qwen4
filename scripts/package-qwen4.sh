#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Build and verify a ready-built `qwen4` archive + `.meta.json` build receipt
# conforming to the locked `#1641` release contract.
#
# Usage:
#   scripts/package-qwen4.sh [--out-dir <dir>] [--target-triple <zig-triple>] [darwin-arm64-metal-apple10|linux-x86_64-rdna4-gfx1151-gfx1201]
#   scripts/package-qwen4.sh --list-files [target]    print the paths in the archive and build nothing
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

zig="${ZIG:-zig}"
out_dir="$repo_root/zig-out/packages"
target="darwin-arm64-metal-apple10"
target_set=0
triple_override=""
list_files=0

usage() {
  echo "usage: scripts/package-qwen4.sh [--list-files] [--out-dir <dir>] [--target-triple <zig-triple>] [darwin-arm64-metal-apple10|linux-x86_64-rdna4-gfx1151-gfx1201]" >&2
  exit 2
}

has_dotdot_segment() {
  case "$1" in
    ".."|"../"*|*"/.."|*"/../"*) return 0 ;;
    *) return 1 ;;
  esac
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
    --list-files)
      list_files=1
      shift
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

target_kind=""
case "$target" in
  darwin-arm64-metal-apple10)
    if [[ "$list_files" -eq 0 && "$(uname -s)-$(uname -m)" != "Darwin-arm64" ]]; then
      echo "package-qwen4: darwin-arm64-metal-apple10 requires a Darwin-arm64 host (got $(uname -s)-$(uname -m))" >&2
      exit 2
    fi
    target_kind="metal"
    macos_min="27.2"
    cpu=""
    triple="${triple_override:-aarch64-macos.${macos_min}}"
    ;;
  linux-x86_64-rdna4-gfx1151-gfx1201)
    if [[ "$list_files" -eq 0 && "$(uname -s)-$(uname -m)" != "Linux-x86_64" ]]; then
      echo "package-qwen4: linux-x86_64-rdna4-gfx1151-gfx1201 requires a Linux-x86_64 host (got $(uname -s)-$(uname -m))" >&2
      exit 2
    fi
    target_kind="rdna4"
    macos_min=""
    # The oldest glibc that loads the library. Ubuntu 20.04 and Debian 11 have this version.
    glibc_min="2.31"
    triple="${triple_override:-x86_64-linux-gnu.${glibc_min}}"
    # AVX2, FMA, F16C, BMI: Intel Haswell, AMD Zen, or newer. Without it, Zig builds for SSE2 only.
    # With this name, build.zig adds src/cpu_gate.zig, which refuses an older processor.
    cpu="x86_64_v3"
    ;;
  *)
    echo "package-qwen4: unsupported target '$target' (expected darwin-arm64-metal-apple10 or linux-x86_64-rdna4-gfx1151-gfx1201)" >&2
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

# Read declared `entrypoints.<target_kind>.library` from `quickpack.yaml` and expand `{ext}`.
lib_template="$(awk -v ep="$target_kind" '
  /^entrypoints:/ { in_ep=1; next }
  in_ep && /^[^[:space:]]/ { in_ep=0 }
  in_ep && $0 ~ ("^  " ep ":") { in_tgt=1; next }
  in_tgt && /^  [^[:space:]]/ { in_tgt=0 }
  in_tgt && /^    library:/ { print $2; exit }
' "$manifest_path")"
[[ -n "$lib_template" ]] || {
  echo "package-qwen4: missing entrypoints.${target_kind}.library in $manifest_path" >&2
  exit 1
}
if [[ "$target_kind" == "metal" ]]; then
  lib_ext=".dylib"
else
  lib_ext=".so"
fi
lib_rel="${lib_template//\{ext\}/${lib_ext}}"
if [[ "$lib_rel" == /* ]] || has_dotdot_segment "$lib_rel" || [[ "$lib_rel" != *"${lib_ext}" ]]; then
  echo "package-qwen4: invalid expanded library path '$lib_rel' from $manifest_path" >&2
  exit 1
fi
lib_basename="$(basename "$lib_rel")"
expected_id="@rpath/${lib_basename}"

# The files of the archive, besides the library: copies from this repository, and the notices of the
# linked packages, which the build installs into share/qwen4. qsrv reads recipes/ and
# chat_template.jinja of an installed package by their names, and starts without them if they are missing.
[[ -f recipes/metal/default.yaml ]] || { echo "package-qwen4: no recipes in recipes/metal" >&2; exit 1; }
if [[ "$target_kind" == "rdna4" ]]; then
  [[ -f recipes/rdna4/default.yaml ]] || { echo "package-qwen4: no recipes in recipes/rdna4" >&2; exit 1; }
fi
shopt -s nullglob
repo_files=(LICENSE NOTICE THIRD-PARTY-MLX.txt THIRD-PARTY-PLASM.txt "$manifest_path" chat_template.jinja recipes/*/*.yaml recipes/*/*.yml)
shopt -u nullglob
linked_files=(LICENSE-MIT THIRD-PARTY-TURBONAX-NOTICE.txt)
archive_files="$(printf '%s\n' "${repo_files[@]}" "${linked_files[@]}" "$lib_rel" | LC_ALL=C sort)"
if [[ "$list_files" -eq 1 ]]; then
  printf '%s\n' "$archive_files"
  exit 0
fi

for req_file in "${repo_files[@]}"; do
  [[ -f "$req_file" ]] || { echo "package-qwen4: missing required file: $req_file" >&2; exit 1; }
done
if ! grep -Fq "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" LICENSE; then
  echo "package-qwen4: LICENSE must contain the full Apache-2.0 text (not a short header)" >&2
  exit 1
fi
if [[ "$target_kind" == "rdna4" ]]; then
  if ! grep -Fq "Advanced Micro Devices, Inc." THIRD-PARTY-PLASM.txt || \
     ! grep -Fq "Plasm Contributors" THIRD-PARTY-PLASM.txt || \
     ! grep -Fq "Permission is hereby granted, free of charge" THIRD-PARTY-PLASM.txt; then
    echo "package-qwen4: THIRD-PARTY-PLASM.txt must contain AMD/Plasm MIT copyright lines and license text" >&2
    exit 1
  fi
fi

zig_ver="$("$zig" version)"
[[ -n "$zig_ver" ]] || {
  echo "package-qwen4: '$zig version' returned empty output" >&2
  exit 1
}

mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
stage="$(mktemp -d "$out_dir/.build-qwen4.XXXXXX")"
trap 'rm -rf "$stage"' EXIT

build_out="$stage/build-out"
if [[ "$target_kind" == "metal" ]]; then
  "$zig" build install aot-identity \
    -Doptimize=ReleaseFast \
    -Dprecompile-metal=true \
    -Dprecompile-rdna=false \
    "-Dtarget=$triple" \
    --prefix "$build_out"
  aot_identity_json="$build_out/share/qwen4/aot-identity.json"
else
  "$zig" build install rdna-aot-identity \
    -Doptimize=ReleaseFast \
    -Dprecompile-metal=false \
    -Dprecompile-rdna=true \
    "-Dtarget=$triple" \
    "-Dcpu=$cpu" \
    --prefix "$build_out"
  aot_identity_json="$build_out/share/qwen4/rdna-aot-identity.json"
fi

built_dylib="$build_out/lib/${lib_basename}"
[[ -f "$built_dylib" ]] || {
  echo "package-qwen4: build did not produce $built_dylib" >&2
  exit 1
}

[[ -f "$aot_identity_json" ]] || {
  echo "package-qwen4: build did not produce $aot_identity_json" >&2
  exit 1
}
for linked_notice in "${linked_files[@]}"; do
  [[ -s "$build_out/share/qwen4/$linked_notice" ]] || {
    echo "package-qwen4: build did not install linked third-party notice $build_out/share/qwen4/$linked_notice" >&2
    exit 1
  }
done

# Fail closed if build-time AOT precompilation was disabled, produced 0 bundles/units (rt_jit == 0 gate),
# or did not report the compiled engine_abi / model_abi / engine_struct_size.
if [[ "$target_kind" == "metal" ]]; then
  abi_triple="$(python3 - "$aot_identity_json" <<'PY'
import json, sys
doc = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
if doc.get("enabled") is not True or int(doc.get("unit_count", 0)) <= 0:
    print(f"package-qwen4: AOT Metal precompilation must be enabled with unit_count > 0 (got enabled={doc.get('enabled')}, unit_count={doc.get('unit_count')})", file=sys.stderr)
    sys.exit(1)
admitted = doc.get("admitted_version")
if not isinstance(admitted, str) or not admitted.strip() or admitted.strip() == "unpinned":
    print(f"package-qwen4: refusing unpinned or missing Metal toolchain admitted_version (got {admitted!r})", file=sys.stderr)
    sys.exit(1)
archives = doc.get("archives")
if not isinstance(archives, list) or len(archives) == 0:
    print("package-qwen4: AOT identity receipt missing compiled metallib archives", file=sys.stderr)
    sys.exit(1)
vals = []
for key in ("engine_abi", "model_abi", "engine_struct_size"):
    v = doc.get(key)
    if type(v) is not int or v <= 0:
        print(f"package-qwen4: AOT identity receipt missing valid positive integer '{key}' (got {v!r})", file=sys.stderr)
        sys.exit(1)
    vals.append(v)
print(f"qwen4: AOT Metal receipt verified (units={doc['unit_count']}, archives={len(archives)}, compiler={doc.get('compiler_version', 'unknown')}, engine_abi={vals[0]}, model_abi={vals[1]}, engine_struct_size={vals[2]})", file=sys.stderr)
print(f"{vals[0]} {vals[1]} {vals[2]}")
PY
  )"
else
  abi_triple="$(python3 - "$aot_identity_json" <<'PY'
import json, sys
doc = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
if doc.get("enabled") is not True:
    print(f"package-qwen4: AOT RDNA HSACO precompilation must be enabled (got enabled={doc.get('enabled')})", file=sys.stderr)
    sys.exit(1)
bundles = doc.get("bundles")
if not isinstance(bundles, list) or len(bundles) < 2:
    print(f"package-qwen4: AOT RDNA receipt missing gfx1151/gfx1201 bundles (got {bundles!r})", file=sys.stderr)
    sys.exit(1)
chips = {b.get("chip") for b in bundles if isinstance(b, dict)}
if chips != {"gfx1151", "gfx1201"}:
    print(f"package-qwen4: AOT RDNA receipt chips={sorted(chips)}, expected ['gfx1151', 'gfx1201']", file=sys.stderr)
    sys.exit(1)
for b in bundles:
    if type(b.get("bytes")) is not int or b["bytes"] <= 0:
        print(f"package-qwen4: AOT RDNA bundle {b.get('chip')} has invalid byte count {b.get('bytes')!r}", file=sys.stderr)
        sys.exit(1)
    sha = b.get("sha256", "")
    if not isinstance(sha, str) or len(sha) != 64:
        print(f"package-qwen4: AOT RDNA bundle {b.get('chip')} has invalid sha256 {sha!r}", file=sys.stderr)
        sys.exit(1)
vals = []
for key in ("engine_abi", "model_abi", "engine_struct_size"):
    v = doc.get(key)
    if type(v) is not int or v <= 0:
        print(f"package-qwen4: AOT RDNA receipt missing valid positive integer '{key}' (got {v!r})", file=sys.stderr)
        sys.exit(1)
    vals.append(v)
print(f"qwen4: AOT RDNA receipt verified (chips={sorted(chips)}, engine_abi={vals[0]}, model_abi={vals[1]}, engine_struct_size={vals[2]})", file=sys.stderr)
print(f"{vals[0]} {vals[1]} {vals[2]}")
PY
  )"
fi
read -r engine_abi model_abi engine_struct_size <<< "$abi_triple"
if [[ ! "$engine_abi" =~ ^[0-9]+$ ]] || [[ ! "$model_abi" =~ ^[0-9]+$ ]] || [[ ! "$engine_struct_size" =~ ^[0-9]+$ ]]; then
  echo "package-qwen4: failed to parse engine_abi/model_abi/engine_struct_size from $aot_identity_json" >&2
  exit 1
fi

pkg_root="$stage/pkg"
staged_dylib="$pkg_root/$lib_rel"
mkdir -p "$(dirname "$staged_dylib")"
stage_file() {
  mkdir -p "$(dirname "$pkg_root/$2")"
  cp "$1" "$pkg_root/$2"
  chmod 0644 "$pkg_root/$2"
}
for f in "${repo_files[@]}"; do stage_file "$f" "$f"; done
for f in "${linked_files[@]}"; do stage_file "$build_out/share/qwen4/$f" "$f"; done
cp "$built_dylib" "$staged_dylib"
chmod 0755 "$staged_dylib"

if [[ "$target_kind" == "metal" ]]; then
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

  # 2. Normalize LC_ID_DYLIB to @rpath/<lib>.dylib, take the build folder out of the library, and sign it ad hoc (D1).
  #    The debug entries of the symbol table name the object files of the build (#481). Exported and local function
  #    names stay. The linker made the UUID from those entries too, so it is made again from what is left.
  current_id="$(otool -D "$staged_dylib" | sed -n '2p' | awk '{print $1}')"
  if [[ "$current_id" != "$expected_id" ]]; then
    install_name_tool -id "$expected_id" "$staged_dylib"
  fi
  strip -S "$staged_dylib"
  python3 - "$staged_dylib" <<'PY'
import hashlib, struct, sys

LC_UUID, LC_CODE_SIGNATURE = 0x1B, 0x1D
with open(sys.argv[1], "r+b") as f:
    data = bytearray(f.read())
    uuid_at, end, pos = None, len(data), 32
    for _ in range(struct.unpack_from("<I", data, 16)[0]):
        cmd, size = struct.unpack_from("<II", data, pos)
        if cmd == LC_UUID:
            uuid_at = pos + 8
        elif cmd == LC_CODE_SIGNATURE:
            end = struct.unpack_from("<I", data, pos + 8)[0]  # the old signature depends on the old UUID
        pos += size
    if uuid_at is None:
        print("package-qwen4: missing LC_UUID load command", file=sys.stderr)
        sys.exit(1)
    data[uuid_at:uuid_at + 16] = bytes(16)
    new = bytearray(hashlib.sha256(data[:end]).digest()[:16])
    new[6] = new[6] & 0x0F | 0x50  # the version and variant bits of a UUID made from a hash
    new[8] = new[8] & 0x3F | 0x80
    f.seek(uuid_at)
    f.write(new)
PY
  codesign --force --sign - "$staged_dylib"

  # 3. Verify LC_ID_DYLIB, system-only otool -L (no `..`), minos and kernel archives at macos_min, LC_RPATH,
  #    LC_CODE_SIGNATURE.
  actual_id="$(otool -D "$staged_dylib" | sed -n '2p' | awk '{print $1}')"
  if [[ "$actual_id" != "$expected_id" ]] || has_dotdot_segment "$actual_id"; then
    echo "package-qwen4: LC_ID_DYLIB is '${actual_id:-missing}', expected '$expected_id'" >&2
    exit 1
  fi
  echo "qwen4: LC_ID_DYLIB $actual_id"

  # Skip only line 1 (archive header) and line 2 (LC_ID_DYLIB) of `otool -L` so any self-referencing
  # LC_LOAD_DYLIB on line 3+ fails closed, matching quickpack binary_inspect.zig.
  bad_deps=0
  while IFS= read -r dep_line; do
    dep="${dep_line%% (*}"
    dep="$(awk '{$1=$1; print}' <<< "$dep")"
    [[ -z "$dep" ]] && continue
    if has_dotdot_segment "$dep"; then
      echo "package-qwen4: forbidden non-system dylib dependency: $dep" >&2
      bad_deps=1
      continue
    fi
    case "$dep" in
      /usr/lib/*|/System/Library/Frameworks/*) ;;
      *)
        echo "package-qwen4: forbidden non-system dylib dependency: $dep" >&2
        bad_deps=1
        ;;
    esac
  done < <(otool -L "$staged_dylib" | tail -n +3)
  [[ "$bad_deps" -eq 0 ]] || exit 1
  echo "qwen4: otool -L clean (system libs/frameworks only)"

  otool_l_out="$(otool -l "$staged_dylib")"
  minos="$(awk '/cmd LC_BUILD_VERSION/,/ntools/ { if ($1 == "minos") { print $2; exit } }' <<< "$otool_l_out")"
  if [[ "$minos" != "$macos_min" ]]; then
    echo "package-qwen4: LC_BUILD_VERSION minos is '${minos:-missing}', expected '$macos_min'" >&2
    exit 1
  fi
  echo "qwen4: minos $minos"

  # An older macOS cannot load the Metal kernel archives in the library, so min_os must be their macOS version.
  # Temporary: quicksilver's metal_cli owns this header check. Remove this reader once the build uses it.
  python3 - "$staged_dylib" "$macos_min" "$repo_root" "$(pwd -P)" <<'PY'
import os, struct, sys

data, want = open(sys.argv[1], "rb").read(), sys.argv[2]
if any(os.fsencode(folder) in data for folder in sys.argv[3:]):
    print("package-qwen4: the library holds the path of the build folder", file=sys.stderr)
    sys.exit(1)
found = []
pos = data.find(b"MTLB")
while pos >= 0:
    if pos + 88 <= len(data):
        platform = data[pos + 11] & 0x7f
        major, minor, _patch, size, function_list_offset = struct.unpack_from("<HBBQQ", data, pos + 12)
        # A real header, not the four letters in other data: macOS, function list right behind the header.
        if platform == 1 and function_list_offset == 88 <= size <= len(data) - pos:
            found.append(f"{major}.{minor}")
    pos = data.find(b"MTLB", pos + 4)
if set(found) != {want}:
    print(f"package-qwen4: the embedded kernel archives are for macOS {sorted(set(found))}, expected ['{want}']", file=sys.stderr)
    sys.exit(1)
print(f"qwen4: {len(found)} embedded kernel archive(s) for macOS {want}")
PY

  bad_rpaths=0
  while IFS= read -r rpath_val; do
    [[ -z "$rpath_val" ]] && continue
    if has_dotdot_segment "$rpath_val"; then
      echo "package-qwen4: forbidden LC_RPATH entry: $rpath_val" >&2
      bad_rpaths=1
      continue
    fi
    case "$rpath_val" in
      @loader_path|@loader_path/*|@executable_path|@executable_path/*) ;;
      *)
        echo "package-qwen4: forbidden LC_RPATH entry: $rpath_val" >&2
        bad_rpaths=1
        ;;
    esac
  done < <(awk '/cmd LC_RPATH/,/path / { if ($1 == "path") print $2 }' <<< "$otool_l_out")
  [[ "$bad_rpaths" -eq 0 ]] || exit 1

  if ! grep -Fq "cmd LC_CODE_SIGNATURE" <<< "$otool_l_out"; then
    echo "package-qwen4: missing LC_CODE_SIGNATURE load command" >&2
    exit 1
  fi
  codesign --verify --strict "$staged_dylib"
  echo "qwen4: LC_CODE_SIGNATURE verified (ad-hoc D1)"
else
  # Linux x86_64 ELF64 ET_DYN hygiene (matching quickpack binary_inspect.zig):
  # - ELF64 little-endian EM_X86_64 (62) ET_DYN (3) with zero PT_INTERP
  # - PT_DYNAMIC DT_NEEDED restricted to standard Linux system libs
  # - zero forbidden DT_RPATH / DT_RUNPATH entries (only $ORIGIN or none)
  # - no symbol version newer than glibc_min
  # - embedded AMDGPU COv6 HSACO ELF64 archives present inside libqwen4.so
  python3 - "$staged_dylib" "$glibc_min" <<'PY'
import re, struct, sys

data = open(sys.argv[1], "rb").read()
if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
    print(f"package-qwen4: {sys.argv[1]} is not an ELF64 little-endian binary", file=sys.stderr)
    sys.exit(1)
e_type, e_machine = struct.unpack_from("<HH", data, 16)
if e_type != 3 or e_machine != 62:
    print(f"package-qwen4: {sys.argv[1]} has e_type={e_type} e_machine={e_machine}, expected ET_DYN(3) EM_X86_64(62)", file=sys.stderr)
    sys.exit(1)
e_phoff = struct.unpack_from("<Q", data, 32)[0]
e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
loads = []
dyn_off = dyn_sz = 0
for i in range(e_phnum):
    off = e_phoff + i * e_phentsize
    p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from("<IIQQQQQQ", data, off)
    if p_type == 3:  # PT_INTERP
        print(f"package-qwen4: {sys.argv[1]} has forbidden PT_INTERP in shared library", file=sys.stderr)
        sys.exit(1)
    if p_type == 1:  # PT_LOAD
        loads.append((p_vaddr, p_offset, p_filesz))
    elif p_type == 2:  # PT_DYNAMIC
        dyn_off, dyn_sz = p_offset, p_filesz

def vaddr_to_off(va):
    for lv, lo, lsz in loads:
        if lv <= va < lv + lsz:
            return lo + (va - lv)
    return None

needed_offs, rpath_offs = [], []
strtab_va = strsz = 0
if dyn_sz:
    for i in range(0, dyn_sz, 16):
        d_tag, d_val = struct.unpack_from("<qQ", data, dyn_off + i)
        if d_tag == 0:
            break
        if d_tag == 1:
            needed_offs.append(d_val)
        elif d_tag in (15, 29):
            rpath_offs.append(d_val)
        elif d_tag == 5:
            strtab_va = d_val
        elif d_tag == 10:
            strsz = d_val

strtab_off = vaddr_to_off(strtab_va) if strtab_va else None
def read_str(o):
    if strtab_off is None or o >= strsz:
        return ""
    end = data.find(b"\x00", strtab_off + o, strtab_off + strsz)
    return data[strtab_off + o : (end if end >= 0 else strtab_off + strsz)].decode("utf-8", "replace")

allowed_needed = {
    "libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1",
    "libgcc_s.so.1", "ld-linux-x86-64.so.2",
}
needed = [read_str(o) for o in needed_offs]
for dep in needed:
    if dep not in allowed_needed:
        print(f"package-qwen4: forbidden non-system DT_NEEDED in {sys.argv[1]}: {dep!r}", file=sys.stderr)
        sys.exit(1)
for o in rpath_offs:
    rp = read_str(o)
    for part in rp.split(":"):
        if not part or (part != "$ORIGIN" and not part.startswith("$ORIGIN/")) or ".." in part.split("/"):
            print(f"package-qwen4: forbidden DT_RPATH/DT_RUNPATH entry in {sys.argv[1]}: {rp!r}", file=sys.stderr)
            sys.exit(1)

# The dynamic string table names every glibc symbol version that the library needs.
glibc_min = tuple(int(n) for n in sys.argv[2].split("."))
dynstr = data[strtab_off : strtab_off + strsz] if strtab_off is not None else b""
glibc_used = max((tuple(int(n) for n in m.groups()) for m in re.finditer(rb"(?<=\x00)GLIBC_(\d+)\.(\d+)", dynstr)), default=(0, 0))
if glibc_used == (0, 0):
    print(f"package-qwen4: {sys.argv[1]} names no glibc version", file=sys.stderr)
    sys.exit(1)
# A marker without a number, such as GLIBC_ABI_DT_RELR, is new in glibc 2.36 or later.
marker = re.search(rb"(?<=\x00)GLIBC_ABI_\w+", dynstr)
if marker:
    print(f"package-qwen4: {sys.argv[1]} needs {marker.group().decode()}, newer than glibc {sys.argv[2]}", file=sys.stderr)
    sys.exit(1)
if glibc_used > glibc_min:
    print(f"package-qwen4: {sys.argv[1]} needs glibc {glibc_used[0]}.{glibc_used[1]}, newer than {sys.argv[2]}", file=sys.stderr)
    sys.exit(1)

# Verify embedded AMDGPU COv6 HSACO ELF64 archives (e_machine == 224) inside libqwen4.so.
amdgpu_count = 0
pos = data.find(b"\x7fELF", 64)
while pos >= 0:
    if pos + 20 <= len(data) and data[pos + 4] == 2 and data[pos + 5] == 1:
        _, mach = struct.unpack_from("<HH", data, pos + 16)
        if mach == 224:
            amdgpu_count += 1
    pos = data.find(b"\x7fELF", pos + 4)
if amdgpu_count < 2:
    print(f"package-qwen4: expected >= 2 embedded AMDGPU HSACO bundles in {sys.argv[1]}, found {amdgpu_count}", file=sys.stderr)
    sys.exit(1)
# build.zig adds src/cpu_gate.zig only for the processor level of this archive.
if b"this ready-built library needs a processor with AVX2" not in data:
    print(f"package-qwen4: {sys.argv[1]} does not refuse a processor without x86-64-v3", file=sys.stderr)
    sys.exit(1)
print(f"qwen4: ELF64 x86_64 ET_DYN clean (DT_NEEDED={needed}, glibc={glibc_used[0]}.{glibc_used[1]}, embedded_hsacos={amdgpu_count})")
PY
fi

# 4. Pack deterministic flat-root tarball (`qwen4-<ver>-darwin-arm64-metal-apple10.tar.gz`).
archive="qwen4-${version}-${target}.tar.gz"
python3 - "$pkg_root" "$stage/$archive" <<'PY'
import gzip, os, stat, sys, tarfile

pkg_root = sys.argv[1]
out_path = sys.argv[2]

entries = []
for dirpath, dirnames, filenames in os.walk(pkg_root):
    dirnames.sort()
    filenames.sort()
    for fname in filenames:
        full = os.path.join(dirpath, fname)
        st = os.lstat(full)
        if not stat.S_ISREG(st.st_mode):
            print(f"package-qwen4: refusing non-regular staged file: {full}", file=sys.stderr)
            sys.exit(1)
        rel = os.path.relpath(full, pkg_root).replace(os.sep, "/")
        entries.append((rel, full, st))

entries.sort(key=lambda x: x[0])

with open(out_path, "wb") as raw_f:
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
        with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            for rel, full, st in entries:
                ti = tarfile.TarInfo(name=rel)
                ti.size = st.st_size
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                ti.mode = 0o755 if (st.st_mode & 0o111) else 0o644
                with open(full, "rb") as src:
                    tf.addfile(ti, src)
PY

# 5. Extract and verify exact file list + byte-exact round-trip (zero missing, zero extra, zero symlinks).
extracted="$stage/extracted"
mkdir -p "$extracted"
tar -xzf "$stage/$archive" -C "$extracted"
python3 - "$pkg_root" "$extracted" "$archive_files" <<'PY'
import filecmp, os, stat, sys

pkg_root, extracted = sys.argv[1], sys.argv[2]
expected = sys.argv[3].splitlines()
found = []
for dirpath, dirnames, filenames in os.walk(extracted):
    dirnames.sort()
    filenames.sort()
    for dname in dirnames:
        dfull = os.path.join(dirpath, dname)
        if os.path.islink(dfull):
            print(f"package-qwen4: refusing symlink directory in extracted archive: {dfull}", file=sys.stderr)
            sys.exit(1)
    for fname in filenames:
        full = os.path.join(dirpath, fname)
        st = os.lstat(full)
        if not stat.S_ISREG(st.st_mode):
            print(f"package-qwen4: refusing non-regular entry in extracted archive: {full}", file=sys.stderr)
            sys.exit(1)
        rel = os.path.relpath(full, extracted).replace(os.sep, "/")
        found.append(rel)
found.sort()
if found != expected:
    print(f"package-qwen4: extracted file list mismatch: got {found}, expected {expected}", file=sys.stderr)
    sys.exit(1)
for rel in expected:
    if not filecmp.cmp(os.path.join(pkg_root, rel), os.path.join(extracted, rel), shallow=False):
        print(f"package-qwen4: extracted file differs from staged copy: {rel}", file=sys.stderr)
        sys.exit(1)
PY

# 6. Zero-Zig, zero-Xcode, zero-Python standalone C dlopen + qs_engine_plugin_init_v2 smoke test.
cat > "$stage/dlopen_smoke.c" <<'EOF'
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*init_v2_fn)(void*, uint32_t, uint32_t*);

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: dlopen_smoke <dylib> <expected_engine_abi> <expected_struct_size>\n");
        return 2;
    }
    const char* dylib_path = argv[1];
    unsigned long want_abi = strtoul(argv[2], NULL, 10);
    unsigned long want_size = strtoul(argv[3], NULL, 10);

    void* handle = dlopen(dylib_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "package-qwen4: dlopen(%s) failed: %s\n", dylib_path, dlerror());
        return 1;
    }
    init_v2_fn init_fn = (init_v2_fn)dlsym(handle, "qs_engine_plugin_init_v2");
    if (!init_fn) {
        fprintf(stderr, "package-qwen4: missing qs_engine_plugin_init_v2: %s\n", dlerror());
        dlclose(handle);
        return 1;
    }

    uint8_t small_buf[8];
    uint32_t written = 0;
    memset(small_buf, 0, sizeof(small_buf));
    if (init_fn(small_buf, (uint32_t)sizeof(small_buf), &written) == 0) {
        fprintf(stderr, "package-qwen4: qs_engine_plugin_init_v2 unexpectedly accepted 8-byte buffer\n");
        dlclose(handle);
        return 1;
    }

    uint8_t eng_buf[4096];
    memset(eng_buf, 0, sizeof(eng_buf));
    written = 0;
    int rc = init_fn(eng_buf, (uint32_t)sizeof(eng_buf), &written);
    if (rc != 0) {
        fprintf(stderr, "package-qwen4: qs_engine_plugin_init_v2 failed with rc=%d\n", rc);
        dlclose(handle);
        return 1;
    }
    if (written != (uint32_t)want_size || written < 8u || written > (uint32_t)sizeof(eng_buf)) {
        fprintf(stderr, "package-qwen4: Engine written=%u != compiled sizeof(Engine)=%lu\n", written, want_size);
        dlclose(handle);
        return 1;
    }
    uint32_t size_val = 0;
    uint32_t ver_val = 0;
    memcpy(&size_val, eng_buf, sizeof(size_val));
    memcpy(&ver_val, eng_buf + 4, sizeof(ver_val));
    if (size_val != written) {
        fprintf(stderr, "package-qwen4: Engine.size=%u != written=%u\n", size_val, written);
        dlclose(handle);
        return 1;
    }
    if (ver_val != (uint32_t)want_abi) {
        fprintf(stderr, "package-qwen4: Engine.version=%u, expected %lu\n", ver_val, want_abi);
        dlclose(handle);
        return 1;
    }
    printf("qwen4: zero-Zig/zero-Xcode dlopen smoke PASS (engine_abi=%u, table_bytes=%u)\n", ver_val, written);
    dlclose(handle);
    return 0;
}
EOF

if [[ "$target_kind" == "metal" ]]; then
  /usr/bin/cc -O2 -target arm64-apple-macos15.0 -o "$stage/dlopen_smoke" "$stage/dlopen_smoke.c"
else
  /usr/bin/cc -O2 -o "$stage/dlopen_smoke" "$stage/dlopen_smoke.c" -ldl
fi
empty_home="$stage/empty-home"
mkdir -p "$empty_home"
env -i \
  PATH=/usr/bin:/bin \
  HOME="$empty_home" \
  DEVELOPER_DIR=/nonexistent \
  "$stage/dlopen_smoke" "$extracted/$lib_rel" "$engine_abi" "$engine_struct_size"

# 7. Emit canonical .meta.json build receipt and .sha256 checksum sidecar.
python3 - \
  "$stage/$archive" \
  "$extracted/$lib_rel" \
  "$aot_identity_json" \
  "$stage/${archive}.meta.json" \
  "$archive" \
  "$lib_rel" \
  "$target_kind" \
  "$macos_min" \
  "$engine_abi" \
  "$model_abi" \
  "$zig_ver" \
  "$triple" \
  "$cpu" <<'PY'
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
    lib_rel,
    target_kind,
    min_os,
    engine_abi,
    model_abi,
    zig_ver,
    triple,
    cpu,
) = sys.argv[1:14]

archive_sha = sha256_file(archive_path)
dylib_sha = sha256_file(dylib_path)
aot_id = json.loads(open(aot_id_path, "r", encoding="utf-8").read())

if target_kind == "metal":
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
                "path": lib_rel,
                "sha256": dylib_sha,
            }
        ],
        "toolchain": toolchain,
    }
else:
    toolchain = {
        "zig": zig_ver,
        "target": triple,
        "cpu": cpu,
        "aot_rdna_bundles": aot_id["bundles"],
    }
    for k in ("compiler_version", "clang_bin_sha256"):
        if k in aot_id and aot_id[k]:
            toolchain[k] = aot_id[k]
    meta = {
        "name": archive_name,
        "sha256": archive_sha,
        "os": "linux",
        "arch": "x86_64",
        "backend": "rdna4",
        "gpu_families": ["gfx1151", "gfx1201"],
        "required_features": ["wave32", "wmma_bf16", "wmma_int8"],
        "abi": {
            "engine_abi": int(engine_abi),
            "model_abi": int(model_abi),
        },
        "binaries": [
            {
                "path": lib_rel,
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
