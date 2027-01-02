#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Before a release: builds a commit of qwen4 from source as a user does, with `qpk install` in an empty project and an
# empty home. qpk makes the folder of this build itself and picks the package versions for the project, so a green
# `zig build` in a checkout proves nothing about it. The commit must be on GitHub, and <qpk> should be the public release.
# It needs the network and the compilers of the build, and takes about 15 minutes. It loads no model. On Linux, the
# computer needs an AMD GPU, because qpk chooses the backend by it.
set -euo pipefail

if [ "$#" -ne 2 ] || ! [[ "$1" =~ ^[0-9a-f]{40}$ ]]; then
  echo "usage: scripts/test-user-build.sh <commit, 40 digits> <qpk>" >&2
  exit 2
fi
COMMIT="$1"
QPK="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) LIB_NAME=libqwen4.dylib NM=(nm -gU) ;;
  Linux-x86_64) LIB_NAME=libqwen4.so NM=(nm -D --defined-only) ;;
  *) echo "test-user-build.sh requires Darwin-arm64 or Linux-x86_64" >&2; exit 2 ;;
esac

TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-user-build.XXXXXX")"
trap 'chmod -R u+rwx "$TMP"; rm -rf "$TMP"' EXIT
mkdir "$TMP/home" "$TMP/project"
unset XDG_CONFIG_HOME XDG_CACHE_HOME XDG_DATA_HOME QUICKPACK_HOME QPK_INSTALL_DIR QPK_DEVICE QUICKSILVER_ENDPOINT
unset ZIG_GLOBAL_CACHE_DIR ZIG_LOCAL_CACHE_DIR
export HOME="$TMP/home"
cd "$TMP/project"

step() {
  local start="$SECONDS"
  if ! "$@" > "$TMP/log" 2>&1; then
    tail -n 60 "$TMP/log" >&2
    echo "FAIL $*" >&2
    exit 1
  fi
  echo "PASS $* ($((SECONDS - start)) s)"
}

"$QPK" --version
step "$QPK" init my-project
step "$QPK" add --no-install "github:quicksilver-ai/qwen4@$COMMIT"
step "$QPK" lock --from-source
# At a terminal, `qpk install` asks for this permission.
step "$QPK" approve
step "$QPK" install --allow-builds
step "$QPK" verify

LIB=".quickpack/models/qwen4/zig-out/lib/$LIB_NAME"
SYMBOLS="$("${NM[@]}" "$LIB")"
grep -Fq qs_engine_plugin_init_v2 <<< "$SYMBOLS" || { echo "FAIL $LIB has no qs_engine_plugin_init_v2" >&2; exit 1; }
echo "PASS $LIB exports qs_engine_plugin_init_v2"

step "$QPK" install -g qsrv
step "$HOME/.local/bin/qsrv" recipe show --engine qwen4
echo "test-user-build: PASS $COMMIT"
