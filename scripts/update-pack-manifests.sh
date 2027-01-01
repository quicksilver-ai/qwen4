#!/bin/bash
# Writes tests/data/pack_manifests/<pack>.tsv for every model pack that quickpack.yaml pins, and for the packs that
# those pull in (the PLE table and the DFlash2 drafter). It reads only the public SafeTensors headers, no weights.
#
#   scripts/update-pack-manifests.sh           write the files for the pinned revisions; run it when a pin moves
#   scripts/update-pack-manifests.sh --check   write nothing; fail if a file differs from its pinned revision, and
#                                              name each pack that has a newer revision than the pinned one
#
# Needs curl and jq. CI does not run it: `zig build test` checks the pins without the network.
set -euo pipefail
cd "$(dirname "$0")/.."

check=
[ "${1:-}" = --check ] && check=1
hub=https://huggingface.co
dir=tests/data/pack_manifests
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

get() { curl -fsSL --retry 3 --connect-timeout 10 --max-time 30 "$@"; }

# Writes the JSON header of the SafeTensors file $2 under URL $1 into the folder $3.
header() {
  set -euo pipefail
  local size out=$3/${2//\//_}
  size=$(get -r 0-7 "$1/$2" | od -An -tu8 | tr -d ' ')
  get -r "8-$((size + 7))" "$1/$2" > "$out"
  echo >> "$out"
}
export -f get header

# "OWNER/NAME@REVISION" of each hf:// source in a quickpack.yaml.
pins() { sed -n 's|^ *source: hf://\([^ ]*\).*|\1|p' "$1"; }

files() { get "$hub/api/models/${1%@*}/revision/${1#*@}" | jq -r '.siblings[].rfilename'; }

# The vision tower is left out: the engine does not load it.
# One row per tensor name, dtype and shape. L and S stand for the numbers in the two columns after the name.
rows='
def ranges: sort | reduce .[] as $n ([]; if length > 0 and .[-1][1] + 1 == $n then .[-1][1] = $n else . + [[$n, $n]] end)
  | map(if .[0] == .[1] then "\(.[0])" else "\(.[0])-\(.[1])" end) | join(",");
def numbers(re): [match(re).captures[0].string | tonumber];
[.[] | to_entries[] | select(.key != "__metadata__" and (.key | test("(^|\\.)(visual|vision_tower)\\.") | not))
  | {name: .key, layer: (.key | numbers("layers\\.([0-9]+)\\.")), shard: (.key | numbers("shards?[._]([0-9]+)")),
     dtype: .value.dtype, shape: (.value.shape | map(tostring) | join("x"))}
  | .name |= (sub("layers\\.[0-9]+\\."; "layers.L.") | sub("(?<s>shards?[._])[0-9]+"; "\(.s)S"))]
| group_by([.name, .dtype, .shape])[]
| (map(.layer[]) | unique) as $l | (map(.shard[]) | unique) as $s
| if length != ([$l, $s] | map([length, 1] | max) | .[0] * .[1]) then error("\(.[0].name): not every layer has every shard") else . end
| [.[0].name, (if $l == [] then "-" else $l | ranges end), (if $s == [] then "-" else $s | ranges end), .[0].dtype, .[0].shape]
| join("\t")'

manifest() {
  local url=$hub/${1%@*}/resolve/${1#*@}
  rm -rf "$tmp/headers"
  mkdir "$tmp/headers"
  files "$1" > "$tmp/files"
  echo "# $1"
  if grep -q '\.safetensors$' "$tmp/files"; then
    # shellcheck disable=SC2016 # the inner bash expands its arguments
    sed -n '/\.safetensors$/p' "$tmp/files" | xargs -P 8 -I{} bash -c 'header "$@"' _ "$url" {} "$tmp/headers"
    printf '# name\tlayers (L)\tshards (S)\tdtype\tshape\n'
    cat "$tmp"/headers/* | jq -rs "$rows"
  else
    printf '# format\tbasalt\n'
    sed -n '/\.basalt$/p' "$tmp/files" | LC_ALL=C sort
  fi
}

pins quickpack.yaml > "$tmp/pins"
while IFS= read -r pin; do
  files "$pin" > "$tmp/files"
  grep -qx quickpack.yaml "$tmp/files" || continue
  get "$hub/${pin%@*}/resolve/${pin#*@}/quickpack.yaml" > "$tmp/pack.yaml"
  pins "$tmp/pack.yaml"
done < "$tmp/pins" > "$tmp/companions"
sort -u "$tmp/pins" "$tmp/companions" > "$tmp/all"

mkdir -p "$dir"
rc=0
while IFS= read -r pin; do
  name=${pin##*/}
  name=${name%@*}
  manifest "$pin" > "$tmp/$name.tsv" < /dev/null
  if [ -z "$check" ]; then
    mv "$tmp/$name.tsv" "$dir/$name.tsv"
    echo "wrote $dir/$name.tsv"
    continue
  fi
  diff "$dir/$name.tsv" "$tmp/$name.tsv" || { echo "$name: the manifest differs from the pinned pack"; rc=1; }
  latest=$(get "$hub/api/models/${pin%@*}" | jq -r .sha)
  [ "$latest" = "${pin#*@}" ] || echo "$name: pinned ${pin#*@}, newest $latest"
done < "$tmp/all"
exit $rc
