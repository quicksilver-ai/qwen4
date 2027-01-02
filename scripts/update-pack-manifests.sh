#!/bin/bash
# Writes src/pack_lists/<pack>/ for every model pack that quickpack.yaml pins, and for the packs that those pull in (the PLE
# table and the DFlash2 drafter). The engine plans the memory of a pack from these lists before the pack is on the disk
# (qs_engine_pack_bytes_v1). The script reads only headers, small JSON files and a few values, no weights.
#
#   tensors.tsv            "# <source>", one row per tensor name, dtype and shape, "# config.json <sha256 as published>"
#   values.tsv             name and base64 of the values that the planner reads
#   config.json            without the long lists that the engine does not read
#   ple_ngram_table.json   as published
#   *.gguf, files.tsv      GGUF: the header without the tokenizer lists; name and size of each file
#
#   scripts/update-pack-manifests.sh           write the files for the pinned revisions; run it when a pin moves
#   scripts/update-pack-manifests.sh --check   write nothing; fail if a file differs from its pinned revision, and
#                                              name each pack that has a newer revision than the pinned one
#
# Needs curl, jq and python3. CI does not run it: `zig build test` checks the pins without the network.
set -euo pipefail
cd "$(dirname "$0")/.."

check=
[ "${1:-}" = --check ] && check=1
hub=https://huggingface.co
dir=src/pack_lists
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

get() { curl -fsSL --retry 3 --connect-timeout 10 --max-time 120 "$@"; }

# Writes the JSON header of the SafeTensors file $2 under URL $1 into the folder $3.
header() {
  set -euo pipefail
  local size
  size=$(get -r 0-7 "$1/$2" | od -An -tu8 | tr -d ' ')
  get -r "8-$((size + 7))" "$1/$2" > "$3/$2"
}
export -f get header

# A source is hf://OWNER/NAME@REVISION or hf://OWNER/NAME//FOLDER@REVISION.
repo() { local s=${1#hf://}; s=${s%@*}; echo "${s%%//*}"; }
folder() { local s=${1#hf://}; s=${s%@*}; case $s in *//*) echo "${s#*//}/" ;; esac; }
url() { echo "$hub/$(repo "$1")/resolve/${1##*@}/$(folder "$1")"; }

# Name and size of each file directly in the folder of a source.
files() {
  get "$hub/api/models/$(repo "$1")/revision/${1##*@}?blobs=true" |
    jq -r --arg f "$(folder "$1")" '.siblings[] | select(.rfilename | startswith($f))
      | [.rfilename[($f | length):], .size] | select(.[0] | contains("/") | not) | @tsv'
}

# Left out of config.json: the lists in the records of HINT v2, which are long and which src/config.zig does not read (it
# reads only single values there), and a second copy of `quantization`.
config='def single: with_entries(select(.value | type != "object" and type != "array"));
if .hint4_v2 != null then .hint4_v2 |= single else . end
| if .hint_v2 != null then .hint_v2 |= map_values(if type == "object" then single else . end) else . end
| if .quantization != null and .quantization_config == .quantization then del(.quantization_config) else . end'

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

# Name, first byte and last byte of the values that the planner reads. The norm is there only if config.json does not name
# its convention; then the planner reads at most 4096 bytes of it.
# shellcheck disable=SC2016 # jq variables
wanted='
to_entries[] | select(.key | test("\\.ple_embedding\\.(layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes|ngram_embedding\\.weight_scale)$")
  or ($norm and test("^(model\\.language_model|language_model\\.model|model)\\.layers\\.0\\.attn_hyper_connection\\.hc_norm\\.weight$")))
| [.key, .value.data_offsets[0], ([.value.data_offsets[1], .value.data_offsets[0] + 4096] | min) - 1] | @tsv'

safetensors() { # source, folder to write
  local at norm=true h base name first last value
  at=$(url "$1")
  rm -rf "$tmp/headers"
  mkdir "$tmp/headers"
  # shellcheck disable=SC2016 # the inner bash expands its arguments
  cut -f1 "$tmp/files" | sed -n '/\.safetensors$/p' | xargs -P 8 -I{} bash -c 'header "$@"' _ "${at%/}" {} "$tmp/headers"
  {
    echo "# $1"
    printf '# name\tlayers (L)\tshards (S)\tdtype\tshape\n'
    cat "$tmp"/headers/* | jq -rs "$rows"
  } > "$2/tensors.tsv"
  if [ -f "$2/config.json" ] && [ "$(jq '[.. | objects | .qwen4_norm_convention, .norm_convention] | any(. != null)' "$2/config.json")" = true ]; then norm=false; fi
  for h in "$tmp"/headers/*; do
    base=$(($(wc -c < "$h") + 8))
    jq -r --argjson norm "$norm" "$wanted" "$h" > "$tmp/wanted"
    while IFS=$'\t' read -r name first last; do
      value=$(get -r "$((base + first))-$((base + last))" "$at${h##*/}" < /dev/null | base64 | tr -d '\n')
      printf '%s\t%s\n' "$name" "$value"
    done < "$tmp/wanted"
  done | LC_ALL=C sort > "$2/values.tsv"
  [ -s "$2/values.tsv" ] || rm "$2/values.tsv"
}

gguf() { # source, folder to write
  local at name size
  at=$(url "$1")
  echo "# $1" > "$2/tensors.tsv"
  grep -E '\.gguf[[:space:]]' "$tmp/files" > "$tmp/shards"
  while IFS=$'\t' read -r name size; do
    get -r 0-67108863 "$at$name" > "$tmp/start" < /dev/null
    size=$(python3 -I scripts/gguf-header.py "$tmp/start" "$size" "$2/$name")
    printf '%s\t%s\n' "$name" "$size"
  done < "$tmp/shards" > "$2/files.tsv"
}

sed -n 's/^    source: \(hf:.*\)/\1/p' quickpack.yaml > "$tmp/pins"
while IFS= read -r pin; do
  files "$pin" > "$tmp/files" < /dev/null
  cut -f1 "$tmp/files" | grep -qx quickpack.yaml || continue
  get "$(url "$pin")quickpack.yaml" < /dev/null | sed -n 's/^ *source: \(hf:[^ ]*\).*/\1/p'
done < "$tmp/pins" > "$tmp/companions"
sort -u "$tmp/pins" "$tmp/companions" > "$tmp/all"

mkdir "$tmp/lists"
rc=0
while IFS= read -r pin; do
  name=$(folder "$pin")
  name=$(repo "$pin")${name:+-${name%/}}
  out=$tmp/lists/${name##*/}
  mkdir "$out"
  files "$pin" > "$tmp/files" < /dev/null
  cut -f1 "$tmp/files" > "$tmp/names"
  sum=
  if grep -qx config.json "$tmp/names"; then
    get "$(url "$pin")config.json" > "$tmp/config.json" < /dev/null
    sum=$(shasum -a 256 < "$tmp/config.json" | cut -d' ' -f1)
    jq -c "$config" "$tmp/config.json" > "$out/config.json"
  fi
  # Unchanged: config.json has its sha256.
  if grep -qx ple_ngram_table.json "$tmp/names"; then get "$(url "$pin")ple_ngram_table.json" > "$out/ple_ngram_table.json" < /dev/null; fi
  if grep -q '\.gguf$' "$tmp/names"; then gguf "$pin" "$out"; else safetensors "$pin" "$out"; fi
  [ -z "$sum" ] || printf '# config.json %s\n' "$sum" >> "$out/tensors.tsv"
  echo "read $pin"
  [ -n "$check" ] || continue
  latest=$(get "$hub/api/models/$(repo "$pin")" < /dev/null | jq -r .sha)
  [ "$latest" = "${pin##*@}" ] || echo "${out##*/}: pinned ${pin##*@}, newest $latest"
done < "$tmp/all"

if [ -n "$check" ]; then
  diff -r "$dir" "$tmp/lists" || { echo "the lists differ from the pinned packs"; rc=1; }
else
  rm -rf "$dir"
  mv "$tmp/lists" "$dir"
  echo "wrote $dir"
fi
exit $rc
