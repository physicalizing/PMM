#!/bin/bash
# Download the released checkpoints and check their md5 sums.
#   bash checkpoints/download.sh                 # pmm_seed0.pt and tracker_ind.pt into checkpoints/
#   bash checkpoints/download.sh pmm_seed0       # one file
# See checkpoints/MANIFEST.md for what each file is.
set -euo pipefail

RELEASE_URL='https://huggingface.co/ANONYMOUS5u439/PMM/resolve/main'  # base URL of the release assets, without a trailing slash
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

expected_md5() {  # bash 3 compatible (macOS)
  case "$1" in
    pmm_seed0.pt) echo 6df67390aa9959c6ea207257a79933fb ;;
    tracker_ind.pt) echo 42b0dccad10050432e2e2b60b9d75798 ;;
  esac
}

case "$RELEASE_URL" in
  '<RELEASE_URL>') echo 'set RELEASE_URL in checkpoints/download.sh first' >&2; exit 1 ;;
esac

md5_of() {
  if command -v md5sum > /dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi
}

fetch() {  # file name, destination folder
  local name=$1 dir=$2 want
  want=$(expected_md5 "$name")
  mkdir -p "$dir"
  if [ -f "$dir/$name" ] && [ "$(md5_of "$dir/$name")" = "$want" ]; then
    echo "$dir/$name: present, md5 ok"
    return
  fi
  echo "downloading $name -> $dir/"
  curl -fL --retry 3 -o "$dir/$name.part" "$RELEASE_URL/$name"
  local got
  got=$(md5_of "$dir/$name.part")
  if [ "$got" != "$want" ]; then
    echo "$name: md5 $got, expected $want" >&2
    exit 1
  fi
  mv "$dir/$name.part" "$dir/$name"
  echo "$dir/$name: md5 ok"
}

targets=("$@")
[ ${#targets[@]} -gt 0 ] || targets=(pmm_seed0 tracker_ind)
for t in "${targets[@]}"; do
  case "$t" in
    pmm_seed0 | tracker_ind) fetch "$t.pt" "$HERE" ;;
    *) echo "unknown target $t (pmm_seed0, tracker_ind)" >&2; exit 1 ;;
  esac
done
