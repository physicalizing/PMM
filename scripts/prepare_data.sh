#!/bin/bash
# Training data: builds data/library.npz from the public LAFAN1-resolved release (https://github.com/orangeduck/lafan1-resolved).
#   bash scripts/prepare_data.sh             # downloads bvh.zip (1.06 GB) + Geno_bind.bvh, then builds; ~3 min CPU
# Run from anywhere; everything lands in data/ of the repository. Needs the training environment
# (requirements.txt: mujoco, numpy, scipy, torch).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
DATA="$ROOT/data"
BVH_ZIP_URL='https://theorangeduck.com/media/uploads/Geno/lafan1-resolved/bvh.zip'
BVH_ZIP_MD5='ab7264a88e7d3abdfc2231d8e60e6b8c'
BIND_URL='https://raw.githubusercontent.com/orangeduck/GenoViewPython/main/resources/Geno_bind.bvh'
BIND_SHA256='b467d50ea69c3664f4a86fa47ec1087b6daca7ab122a9de1e3220a7ba435c7f1'

md5_of() { if command -v md5sum > /dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }
sha256_of() { if command -v sha256sum > /dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

mkdir -p "$DATA"
if [ ! -f "$DATA/bvh.zip" ] || [ "$(md5_of "$DATA/bvh.zip")" != "$BVH_ZIP_MD5" ]; then
  echo "downloading lafan1-resolved bvh.zip -> $DATA/"
  curl -fL --retry 3 -o "$DATA/bvh.zip.part" "$BVH_ZIP_URL"
  [ "$(md5_of "$DATA/bvh.zip.part")" = "$BVH_ZIP_MD5" ] || { echo 'bvh.zip: md5 mismatch' >&2; exit 1; }
  mv "$DATA/bvh.zip.part" "$DATA/bvh.zip"
fi
mkdir -p "$DATA/lafan1-resolved"
unzip -q -o "$DATA/bvh.zip" -d "$DATA/lafan1-resolved"   # -> data/lafan1-resolved/bvh/*.bvh (77 clips)
if [ ! -f "$DATA/Geno_bind.bvh" ]; then
  curl -fL --retry 3 -o "$DATA/Geno_bind.bvh" "$BIND_URL"
fi
[ "$(sha256_of "$DATA/Geno_bind.bvh")" = "$BIND_SHA256" ] || { echo 'Geno_bind.bvh: sha256 mismatch' >&2; exit 1; }
cd "$ROOT"
python -m scripts.build_library --lafan-dir "$DATA/lafan1-resolved/bvh" --bind-bvh "$DATA/Geno_bind.bvh" --out "$DATA"
