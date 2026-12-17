#!/usr/bin/env bash
# Evaluate the released checkpoint on both tables and print the two rows.
#   bash eval/run_all.sh                         # both tables
#   TABLES="system" bash eval/run_all.sh         # only the whole-system benchmark row
# Environment (defaults in brackets): CKPT [checkpoints/pmm_seed0.pt], TRACKER [checkpoints/tracker_ind.pt],
#   LIB [data/library.npz], OUT [results/eval/pmm_seed0], TABLES ["kin system"], PYTHON [python],
#   CUDA_VISIBLE_DEVICES (one GPU is used).
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT="${CKPT:-checkpoints/pmm_seed0.pt}"
TRACKER="${TRACKER:-checkpoints/tracker_ind.pt}"
LIB="${LIB:-data/library.npz}"
OUT="${OUT:-results/eval/pmm_seed0}"
TABLES="${TABLES:-kin system}"
PY="${PYTHON:-python}"
for f in "$CKPT" "$LIB"; do [ -f "$f" ] || { echo "missing $f (see checkpoints/MANIFEST.md)"; exit 2; }; done
for t in $TABLES; do
  case "$t" in
    kin)
      [ -f "$TRACKER" ] || { echo "missing $TRACKER"; exit 2; }
      "$PY" -m eval.eval_kinematic --ckpt "$CKPT" --tracker "$TRACKER" --lib "$LIB" --out "$OUT/kin" ;;
    system)
      "$PY" -m eval.eval_system --ckpt "$CKPT" --lib "$LIB" --out "$OUT/system" ;;
    *) echo "unknown table $t"; exit 2 ;;
  esac
done
"$PY" -m eval.summarize --results "$OUT" --json "$OUT/summary.json"
