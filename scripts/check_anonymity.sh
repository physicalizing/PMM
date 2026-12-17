#!/bin/bash
# Fail if any text file of the repository carries an identifying string (double-blind review).
#   bash scripts/check_anonymity.sh            # the whole repository
#   bash scripts/check_anonymity.sh pmm train.py
# Prints every hit as file:line: text and exits 1 if there is any. Binary files are skipped (grep -I).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
cd "$ROOT"

# names, user names, host names / addresses, machine paths, internal project and run names
PATTERNS=(
  'mingyi' 'rubbly' 'motionpersona' 'irubbly'
  '\bDan\b'
  'taku' '\bg[123]c\b' 'ssh g[123]\b' '10\.21\.40\.' 'ishikong'
  '/SSD[0-9]' '/Users/' '/home/' '/Volumes/' 'T7 Shield'
  'workspace_' 'supermimic_vibe' 'opensource_locomimic' 'loco_mimic' 'locomimic' 'allmimic' 'dhmbb2' 'deepACL'
  'persona([^l]|$)' '\bNACL\b' 'between_mimic' 'gesture_mimic' 'dance_mimic' 'SM_ROOT' 'run_code' 'loco_runs'
  '\bL0[0-9][0-9]\b' 'red[ -]team' 'user code'
)
re=$(IFS='|'; echo "${PATTERNS[*]}")
files=("$@")
[ ${#files[@]} -gt 0 ] || files=(.)
hits=$(grep -rnIiE "$re" "${files[@]}" --exclude-dir=.git --exclude-dir=node_modules --exclude-dir=__pycache__ \
  --exclude=check_anonymity.sh || true)
if [ -n "$hits" ]; then
  printf '%s\n' "$hits"
  echo "check_anonymity: $(printf '%s\n' "$hits" | wc -l | tr -d ' ') hit(s)" >&2
  exit 1
fi
echo 'check_anonymity: clean'
