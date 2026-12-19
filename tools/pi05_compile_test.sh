#!/usr/bin/env bash
# One torch.compile variant of the π0.5 reference on the board, detached from the ssh session.
# Functional test only: clocks are NOT locked.
# Usage: nohup pi05_compile_test.sh <label> <check|bench> [pi05_ref.py options, e.g. --compile-backend cudagraphs] &
# Writes results/pi05-compile/<label>.log and, when finished, the marker done-<label>.
set -u
cd "$(dirname "$0")/.."
OUT=${COOVERLAP_OUT:-results/pi05-compile}
mkdir -p "$OUT"

label=$1; mode=$2; shift 2
export TORCHINDUCTOR_COMPILE_THREADS=4  # the board is shared: leave most cores to the other users
echo "===== $label ($mode $*): start $(date '+%F %T') ====="
t0=$(date +%s)
timeout 1800 tools/pi05_ref.sh "$mode" --out "$OUT/$label" \
  --reference results/20261209-pi05-check/actions_norm.npy "$@" > "$OUT/$label.log" 2>&1
rc=$?
echo "exit $rc after $(( $(date +%s) - t0 )) s at $(date '+%F %T')"
grep -v '^The following list\|^- [0-9]\|UserWarning\|_warn_unsupported' "$OUT/$label.log" | cut -c1-700 | tail -30
touch "$OUT/done-$label"
