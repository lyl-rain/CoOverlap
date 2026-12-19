#!/usr/bin/env bash
# One FlashRT run on the board, detached from the ssh session. Clocks are NOT locked: use it for
# functional runs only, and tools/run_locked.sh for timed ones.
# Usage: nohup flashrt_run.sh <label> <check|bench> [flashrt_ref.py options, e.g. --no-graph] &
# Writes results/flashrt/<label>.log and, when finished, the marker done-<label>.
set -u
cd "$(dirname "$0")/.."
OUT=${COOVERLAP_OUT:-results/flashrt}
mkdir -p "$OUT"

label=$1; mode=$2; shift 2
echo "===== $label ($mode $*): start $(date '+%F %T') ====="
t0=$(date +%s)
timeout 1800 tools/flashrt_ref.sh "$mode" --out "$OUT/$label" "$@" > "$OUT/$label.log" 2>&1
rc=$?
echo "exit $rc after $(( $(date +%s) - t0 )) s at $(date '+%F %T')"
tail -30 "$OUT/$label.log" | cut -c1-600
touch "$OUT/done-$label"
