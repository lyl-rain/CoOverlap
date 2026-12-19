#!/usr/bin/env bash
# One run of a π0.5 runner on the board, detached from the ssh session. Clocks are NOT locked: use it
# for functional runs only, and tools/run_locked.sh for timed ones.
# Usage: nohup pi05_run.sh <label> <mode> [runner options, e.g. --mask-dtype bf16] &
#   <mode> is the runner's mode word (check|bench for pi05_ref.py, check|quota for blocks_run.py), or `-`
#   when the wrapper takes none (tools/pi05_pair.sh).
# Wrapper: tools/pi05_contract.sh (the contract checkpoint) unless PI05_WRAPPER names another.
# Writes results/pi05-runs/<label>.log and, when finished, the marker done-<label>.
set -u
cd "$(dirname "$0")/.."
OUT=${COOVERLAP_OUT:-results/pi05-runs}
mkdir -p "$OUT"

label=$1; mode=$2; shift 2
echo "===== $label ($mode $*): start $(date '+%F %T') ====="
t0=$(date +%s)
if [ "$mode" = - ]; then set -- --out "$OUT/$label" "$@"; else set -- "$mode" --out "$OUT/$label" "$@"; fi
timeout 1800 "${PI05_WRAPPER:-tools/pi05_contract.sh}" "$@" > "$OUT/$label.log" 2>&1
rc=$?
echo "exit $rc after $(( $(date +%s) - t0 )) s at $(date '+%F %T')"
grep -v '^The following list\|^- [0-9]\|UserWarning\|_warn_unsupported' "$OUT/$label.log" | cut -c1-700 | tail -30
touch "$OUT/done-$label"
