#!/usr/bin/env bash
# Finds the offset of the SM-mask fields in CUDA's stream struct for a CUDA version libsmctrl has no
# entry for. libsmctrl's README suggests retrying its own stream-mask test with MASK_OFF until it
# passes, but that test can pass when the masked launch fails and the output buffer stays zero, so this
# uses the probe's strict one-shot mode instead: every launch must complete and run on exactly the SMs of
# the TPC its mask leaves on — TPC 0, then TPC 5 and TPC 7 — and not merely on two SMs somewhere.
#
# Usage: scan_smctrl_offset.sh <from> <to> <step>
#   Offsets are in bytes relative to libsmctrl's own base for CUDA 12.2 (0x4e4). Each attempt is a
#   fresh process that exits without CUDA teardown; a wrong offset can only crash that process.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
found=""
PROBE=${PROBE:-build/greenctx_probe}   # a staged build can be scanned before it replaces build/'s

for ((off = $1; off <= $2; off += $3)); do
  out=$(MASK_OFF=$off timeout 30 "$PROBE" smctrl-offset --cubin build/smid_kernel.cubin 2>/dev/null)
  rc=$?
  abs=$(printf '%#x' $((0x4e4 + off)))
  launches=$(echo "$out" | grep -E '^\[smctrl-offset\] TPC' \
    | sed -E "s/^\[smctrl-offset\] TPC ([0-9]+) left on, masked launch ([A-Z ]+): SMs=(\{[0-9,]*\}) \([0-9]+\); TPC [0-9]+'s SMs are (\{[0-9,]*\})\$/TPC \1: \2 SMs=\3, its own \4/" | tr '\n' ' ')
  case $rc in
    0) note="PASS — $launches"; found="$found $abs" ;;
    1) note="launches ok, not as the masks say — $launches" ;;
    2 | 3) note=$(echo "$out" | grep -oE 'FAILED .*' | cut -c1-70) ;;
    139) note="segfault" ;;
    124) note="timed out" ;;
    *) note="exit $rc" ;;
  esac
  printf 'MASK_OFF=%5d (abs %-6s) %s\n' "$off" "$abs" "$note"
done

if [ -n "$found" ]; then
  echo "passing offsets (absolute):$found"
  exit 0
fi
echo "no passing offset in [$1, $2] step $3"
exit 1
