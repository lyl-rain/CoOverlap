#!/usr/bin/env bash
# Runs the partition acceptance modes, one process each, so a sticky CUDA error or a crash in one
# mode cannot poison the others. Called by run_locked.sh with the clocks locked.
#
# Usage: run_acceptance.sh <results directory> [greenctx_probe options...]
# Environment: SMCTRL_MASK_OFF — only for a libsmctrl without the CUDA 13.2 patch; overrides the
#              stream-mask offset (tools/scan_smctrl_offset.sh finds it).
set -uo pipefail

OUT=$1; shift
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p "$OUT"

env/board_env.sh
gpu_mhz() { echo $(( $(cat /sys/class/devfreq/17000000.gpu/cur_freq) / 1000000 )); }
echo "gpu_mhz at start: $(gpu_mhz)"

run_mode() {
  local mode=$1
  shift
  echo
  echo "# ---------- mode: $mode ----------"
  timeout 300 build/greenctx_probe "$mode" --cubin build/smid_kernel.cubin "$@"
  echo "# mode $mode exit=$?"
}

for mode in info pure streams idle corun pair graph return cost timing; do
  if [ "$mode" = timing ]; then
    run_mode "$mode" "$@" --csv "$OUT/timing.csv"
  else
    run_mode "$mode" "$@"
  fi
done

mask_off=()
[ -n "${SMCTRL_MASK_OFF:-}" ] && mask_off=(--mask-off "$SMCTRL_MASK_OFF")
for mode in smctrl-info smctrl-global smctrl-next smctrl-stream smctrl-corun smctrl-graph smctrl-timing; do
  if [ "$mode" = smctrl-timing ]; then
    run_mode "$mode" "$@" "${mask_off[@]}" --csv "$OUT/smctrl-timing.csv"
  else
    run_mode "$mode" "$@" "${mask_off[@]}"
  fi
done

echo
echo "gpu_mhz at end: $(gpu_mhz)"
