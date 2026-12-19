#!/usr/bin/env bash
# Runs libsmctrl's own tests on this board, each in its own process. libsmctrl has no CUDA 13.x entry
# for stream masking, so that test passes only after tools/scan_smctrl_offset.sh found a MASK_OFF;
# set SMCTRL_MASK_OFF to pass it.
# Usage: run_libsmctrl.sh   (called by run_locked.sh with the clocks locked)
set -uo pipefail

cd "$HOME/CoOverlap/third_party/libsmctrl"

for t in libsmctrl_test_global_mask libsmctrl_test_next_mask libsmctrl_test_stream_mask; do
  echo "--- $t ${SMCTRL_MASK_OFF:+(MASK_OFF=$SMCTRL_MASK_OFF)} ---"
  if [ -n "${SMCTRL_MASK_OFF:-}" ]; then
    MASK_OFF="$SMCTRL_MASK_OFF" timeout 60 "./$t" 2>&1 | tail -8
  else
    timeout 60 "./$t" 2>&1 | tail -8
  fi
  echo "exit=${PIPESTATUS[0]}"
done
