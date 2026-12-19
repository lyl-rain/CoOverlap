#!/usr/bin/env bash
# Task book §1.1: the two roofs measured on the board (pi05/bounds_run.py) — what this GPU's dense products and
# streaming bandwidth really reach, and where the fixed workload's projection shapes sit between them.
# No checkpoint is loaded; --shapes is a summary_tokens.json of tools/pi05_tokens.sh.
# With the partition library and the SM witness of tools/build.sh, the main products are also captured under TPC
# masks and timed per quota (libsmctrl stream masks, as the block graphs are).
# Usage: pi05_bounds.sh --shapes SUMMARY_TOKENS_JSON --out DIR [--iters N]
# A timing run: tools/run_locked.sh <log> tools/pi05_bounds.sh ...
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

exec "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/bounds_run.py" "$@" \
  --smctrl "$ROOT/third_party/libsmctrl/libsmctrl.so" \
  --witness "$ROOT/build/libsmid_witness.so"
