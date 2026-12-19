#!/usr/bin/env bash
# Block graphs of one π0.5 inference on the board, with the contract checkpoint (see pi05_contract.sh).
# Usage: pi05_blocks.sh <check|quota> [blocks_run.py options, e.g. --out DIR --iters N]
# Token layout: --layout contract by default (561 positions — the layout the experiments run in since 2026-12-10);
# --layout openpi is 968 positions, 561 live, what every number before that day was taken in.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

exec "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/blocks_run.py" "$@" \
  --checkpoint "$ROOT/assets/vlash_pi05_libero_async5" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model" \
  --openpi-src "$ROOT/third_party/openpi/src" \
  --smctrl "$ROOT/third_party/libsmctrl/libsmctrl.so" \
  --witness "$ROOT/build/libsmid_witness.so"
