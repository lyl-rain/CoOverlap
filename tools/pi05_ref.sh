#!/usr/bin/env bash
# Reference π0.5 inference on the board, with the fixed workload's paths.
# Usage: pi05_ref.sh <check|bench> [pi05_ref.py options, e.g. --out DIR --iters N]
# Checkpoint: openpi's pi05_libero_pytorch (10 actions), unless COOVERLAP_CHECKPOINT names another
# (tools/pi05_contract.sh sets the contract one).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

exec "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/pi05_ref.py" "$@" \
  --checkpoint "${COOVERLAP_CHECKPOINT:-$ROOT/assets/pi05_libero_pytorch}" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model" \
  --openpi-src "$ROOT/third_party/openpi/src"
