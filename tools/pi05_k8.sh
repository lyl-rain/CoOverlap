#!/usr/bin/env bash
# Serial control cycles of a chunked VLM refresh on the block graphs, contract checkpoint (see pi05_contract.sh):
# one Expert job then one VLM sub-block per cycle — the task book's §1.1 numbers on this board.
# Usage: pi05_k8.sh [k8_serial.py options, e.g. --out DIR --block-layers 3,2,3,2,3,2,3 --steps 10,2 --refreshes N]
# Timed runs: tools/run_locked.sh <log> tools/pi05_k8.sh --out DIR ...
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

exec "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/k8_serial.py" "$@" \
  --checkpoint "$ROOT/assets/vlash_pi05_libero_async5" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model" \
  --openpi-src "$ROOT/third_party/openpi/src"
