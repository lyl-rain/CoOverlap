#!/usr/bin/env bash
# Period replay of one chunked VLM refresh under a fixed period clock, contract checkpoint (see pi05_contract.sh):
# every period an Expert job, then the next VLM sub-block, released by a fixed clock — the task book's §2.2 numbers
# on this board (period response, violations, VLM progress, k, refresh ready time).
# Usage: pi05_replay.sh [replay_run.py options, e.g. --out DIR --period-ms 180,185 --refreshes 250]
# Timed runs: tools/run_locked.sh <log> tools/pi05_replay.sh --out DIR --period-ms 180
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

exec "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/replay_run.py" "$@" \
  --checkpoint "$ROOT/assets/vlash_pi05_libero_async5" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model" \
  --openpi-src "$ROOT/third_party/openpi/src"
