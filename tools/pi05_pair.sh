#!/usr/bin/env bash
# §1.2 of the task book on the block graphs: one Expert unit beside one VLM sub-block group, in the executions
# serial / dual stream / fixed partition / return at the boundary. Contract checkpoint (see pi05_contract.sh).
# Usage: pi05_pair.sh [pair_run.py options, e.g. --out DIR --iters N --vlm-tpcs N --expert-steps N]
# Token layout: --layout contract by default (561 positions — the layout the experiments run in since 2026-12-10);
# --layout openpi is 968 positions, 561 live, what every number before that day was taken in.
# Timed runs: tools/run_locked.sh <log> tools/pi05_pair.sh --out DIR ...
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

exec "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/pair_run.py" "$@" \
  --checkpoint "$ROOT/assets/vlash_pi05_libero_async5" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model" \
  --openpi-src "$ROOT/third_party/openpi/src" \
  --smctrl "$ROOT/third_party/libsmctrl/libsmctrl.so" \
  --witness "$ROOT/build/libsmid_witness.so"
