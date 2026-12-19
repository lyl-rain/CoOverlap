#!/usr/bin/env bash
# π0.5 through FlashRT on the board, with the fixed workload's paths.
# Usage: flashrt_ref.sh <check|bench> [flashrt_ref.py options, e.g. --out DIR --iters N]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

export PYTHONPATH="$ROOT/third_party/FlashRT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1   # keep the FlashRT copy exactly as it was copied
exec "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/flashrt_ref.py" "$@" \
  --checkpoint "$ROOT/assets/vlash_pi05_libero_async5" \
  --flashrt "$ROOT/third_party/FlashRT" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model"
