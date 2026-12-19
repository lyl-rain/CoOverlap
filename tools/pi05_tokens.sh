#!/usr/bin/env bash
# Task book §1.1: the token counts of the fixed workload, queried from the model and its input
# (pi05/tokens_run.py), with the contract checkpoint (see pi05_contract.sh). Not a timing run.
# Usage: pi05_tokens.sh --out DIR
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

exec "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/tokens_run.py" "$@" \
  --checkpoint "$ROOT/assets/vlash_pi05_libero_async5" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model" \
  --openpi-src "$ROOT/third_party/openpi/src" \
  --flashrt "$ROOT/third_party/FlashRT"
