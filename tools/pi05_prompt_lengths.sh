#!/usr/bin/env bash
# Task book §1.1: how long the prompt of the fixed workload is, for the contract checkpoint whose prompt
# carries the discretized state (pi05/prompt_lengths.py). CPU only — the tokenizer and nothing of the model —
# so it takes no clock lock. Usage: pi05_prompt_lengths.sh --out FILE [--samples N]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

exec "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/prompt_lengths.py" "$@" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model"
