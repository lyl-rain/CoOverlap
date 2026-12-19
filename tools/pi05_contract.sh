#!/usr/bin/env bash
# Reference π0.5 inference on the board with the project's contract checkpoint (vlash_pi05_libero_async5:
# 50 actions, 10 denoise steps, BF16, two views, the robot state rendered into a 49-token prompt).
# tools/pi05_ref.sh without this wrapper runs openpi's 10-action checkpoint instead, as a cross-check.
# Usage: pi05_contract.sh <check|bench> [pi05_ref.py options, e.g. --out DIR --iters N --mask-dtype bf16]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

export COOVERLAP_CHECKPOINT="$ROOT/assets/vlash_pi05_libero_async5"
# --seed 41 before the caller's options: the same synthetic observation (and the same drawn noise) as the
# FlashRT runs of this workload; a --seed of the caller overrides it.
exec "$ROOT/tools/pi05_ref.sh" --seed 41 "$@"
