#!/usr/bin/env bash
# The block runners in one token layout (pi05/layout_run.py), with the contract checkpoint (see pi05_contract.sh):
#   pi05_layout.sh <check|quota> [--layout openpi|contract] [blocks_run.py options, e.g. --out DIR --iters N]
#   pi05_layout.sh pair [pair_run.py options, e.g. --out DIR --vlm-tpcs 2,4,6; its --layout, contract by default]
# "contract" computes 2 x 256 + 49 = 561 positions (what FlashRT runs for this checkpoint); "openpi" is what
# every number before 2026-12-10 was taken in, 3 x 256 + 200 = 968. pi05_blocks.sh and pi05_pair.sh default to
# contract since that day too. Timed runs go through tools/run_locked.sh.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

exec "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/layout_run.py" "$@" \
  --checkpoint "$ROOT/assets/vlash_pi05_libero_async5" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model" \
  --openpi-src "$ROOT/third_party/openpi/src" \
  --smctrl "$ROOT/third_party/libsmctrl/libsmctrl.so" \
  --witness "$ROOT/build/libsmid_witness.so"
