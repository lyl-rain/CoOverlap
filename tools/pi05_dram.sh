#!/usr/bin/env bash
# The DRAM throughput of every block alone on the full GPU and under TPC masks (pi05/dram_cells.py), recorded by
# nsys's SoC metrics and read by pi05/dram_nsys.py, with the contract checkpoint (see pi05_contract.sh):
#   pi05_dram.sh <report, without suffix> [dram_cells.py options, e.g. --out DIR --block-layers 3,2,3,2,3,2,3 --iters 20]
# Leaves <report>.nsys-rep; "nsys export --type sqlite -o <report>.sqlite <report>.nsys-rep" makes what the reader
# takes. The profiler is on, so nothing here is a performance number; the run goes through tools/run_locked.sh
# only so that the clocks are the locked ones while the counters are read.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
REPORT=$1; shift

exec nsys profile -o "$REPORT" --force-overwrite true --soc-metrics=true --trace nvtx,cuda \
  "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/dram_cells.py" "$@" \
  --checkpoint "$ROOT/assets/vlash_pi05_libero_async5" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model" \
  --openpi-src "$ROOT/third_party/openpi/src" \
  --smctrl "$ROOT/third_party/libsmctrl/libsmctrl.so" \
  --witness "$ROOT/build/libsmid_witness.so"
