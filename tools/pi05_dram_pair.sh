#!/usr/bin/env bash
# The DRAM throughput of the Expert unit beside one VLM sub-block (pi05/dram_pair.py: the pair tool's fixed-partition
# cells), recorded by nsys's SoC metrics and read by pi05/dram_nsys.py, with the contract checkpoint (see
# pi05_contract.sh):
#   pi05_dram_pair.sh <report, without suffix> [dram_pair.py options, e.g. --out DIR --expert-steps 10
#                    --groups 'siglip;pg0;pg1;pg2;pg3;pg4;pg5;pg6' --vlm-tpcs 1,2,3,4,5,6,7 --iters 10 --warmup 2]
# Leaves <report>.nsys-rep; "nsys export --type sqlite -o <report>.sqlite <report>.nsys-rep" makes what the reader
# takes. The profiler is on, so nothing here is a performance number; the run goes through tools/run_locked.sh
# only so that the clocks are the locked ones while the counters are read. CUPTI needs the debug group.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
REPORT=$1; shift

exec nsys profile -o "$REPORT" --force-overwrite true --soc-metrics=true --trace nvtx,cuda \
  "$HOME/jetson-torch-env/bin/python" "$ROOT/pi05/dram_pair.py" "$@" \
  --checkpoint "$ROOT/assets/vlash_pi05_libero_async5" \
  --tokenizer "$HOME/assets/paligemma-3b-pt-224/tokenizer.model" \
  --openpi-src "$ROOT/third_party/openpi/src" \
  --smctrl "$ROOT/third_party/libsmctrl/libsmctrl.so" \
  --witness "$ROOT/build/libsmid_witness.so"
