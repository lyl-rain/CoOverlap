#!/usr/bin/env bash
# Builds build/libctx_helpers.so on the Orin: CUDA Green Contexts for Python (pi05/greenctx.py), through the
# driver API. Runs as lyl; nothing here needs root.
# Separate from tools/build.sh on purpose: that script's outputs are what every timed run loads and were not
# touched for these (2026-12-11). ARCH is sm_87 on both Jetsons of the project.
set -euo pipefail

CUDA=${CUDA_HOME:-/usr/local/cuda}
ARCH=${ARCH:-sm_87}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/build"

"$CUDA/bin/nvcc" -O3 -arch=$ARCH -shared -Xcompiler -fPIC -cudart shared -o "$ROOT/build/libctx_helpers.so" \
    "$ROOT/probe/ctx_helpers.cu" -lcuda -Xlinker -rpath -Xlinker "$CUDA/lib64"

echo "built: $ROOT/build/libctx_helpers.so"
