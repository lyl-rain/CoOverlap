#!/usr/bin/env bash
# Builds the partition probes on the Orin. Runs as lyl; nothing here needs root.
set -euo pipefail

CUDA=${CUDA_HOME:-/usr/local/cuda}
ARCH=sm_87
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SMCTRL=$ROOT/third_party/libsmctrl
mkdir -p "$ROOT/build"

# The cubin lets the same kernels be loaded from inside a green context via the driver API.
"$CUDA/bin/nvcc" -cubin -O3 -arch=$ARCH -o "$ROOT/build/smid_kernel.cubin" "$ROOT/probe/smid_kernel.cu"

# The probe kernels behind C launchers, for Python (pi05/partition.py): a torch stream can be handed in, so
# they can be recorded into a block's CUDA graph to show which SMs that graph ran on; and the start gate
# holds streams until a measurement's work is enqueued.
"$CUDA/bin/nvcc" -O3 -arch=$ARCH -shared -Xcompiler -fPIC -cudart shared -o "$ROOT/build/libsmid_witness.so" \
    "$ROOT/probe/smid_kernel.cu" "$ROOT/probe/start_gate.cu" "$ROOT/probe/smid_witness.cu" \
    -Xlinker -rpath -Xlinker "$CUDA/lib64"

# libsmctrl (upstream clone) provides the TPC masks on ordinary streams behind the smctrl-* modes.
# Stream masking has no CUDA 13.x entry upstream, so the offset found on this board is carried as a patch.
if ! grep -q CU_13_2_MASK_OFF_JETSON "$SMCTRL/libsmctrl.c"; then
  git -C "$SMCTRL" apply "$ROOT/third_party-patches/libsmctrl-cuda-13.2-jetson-stream-mask-offset.patch"
fi
make -C "$SMCTRL" libsmctrl.a NVCC="$CUDA/bin/nvcc -arch=$ARCH" > "$ROOT/build/libsmctrl-build.log" 2>&1 || {
  cat "$ROOT/build/libsmctrl-build.log"
  exit 1
}
# The same library as a .so for Python. Always rebuilt: an older libsmctrl.so from before the patch would
# silently mask the wrong place (that is upstream's false positive at 0x518/0x52c).
make -B -C "$SMCTRL" libsmctrl.so >> "$ROOT/build/libsmctrl-build.log" 2>&1 || {
  cat "$ROOT/build/libsmctrl-build.log"
  exit 1
}

"$CUDA/bin/nvcc" -O3 -std=c++17 -arch=$ARCH -I"$ROOT/probe" -I"$SMCTRL" -o "$ROOT/build/greenctx_probe" \
    "$ROOT/probe/greenctx_probe.cu" -lcuda -lcublas -L"$CUDA/lib64" -L"$SMCTRL" -l:libsmctrl.a \
    -Xlinker -rpath -Xlinker "$CUDA/lib64"

echo "built: $ROOT/build/greenctx_probe, $ROOT/build/smid_kernel.cubin, $ROOT/build/libsmid_witness.so, $SMCTRL/libsmctrl.so"
