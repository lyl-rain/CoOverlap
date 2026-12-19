// C launchers for the probe kernels, so Python (pi05/partition.py) can run them on a torch stream — also
// inside a CUDA graph capture — to see which SMs a masked capture really uses, and to start streams together.
#include <cuda_runtime.h>

extern "C" {
__global__ void smid_sweep(unsigned int* seen, long long iters);  // smid_kernel.cu
__global__ void spin_gate(long long delay_ns);  // start_gate.cu

// smid_sweep on `stream`: seen[smid] becomes non-zero for every SM the grid ran on.
// Returns the CUDA error of the launch, so that a launch that did not happen is not mistaken for "no SM seen".
int launch_smid_sweep(unsigned int* seen, long long iters, int blocks, int threads, void* stream) {
    smid_sweep<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(seen, iters);
    return static_cast<int>(cudaGetLastError());
}

// spin_gate on `stream`: holds it for delay_ns nanoseconds.
int launch_spin_gate(long long delay_ns, void* stream) {
    spin_gate<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(delay_ns);
    return static_cast<int>(cudaGetLastError());
}
}
