// Probe kernels shared by the partition acceptance tests.
// Also compiled on its own to a cubin (tools/build.sh), so the same code can be launched
// from inside a green context through the driver API.

// Marks seen[smid] once per iteration; seen ends up non-zero for every SM the grid was scheduled on.
extern "C" __global__ void smid_sweep(unsigned int* seen, long long iters) {
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    for (long long i = 0; i < iters; ++i) seen[smid] = (unsigned int)(i + 1);
}

// The same loop, plus per-block (smid, first-iteration time, last-iteration time) in trace[3*b .. 3*b+2].
extern "C" __global__ void smid_trace(unsigned int* seen, unsigned long long* trace, long long iters) {
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) : : "memory");
    for (long long i = 0; i < iters; ++i) seen[smid] = (unsigned int)(i + 1);
    unsigned long long t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) : : "memory");
    if (threadIdx.x == 0) {
        unsigned long long* slot = trace + 3 * blockIdx.x;
        slot[0] = smid;
        slot[1] = t0;
        slot[2] = t1;
    }
}

// Register-resident dependent FMA chain: a compute-bound stand-in for the quota-response timing.
extern "C" __global__ void fma_burn(float* sink, long long iters) {
    float a = 1.0f + threadIdx.x * 1e-7f, b = 1.0000001f, c = 0.9999999f;
    for (long long i = 0; i < iters; ++i) {
        a = fmaf(a, b, c);
        b = fmaf(b, c, a);
    }
    if (a == 12345.0f) sink[0] = a + b;  // never true; keeps the chain observable
}
