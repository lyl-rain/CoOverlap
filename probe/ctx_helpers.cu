// A helper for Python that build/libsmid_witness.so does not carry. That library is loaded by every timed
// run of the project, so it is left as it is; this one is built by tools/build_ctx_helpers.sh into
// build/libctx_helpers.so.
//
// CUDA Green Contexts: the board's second SM / TPC control path (task book §1.3, §5.3), next to libsmctrl's
//    TPC masks. The same driver calls as probe/greenctx_probe.cu (modes pure, streams, pair, graph), with which
//    their behaviour was measured on this board (results/20261209-greenctx-acceptance): a green context of n SMs
//    runs on SMs {0 .. n-1}; made as a split, its complement is a second context on {n .. 15}. One call here makes
//    both halves of a split, each with one non-blocking stream.
// (A second part of 2026-12-11 — launchers for an execution probe that reads, beside a load, on which SMs it ran —
// was tried and dropped: a cuBLAS GEMM block takes nearly the whole register file of its SM, so probe blocks and
// the load's blocks displace each other and the dispatcher decides which waits; the probe either saw nothing or
// starved the load. The GPU's own counters, read with Nsight Compute (pi05/counters_run.py), are the evidence
// for library kernels. The attempt is kept in results/20261211-s53-compat/attic.)

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

char g_error[256];

// -> the driver's code, after saying which call failed and how
int failed(const char* what, CUresult r) {
    const char* text = nullptr;
    cuGetErrorString(r, &text);
    snprintf(g_error, sizeof g_error, "%s: %s [CUresult %d]", what, text ? text : "?", (int)r);
    return (int)r;
}

using Handle = unsigned long long;

Handle h(void* p) { return (Handle)(uintptr_t)p; }

// One green context on an already-split SM resource, with one non-blocking stream.
int green_on(const CUdevResource& part, CUdevice dev, Handle* ctx, Handle* stream, unsigned int* granted) {
    CUdevResource res = part;  // cuDevResourceGenerateDesc takes a mutable resource
    CUdevResourceDesc desc = nullptr;
    CUresult r = cuDevResourceGenerateDesc(&desc, &res, 1);
    if (r != CUDA_SUCCESS) return failed("cuDevResourceGenerateDesc", r);
    CUgreenCtx made = nullptr;
    r = cuGreenCtxCreate(&made, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
    if (r != CUDA_SUCCESS) return failed("cuGreenCtxCreate", r);
    CUdevResource got{};
    if (cuGreenCtxGetDevResource(made, &got, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
        got.type == CU_DEV_RESOURCE_TYPE_SM)
        *granted = got.sm.smCount;
    CUstream s = nullptr;
    r = cuGreenCtxStreamCreate(&s, made, CU_STREAM_NON_BLOCKING, 0);
    if (r != CUDA_SUCCESS) {
        const int code = failed("cuGreenCtxStreamCreate", r);
        cuGreenCtxDestroy(made);
        return code;
    }
    *ctx = h(made);
    *stream = h(s);
    return 0;
}

}  // namespace

extern "C" {

const char* cx_last_error() { return g_error; }

// The SMs of device 0 and the smallest partition its driver carves: smCount and minSmPartitionSize of the
// device's SM resource.
int cx_device_sms(unsigned int* sm_count, unsigned int* smallest) {
    CUdevice dev = 0;
    CUresult r = cuDeviceGet(&dev, 0);
    if (r != CUDA_SUCCESS) return failed("cuDeviceGet", r);
    CUcontext ctx = nullptr;
    r = cuCtxGetCurrent(&ctx);
    if (r != CUDA_SUCCESS) return failed("cuCtxGetCurrent", r);
    if (!ctx) {  // as probe/greenctx_probe.cu: the primary context comes up before anything is asked of it
        r = cuDevicePrimaryCtxRetain(&ctx, dev);
        if (r != CUDA_SUCCESS) return failed("cuDevicePrimaryCtxRetain", r);
    }
    CUdevResource full{};
    r = cuCtxGetDevResource(ctx, &full, CU_DEV_RESOURCE_TYPE_SM);
    if (r != CUDA_SUCCESS) return failed("cuCtxGetDevResource", r);
    *sm_count = full.sm.smCount;
    *smallest = full.sm.minSmPartitionSize;
    return 0;
}

// Splits device 0's SMs into the lowest `low_sms` and the rest, each as a green context with one stream.
// The calling thread's current context must be the primary one (any CUDA runtime call sees to that).
// -> 0; else the driver's code, and nothing is left behind.
int cx_green_split(unsigned int low_sms, Handle* low_ctx, Handle* low_stream, unsigned int* low_granted,
                   Handle* high_ctx, Handle* high_stream, unsigned int* high_granted) {
    CUdevice dev = 0;
    CUresult r = cuDeviceGet(&dev, 0);
    if (r != CUDA_SUCCESS) return failed("cuDeviceGet", r);
    CUcontext primary = nullptr;
    r = cuCtxGetCurrent(&primary);
    if (r != CUDA_SUCCESS) return failed("cuCtxGetCurrent", r);
    if (!primary) {
        r = cuDevicePrimaryCtxRetain(&primary, dev);
        if (r != CUDA_SUCCESS) return failed("cuDevicePrimaryCtxRetain", r);
    }
    CUdevResource full{}, low{}, high{};
    r = cuCtxGetDevResource(primary, &full, CU_DEV_RESOURCE_TYPE_SM);
    if (r != CUDA_SUCCESS) return failed("cuCtxGetDevResource", r);
    unsigned int count = 1;
    r = cuDevSmResourceSplitByCount(&low, &count, &full, &high, 0, low_sms);
    if (r != CUDA_SUCCESS) return failed("cuDevSmResourceSplitByCount", r);
    if (low.type != CU_DEV_RESOURCE_TYPE_SM || high.type != CU_DEV_RESOURCE_TYPE_SM) return failed(
        "cuDevSmResourceSplitByCount", CUDA_ERROR_INVALID_VALUE);
    int code = green_on(low, dev, low_ctx, low_stream, low_granted);
    if (code) return code;
    code = green_on(high, dev, high_ctx, high_stream, high_granted);
    if (code) {
        CUstream s = (CUstream)(uintptr_t)*low_stream;
        if (s) cuStreamDestroy(s);
        cuGreenCtxDestroy((CUgreenCtx)(uintptr_t)*low_ctx);
        *low_ctx = *low_stream = 0;
    }
    return code;
}

// Both contexts of a split and their streams, in the reverse of the order they were made.
int cx_green_split_destroy(Handle low_ctx, Handle low_stream, Handle high_ctx, Handle high_stream) {
    int code = 0;
    CUresult r;
    if (high_stream) { r = cuStreamDestroy((CUstream)(uintptr_t)high_stream); if (r != CUDA_SUCCESS) code = failed("cuStreamDestroy", r); }
    if (high_ctx) { r = cuGreenCtxDestroy((CUgreenCtx)(uintptr_t)high_ctx); if (r != CUDA_SUCCESS && !code) code = failed("cuGreenCtxDestroy", r); }
    if (low_stream) { r = cuStreamDestroy((CUstream)(uintptr_t)low_stream); if (r != CUDA_SUCCESS && !code) code = failed("cuStreamDestroy", r); }
    if (low_ctx) { r = cuGreenCtxDestroy((CUgreenCtx)(uintptr_t)low_ctx); if (r != CUDA_SUCCESS && !code) code = failed("cuGreenCtxDestroy", r); }
    return code;
}

}  // extern "C"
