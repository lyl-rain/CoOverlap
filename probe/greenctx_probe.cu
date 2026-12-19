// Partition acceptance probe for the CoOverlap Orin board (JetPack 7.2 / CUDA 13.2).
//
// Proves, separately and with evidence, what the task book requires before any co-execution work:
//   info    which SM quotas this GPU's driver accepts, with and without SM co-scheduling constraints
//   pure    a green context limits where its own kernels run (driver API only, nothing shared)
//   streams a green-context stream used from the primary context still limits SMs (the integration path)
//   idle    whether an idle green context still keeps its SMs away from normal streams
//   corun   a limited stream and a normal stream really execute at the same time, and on which SMs
//   pair    one split, two complementary green contexts (a "VLM" share and an "Expert" share)
//   graph   whether the quota follows capture time or launch time for CUDA Graphs
//   return  after a chunk boundary, where the next chunk can run and what each choice costs
//   cost    CPU cost of creating and destroying a green context
//   timing  quota response of a store-heavy sweep, an FMA chain and cuBLAS GEMMs
// The same questions are put to libsmctrl (TPC masks on ordinary streams; a set bit disables a TPC):
//   smctrl-info | smctrl-global | smctrl-next | smctrl-stream | smctrl-corun | smctrl-graph | smctrl-timing
//
// Usage: greenctx_probe [mode ...] [--cubin PATH] [--csv PATH] [--quotas a,b,..] [--blocks N]
//                        [--threads N] [--reps N] [--target-ms X]
// Modes are meant to be run one process each, so a sticky CUDA error in one mode cannot poison the next.

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "libsmctrl.h"

#include "smid_kernel.cu"

namespace {

constexpr int kMaxSm = 256;
constexpr unsigned int kFine = CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING;

struct Quota {
    unsigned int n, flags;
};

struct Opts {
    bool any = false, info = false, pure = false, streams = false, idle = false, corun = false, pair = false;
    bool graph = false, ret = false, cost = false, timing = false;
    bool smInfo = false, smGlobal = false, smNext = false, smStream = false, smCorun = false, smGraph = false,
         smTiming = false, smOffset = false, anySm = false;
    int smConfig = 0;  // smctrl-stream: run only this trial (1-4); 0 = all in order
    std::string cubin = "build/smid_kernel.cubin", csv, quotas, maskOff;
    int blocks = 4096, threads = 128, reps = 5;
    double targetMs = 12.0;
} g;

struct Timing {
    double minMs = 0, medMs = 0;
    int mhz = 0;
};

unsigned int* g_seen = nullptr;  // sweep scratch in primary-context memory
unsigned int* g_seen2 = nullptr;
float* g_sink = nullptr;
std::vector<Quota> g_quotas;
std::ofstream g_csv;

// ---------- error helpers (expected failures are reported, not fatal) ----------

std::string drvErr(CUresult r) {
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    char code[32];
    snprintf(code, sizeof code, "CUresult %d", (int)r);
    return s ? std::string(s) + " [" + code + "]" : code;
}

std::string rtErr(cudaError_t e) {
    char code[32];
    snprintf(code, sizeof code, "cudaError %d", (int)e);
    return std::string(cudaGetErrorString(e)) + " [" + code + "]";
}

std::string blasErr(cublasStatus_t s) {
    const char* n = cublasGetStatusName(s);
    return n ? n : "cublasStatus " + std::to_string((int)s);
}

[[noreturn]] void fatal(const std::string& what, const std::string& err) {
    fprintf(stderr, "fatal: %s: %s\n", what.c_str(), err.c_str());
    exit(2);
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) fatal(#x, rtErr(e_)); } while (0)
#define DK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) fatal(#x, drvErr(r_)); } while (0)
#define BK(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) fatal(#x, blasErr(s_)); } while (0)

int gpuFreqMHz() {
    std::ifstream f("/sys/class/devfreq/17000000.gpu/cur_freq");
    long long hz = 0;
    if (!(f >> hz)) return 0;
    return (int)(hz / 1000000);
}

std::string fmtSet(const std::vector<int>& v) {
    std::string s = "{";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "}";
}

// ---------- green contexts ----------

struct Green {
    Quota q{0, 0};
    unsigned int granted = 0;
    CUgreenCtx gctx = nullptr;
    CUcontext ctx = nullptr;      // from cuCtxFromGreenCtx
    CUstream gstream = nullptr;   // cuGreenCtxStreamCreate
    CUstream cstream = nullptr;   // cuStreamCreate while the green context is current
    std::string note;
};

std::string splitSm(const CUdevResource& full, unsigned int n, unsigned int flags, CUdevResource& part,
                    CUdevResource& rem) {
    part = CUdevResource{};
    rem = CUdevResource{};
    unsigned int nb = 1;
    CUresult r = cuDevSmResourceSplitByCount(&part, &nb, &full, &rem, flags, n);
    if (r != CUDA_SUCCESS) return "split refused: " + drvErr(r);
    if (part.type != CU_DEV_RESOURCE_TYPE_SM) return "split returned an invalid resource";
    return "";
}

// Quota sizes the driver carves out exactly (part == n) under the given split flags.
std::vector<unsigned int> accepted(const CUdevResource& full, unsigned int flags) {
    std::vector<unsigned int> q;
    CUdevResource part, rem;
    for (unsigned int n = 1; n <= full.sm.smCount; ++n)
        if (splitSm(full, n, flags, part, rem).empty() && part.sm.smCount == n) q.push_back(n);
    return q;
}

// Green context from an already-split SM resource, plus both kinds of stream; failures land in g.note.
void greenFromResource(CUdevice dev, const CUdevResource& part, Quota q, Green& g) {
    g.q = q;
    CUdevResource res = part;  // cuDevResourceGenerateDesc takes a mutable resource pointer
    CUdevResourceDesc desc = nullptr;
    DK(cuDevResourceGenerateDesc(&desc, &res, 1));
    CUresult r = cuGreenCtxCreate(&g.gctx, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
    if (r != CUDA_SUCCESS) {
        g.note = "cuGreenCtxCreate: " + drvErr(r);
        return;
    }
    CUdevResource got{};
    if (cuGreenCtxGetDevResource(g.gctx, &got, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
        got.type == CU_DEV_RESOURCE_TYPE_SM)
        g.granted = got.sm.smCount;
    r = cuGreenCtxStreamCreate(&g.gstream, g.gctx, CU_STREAM_NON_BLOCKING, 0);
    if (r != CUDA_SUCCESS) g.note += "cuGreenCtxStreamCreate: " + drvErr(r) + "; ";
    r = cuCtxFromGreenCtx(&g.ctx, g.gctx);
    if (r != CUDA_SUCCESS) {
        g.note += "cuCtxFromGreenCtx: " + drvErr(r) + "; ";
    } else {
        CUcontext prev = nullptr;
        DK(cuCtxGetCurrent(&prev));
        DK(cuCtxSetCurrent(g.ctx));
        r = cuStreamCreate(&g.cstream, CU_STREAM_NON_BLOCKING);
        DK(cuCtxSetCurrent(prev));
        if (r != CUDA_SUCCESS) g.note += "cuStreamCreate(green ctx): " + drvErr(r) + "; ";
    }
}

// Carves q.n SMs out of `full` and builds a green context on them.
bool makeGreen(const CUdevResource& full, CUdevice dev, const Quota& q, Green& g) {
    CUdevResource part, rem;
    g.note = splitSm(full, q.n, q.flags, part, rem);
    if (!g.note.empty()) return false;
    greenFromResource(dev, part, q, g);
    return true;
}

void dropGreen(Green& g) {
    if (g.cstream) cuStreamDestroy(g.cstream);
    if (g.gstream) cuStreamDestroy(g.gstream);
    if (g.gctx) cuGreenCtxDestroy(g.gctx);
    g = Green{};
}

// ---------- measurements through the runtime API ----------

std::vector<int> readSeen(const unsigned int* dseen) {
    unsigned int h[kMaxSm];
    CK(cudaMemcpy(h, dseen, sizeof h, cudaMemcpyDeviceToHost));
    std::vector<int> ids;
    for (int i = 0; i < kMaxSm; ++i)
        if (h[i]) ids.push_back(i);
    return ids;
}

// Launches smid_sweep on s; false (with err) if the driver rejects it. The scratch buffer is cleared
// synchronously beforehand, so nothing but the kernel itself is ever queued on the stream under test.
bool sweepOn(cudaStream_t s, long long iters, std::vector<int>& ids, std::string& err) {
    cudaGetLastError();
    cudaError_t e = cudaMemset(g_seen, 0, kMaxSm * sizeof(unsigned int));
    if (e == cudaSuccess) {
        smid_sweep<<<g.blocks, g.threads, 0, s>>>(g_seen, iters);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = rtErr(e);
        return false;
    }
    ids = readSeen(g_seen);
    return true;
}

// Warm-up launches, then `reps` event-timed launches of launch(s) on stream s.
template <typename Launch>
Timing measure(cudaStream_t s, int warm, int reps, Launch launch, std::string& err) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < warm; ++i) launch(s);
    cudaError_t e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) e = cudaGetLastError();
    Timing t;
    if (e == cudaSuccess) {
        std::vector<float> ms(reps);
        for (int i = 0; i < reps && e == cudaSuccess; ++i) {
            CK(cudaEventRecord(a, s));
            launch(s);
            CK(cudaEventRecord(b, s));
            e = cudaEventSynchronize(b);
            if (e == cudaSuccess) CK(cudaEventElapsedTime(&ms[i], a, b));
        }
        if (e == cudaSuccess) {
            t.mhz = gpuFreqMHz();
            std::sort(ms.begin(), ms.end());
            t.minMs = ms.front();
            t.medMs = ms[reps / 2];
        }
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    if (e != cudaSuccess) err = rtErr(e);
    return t;
}

long long calibrateSweep(cudaStream_t s, long long probeIters) {
    std::string err;
    const Timing t = measure(
        s, 1, 1, [&](cudaStream_t st) { smid_sweep<<<g.blocks, g.threads, 0, st>>>(g_seen, probeIters); }, err);
    if (!err.empty() || t.minMs <= 0) fatal("calibrating smid_sweep", err.empty() ? "zero duration" : err);
    return std::max(8LL, (long long)(probeIters * g.targetMs / t.minMs));
}

long long calibrateFma(cudaStream_t s, long long probeIters) {
    std::string err;
    const Timing t = measure(
        s, 1, 1, [&](cudaStream_t st) { fma_burn<<<g.blocks, g.threads, 0, st>>>(g_sink, probeIters); }, err);
    if (!err.empty() || t.minMs <= 0) fatal("calibrating fma_burn", err.empty() ? "zero duration" : err);
    return std::max(8LL, (long long)(probeIters * g.targetMs / t.minMs));
}

void csvRow(const std::string& mode, const std::string& workload, const Quota& q, unsigned int granted, int seen,
            const Timing& t, const std::string& note) {
    if (!g_csv) return;
    char buf[512];
    snprintf(buf, sizeof buf, "%s,%s,%u,%u,%d,%.4f,%.4f,%d,%s\n", mode.c_str(), workload.c_str(), q.n, granted, seen,
             t.minMs, t.medMs, t.mhz, note.c_str());
    g_csv << buf;
}

// ---------- mode: info ----------

void modeInfo(CUdevice dev, const CUdevResource& full) {
    char name[256];
    DK(cuDeviceGetName(name, sizeof name, dev));
    int major = 0, minor = 0;
    DK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    DK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    printf("[info] device 0: %s, cc %d.%d, gpu_mhz=%d\n", name, major, minor, gpuFreqMHz());
    printf("[info] SM resource: smCount=%u minSmPartitionSize=%u smCoscheduledAlignment=%u flags=0x%x\n",
           full.sm.smCount, full.sm.minSmPartitionSize, full.sm.smCoscheduledAlignment, full.sm.flags);
    // Accepted quota sizes: "n:part+remainder" per n, "n:no" when the driver refuses the split.
    for (unsigned int flags : {0u, kFine}) {
        std::string line, firstRefusal;
        CUdevResource part, rem;
        for (unsigned int n = 1; n <= full.sm.smCount; ++n) {
            const std::string e = splitSm(full, n, flags, part, rem);
            char cell[64];
            if (!e.empty()) {
                snprintf(cell, sizeof cell, " %u:no", n);
                if (firstRefusal.empty()) firstRefusal = e;
            } else {
                snprintf(cell, sizeof cell, " %u:%u+%u", n, part.sm.smCount,
                         rem.type == CU_DEV_RESOURCE_TYPE_SM ? rem.sm.smCount : 0u);
            }
            line += cell;
        }
        printf("[info] split%s (n:part+remainder):%s\n", flags & kFine ? " IGNORE_SM_COSCHEDULING" : "",
               line.c_str());
        if (!firstRefusal.empty()) printf("[info]   first refusal: %s\n", firstRefusal.c_str());
    }
}

// ---------- mode: pure ----------

std::vector<int> idsFromHost(const unsigned int* h) {
    std::vector<int> ids;
    for (int i = 0; i < kMaxSm; ++i)
        if (h[i]) ids.push_back(i);
    return ids;
}

// Everything inside the green context: its memory, its module, its stream, driver API only.
void modePure(CUdevice dev, CUcontext pctx, const CUdevResource& full, long long iters) {
    CUmodule mod;
    CUresult r = cuModuleLoad(&mod, g.cubin.c_str());
    if (r != CUDA_SUCCESS) fatal("cuModuleLoad(" + g.cubin + ")", drvErr(r));
    CUfunction fn;
    DK(cuModuleGetFunction(&fn, mod, "smid_sweep"));

    // Reference: the same driver-API launch in the primary context.
    {
        CUdeviceptr dseen = 0;
        CUstream s;
        DK(cuMemAlloc(&dseen, kMaxSm * sizeof(unsigned int)));
        DK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
        DK(cuMemsetD32Async(dseen, 0, kMaxSm, s));
        void* args[] = {&dseen, &iters};
        DK(cuLaunchKernel(fn, g.blocks, 1, 1, g.threads, 1, 1, 0, s, args, nullptr));
        DK(cuStreamSynchronize(s));
        unsigned int h[kMaxSm];
        DK(cuMemcpyDtoH(h, dseen, sizeof h));
        const std::vector<int> ids = idsFromHost(h);
        printf("[pure] primary context: SMs=%s (%zu)\n", fmtSet(ids).c_str(), ids.size());
        DK(cuStreamDestroy(s));
        DK(cuMemFree(dseen));
    }

    for (const Quota& q : g_quotas) {
        Green gn;
        if (!makeGreen(full, dev, q, gn)) {
            printf("[pure] quota=%u: %s\n", q.n, gn.note.c_str());
            dropGreen(gn);
            continue;
        }
        if (!gn.ctx || !gn.gstream) {
            printf("[pure] quota=%u: unusable green context (%s)\n", q.n, gn.note.c_str());
            dropGreen(gn);
            continue;
        }
        DK(cuCtxSetCurrent(gn.ctx));
        CUdeviceptr dseen = 0;
        DK(cuMemAlloc(&dseen, kMaxSm * sizeof(unsigned int)));
        DK(cuMemsetD32Async(dseen, 0, kMaxSm, gn.gstream));
        void* args[] = {&dseen, &iters};
        DK(cuLaunchKernel(fn, g.blocks, 1, 1, g.threads, 1, 1, 0, gn.gstream, args, nullptr));
        DK(cuStreamSynchronize(gn.gstream));
        unsigned int h[kMaxSm];
        DK(cuMemcpyDtoH(h, dseen, sizeof h));
        const std::vector<int> ids = idsFromHost(h);
        printf("[pure] quota=%u granted=%u flags=0x%x: SMs=%s (%zu)\n", q.n, gn.granted, q.flags,
               fmtSet(ids).c_str(), ids.size());
        DK(cuMemFree(dseen));
        DK(cuCtxSetCurrent(pctx));
        dropGreen(gn);
    }
    DK(cuModuleUnload(mod));
}

// ---------- mode: streams ----------

void modeStreams(CUdevice dev, const CUdevResource& full, long long iters) {
    cudaStream_t normal;
    CK(cudaStreamCreateWithFlags(&normal, cudaStreamNonBlocking));
    std::vector<int> ids;
    std::string err;
    if (sweepOn(normal, iters, ids, err))
        printf("[streams] normal stream: SMs=%s (%zu)\n", fmtSet(ids).c_str(), ids.size());
    else
        printf("[streams] normal stream: FAILED %s\n", err.c_str());

    for (const Quota& q : g_quotas) {
        Green gn;
        if (!makeGreen(full, dev, q, gn)) {
            printf("[streams] quota=%u: %s\n", q.n, gn.note.c_str());
            dropGreen(gn);
            continue;
        }
        printf("[streams] quota=%u granted=%u flags=0x%x%s%s\n", q.n, gn.granted, q.flags,
               gn.note.empty() ? "" : " note: ", gn.note.c_str());
        const std::pair<const char*, CUstream> cases[] = {
            {"cuGreenCtxStreamCreate", gn.gstream}, {"cuStreamCreate(green ctx)", gn.cstream}};
        for (const auto& c : cases) {
            if (!c.second) continue;
            if (sweepOn((cudaStream_t)c.second, iters, ids, err))
                printf("[streams]   %-25s SMs=%s (%zu)\n", c.first, fmtSet(ids).c_str(), ids.size());
            else
                printf("[streams]   %-25s FAILED: %s\n", c.first, err.c_str());
        }
        dropGreen(gn);
    }
    CK(cudaStreamDestroy(normal));
}

// ---------- mode: idle ----------

// Does an idle green context keep its SMs away from normal streams? Decides whether handing SMs back
// at a chunk boundary needs the green context destroyed.
void modeIdle(CUdevice dev, const CUdevResource& full, long long iters) {
    cudaStream_t normal;
    CK(cudaStreamCreateWithFlags(&normal, cudaStreamNonBlocking));
    std::vector<int> ids;
    std::string err;
    if (sweepOn(normal, iters, ids, err))
        printf("[idle] no green context: normal stream SMs=%s (%zu)\n", fmtSet(ids).c_str(), ids.size());
    for (const Quota& q : g_quotas) {
        if (q.n >= full.sm.smCount) continue;  // nothing would be left for the normal stream
        Green gn;
        if (!makeGreen(full, dev, q, gn)) {
            printf("[idle] quota=%u: %s\n", q.n, gn.note.c_str());
            dropGreen(gn);
            continue;
        }
        if (sweepOn(normal, iters, ids, err))
            printf("[idle] idle green ctx quota=%u granted=%u: normal stream SMs=%s (%zu)\n", q.n, gn.granted,
                   fmtSet(ids).c_str(), ids.size());
        else
            printf("[idle] idle green ctx quota=%u: normal stream FAILED %s\n", q.n, err.c_str());
        dropGreen(gn);
    }
    CK(cudaStreamDestroy(normal));
}

// ---------- mode: corun ----------

struct Span {
    std::vector<int> ids;
    unsigned long long t0 = ~0ull, t1 = 0;
    std::vector<double> busyMs;  // union of block intervals per SM
    double spanMs() const { return ids.empty() ? 0.0 : (t1 - t0) / 1e6; }
};

Span analyzeTrace(const unsigned long long* h, int blocks) {
    std::vector<std::vector<std::pair<unsigned long long, unsigned long long>>> iv(kMaxSm);
    Span s;
    s.busyMs.assign(kMaxSm, 0.0);
    for (int b = 0; b < blocks; ++b) {
        const unsigned long long sm = h[3 * b], a = h[3 * b + 1], z = h[3 * b + 2];
        if (a == 0 || z < a || sm >= (unsigned long long)kMaxSm) continue;
        iv[sm].push_back({a, z});
        s.t0 = std::min(s.t0, a);
        s.t1 = std::max(s.t1, z);
    }
    for (int sm = 0; sm < kMaxSm; ++sm) {
        if (iv[sm].empty()) continue;
        s.ids.push_back(sm);
        std::sort(iv[sm].begin(), iv[sm].end());
        unsigned long long busy = 0, end = 0;
        bool open = false;
        for (const auto& p : iv[sm]) {
            if (!open || p.first > end) {
                busy += p.second - p.first;
                end = p.second;
                open = true;
            } else if (p.second > end) {
                busy += p.second - end;
                end = p.second;
            }
        }
        s.busyMs[sm] = busy / 1e6;
    }
    return s;
}

// Alone vs together: spans, how much of B ran inside A's window, and which SMs each side used.
void printSpans(const char* tag, const Span& aAlone, const Span& bAlone, const Span& aT, const Span& bT) {
    const unsigned long long ov0 = std::max(aT.t0, bT.t0), ov1 = std::min(aT.t1, bT.t1);
    const double ovMs = ov1 > ov0 ? (ov1 - ov0) / 1e6 : 0.0;
    const double bShare = bT.spanMs() > 0 ? ovMs / bT.spanMs() : 0.0;
    std::vector<int> both, all;
    std::set_intersection(aT.ids.begin(), aT.ids.end(), bT.ids.begin(), bT.ids.end(), std::back_inserter(both));
    std::set_union(aT.ids.begin(), aT.ids.end(), bT.ids.begin(), bT.ids.end(), std::back_inserter(all));
    printf("[%s]   A alone: span=%.2f ms, SMs=%s (%zu)\n", tag, aAlone.spanMs(), fmtSet(aAlone.ids).c_str(),
           aAlone.ids.size());
    printf("[%s]   B alone: span=%.2f ms, SMs=%s (%zu)\n", tag, bAlone.spanMs(), fmtSet(bAlone.ids).c_str(),
           bAlone.ids.size());
    printf("[%s]   together: A span=%.2f ms (x%.2f vs alone), B span=%.2f ms (x%.2f vs alone)\n", tag, aT.spanMs(),
           aAlone.spanMs() > 0 ? aT.spanMs() / aAlone.spanMs() : 0.0, bT.spanMs(),
           bAlone.spanMs() > 0 ? bT.spanMs() / bAlone.spanMs() : 0.0);
    printf("[%s]   B's window inside A's window: %.2f ms of %.2f ms (%.0f%%)\n", tag, ovMs, bT.spanMs(),
           100.0 * bShare);
    printf("[%s]   SMs used by both A and B: %s (%zu of A's %zu)\n", tag, fmtSet(both).c_str(), both.size(),
           aT.ids.size());
    for (int sm : all)
        printf("[%s]     sm=%2d  A_busy=%7.2f ms  B_busy=%7.2f ms\n", tag, sm, aT.busyMs[sm], bT.busyMs[sm]);
}

void traceOn(cudaStream_t s, unsigned int* seen, unsigned long long* tr, long long iters) {
    CK(cudaMemsetAsync(tr, 0, (size_t)g.blocks * 3 * sizeof(unsigned long long), s));
    smid_trace<<<g.blocks, g.threads, 0, s>>>(seen, tr, iters);
}

// A = the long "VLM" job on a limited green stream, B = the short "Expert" job on a normal stream.
void modeCorun(CUdevice dev, const CUdevResource& full, long long itersA, long long itersB) {
    const size_t bytes = (size_t)g.blocks * 3 * sizeof(unsigned long long);
    unsigned long long *dTrA, *dTrB;
    CK(cudaMalloc(&dTrA, bytes));
    CK(cudaMalloc(&dTrB, bytes));
    std::vector<unsigned long long> hA(bytes / 8), hB(bytes / 8);
    cudaStream_t normal;
    CK(cudaStreamCreateWithFlags(&normal, cudaStreamNonBlocking));

    traceOn(normal, g_seen2, dTrB, itersB);
    CK(cudaStreamSynchronize(normal));
    CK(cudaMemcpy(hB.data(), dTrB, bytes, cudaMemcpyDeviceToHost));
    const Span bAlone = analyzeTrace(hB.data(), g.blocks);
    printf("[corun] B alone on a normal stream: span=%.2f ms, SMs=%s (%zu)\n", bAlone.spanMs(),
           fmtSet(bAlone.ids).c_str(), bAlone.ids.size());

    for (const Quota& q : g_quotas) {
        Green gn;
        if (!makeGreen(full, dev, q, gn) || !gn.gstream) {
            printf("[corun] quota=%u: unusable (%s)\n", q.n, gn.note.c_str());
            dropGreen(gn);
            continue;
        }
        const cudaStream_t a = (cudaStream_t)gn.gstream;
        traceOn(a, g_seen, dTrA, itersA);
        CK(cudaStreamSynchronize(a));
        CK(cudaMemcpy(hA.data(), dTrA, bytes, cudaMemcpyDeviceToHost));
        const Span aAlone = analyzeTrace(hA.data(), g.blocks);

        traceOn(a, g_seen, dTrA, itersA);
        traceOn(normal, g_seen2, dTrB, itersB);
        CK(cudaStreamSynchronize(a));
        CK(cudaStreamSynchronize(normal));
        CK(cudaGetLastError());
        CK(cudaMemcpy(hA.data(), dTrA, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hB.data(), dTrB, bytes, cudaMemcpyDeviceToHost));
        const Span aT = analyzeTrace(hA.data(), g.blocks), bT = analyzeTrace(hB.data(), g.blocks);

        printf("[corun] quota=%u granted=%u flags=0x%x (A iters=%lld, B iters=%lld)\n", q.n, gn.granted, q.flags,
               itersA, itersB);
        printSpans("corun", aAlone, bAlone, aT, bT);
        dropGreen(gn);
    }
    CK(cudaStreamDestroy(normal));
    CK(cudaFree(dTrA));
    CK(cudaFree(dTrB));
}

// ---------- mode: pair ----------

// One split, two green contexts: a large "VLM" share and the complementary "Expert" share.
void modePair(CUdevice dev, const CUdevResource& full, long long itersA, long long itersB) {
    const size_t bytes = (size_t)g.blocks * 3 * sizeof(unsigned long long);
    unsigned long long *dTrA, *dTrB;
    CK(cudaMalloc(&dTrA, bytes));
    CK(cudaMalloc(&dTrB, bytes));
    std::vector<unsigned long long> hA(bytes / 8), hB(bytes / 8);
    std::vector<int> ids;
    std::string err;

    for (unsigned int a : {12u, 8u}) {
        CUdevResource part, rem;
        const std::string e = splitSm(full, a, 0, part, rem);
        if (!e.empty() || rem.type != CU_DEV_RESOURCE_TYPE_SM) {
            printf("[pair] split %u: %s\n", a, e.empty() ? "no remainder resource" : e.c_str());
            continue;
        }
        Green ga, gb;
        greenFromResource(dev, part, {part.sm.smCount, 0u}, ga);
        greenFromResource(dev, rem, {rem.sm.smCount, 0u}, gb);
        if (!ga.gstream || !gb.gstream) {
            printf("[pair] split %u: unusable (%s | %s)\n", a, ga.note.c_str(), gb.note.c_str());
            dropGreen(ga);
            dropGreen(gb);
            continue;
        }
        printf("[pair] split %u + %u: created %u + %u SMs (A iters=%lld, B iters=%lld)\n", part.sm.smCount,
               rem.sm.smCount, ga.granted, gb.granted, itersA, itersB);
        const cudaStream_t sa = (cudaStream_t)ga.gstream, sb = (cudaStream_t)gb.gstream;
        if (sweepOn(sa, itersA, ids, err))
            printf("[pair]   VLM share stream alone: SMs=%s (%zu)\n", fmtSet(ids).c_str(), ids.size());
        if (sweepOn(sb, itersA, ids, err))
            printf("[pair]   Expert share stream alone: SMs=%s (%zu)\n", fmtSet(ids).c_str(), ids.size());

        traceOn(sa, g_seen, dTrA, itersA);
        CK(cudaStreamSynchronize(sa));
        CK(cudaMemcpy(hA.data(), dTrA, bytes, cudaMemcpyDeviceToHost));
        const Span aAlone = analyzeTrace(hA.data(), g.blocks);
        traceOn(sb, g_seen2, dTrB, itersB);
        CK(cudaStreamSynchronize(sb));
        CK(cudaMemcpy(hB.data(), dTrB, bytes, cudaMemcpyDeviceToHost));
        const Span bAlone = analyzeTrace(hB.data(), g.blocks);
        traceOn(sa, g_seen, dTrA, itersA);
        traceOn(sb, g_seen2, dTrB, itersB);
        CK(cudaStreamSynchronize(sa));
        CK(cudaStreamSynchronize(sb));
        CK(cudaGetLastError());
        CK(cudaMemcpy(hA.data(), dTrA, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hB.data(), dTrB, bytes, cudaMemcpyDeviceToHost));
        printSpans("pair", aAlone, bAlone, analyzeTrace(hA.data(), g.blocks),
                   analyzeTrace(hB.data(), g.blocks));
        dropGreen(ga);
        dropGreen(gb);
    }
    CK(cudaFree(dTrA));
    CK(cudaFree(dTrB));
}

// ---------- mode: graph ----------

bool captureSweepGraph(cudaStream_t cap, int nodes, long long itersPerNode, cudaGraph_t* graph) {
    cudaGetLastError();
    cudaError_t e = cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal);
    if (e == cudaSuccess) {
        for (int i = 0; i < nodes; ++i) smid_sweep<<<g.blocks, g.threads, 0, cap>>>(g_seen, itersPerNode);
        e = cudaGetLastError();
        if (e == cudaSuccess)
            e = cudaStreamEndCapture(cap, graph);
        else
            (void)cudaStreamEndCapture(cap, graph);  // leave capture mode before reporting
    }
    if (e != cudaSuccess) {
        printf("[graph]   capture failed: %s\n", rtErr(e).c_str());
        return false;
    }
    return true;
}

void launchGraphOn(const char* label, cudaGraphExec_t exec, cudaStream_t s) {
    cudaGetLastError();
    cudaError_t e = cudaMemsetAsync(g_seen, 0, kMaxSm * sizeof(unsigned int), s);
    if (e == cudaSuccess) e = cudaGraphLaunch(exec, s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) e = cudaGetLastError();
    if (e != cudaSuccess) {
        printf("[graph]   launch %s: FAILED %s\n", label, rtErr(e).c_str());
        return;
    }
    const std::vector<int> ids = readSeen(g_seen);
    printf("[graph]   launch %s: SMs=%s (%zu)\n", label, fmtSet(ids).c_str(), ids.size());
}

void modeGraph(CUdevice dev, const CUdevResource& full, long long sweepIters) {
    const int nodes = 8;
    const long long perNode = std::max(8LL, sweepIters / nodes);
    cudaStream_t normal;
    CK(cudaStreamCreateWithFlags(&normal, cudaStreamNonBlocking));
    for (const Quota& q : g_quotas) {
        Green gn;
        if (!makeGreen(full, dev, q, gn) || !gn.gstream) {
            printf("[graph] quota=%u: unusable (%s)\n", q.n, gn.note.c_str());
            dropGreen(gn);
            continue;
        }
        const cudaStream_t green = (cudaStream_t)gn.gstream;
        printf("[graph] quota=%u granted=%u flags=0x%x, graph of %d sequential sweep nodes\n", q.n, gn.granted,
               q.flags, nodes);
        const std::pair<const char*, cudaStream_t> captures[] = {{"green", green}, {"normal", normal}};
        for (const auto& cap : captures) {
            cudaGraph_t graph = nullptr;
            if (!captureSweepGraph(cap.second, nodes, perNode, &graph)) continue;
            cudaGraphExec_t exec = nullptr;
            cudaError_t e = cudaGraphInstantiate(&exec, graph, 0);
            if (e != cudaSuccess) {
                printf("[graph]   instantiate (capture=%s): FAILED %s\n", cap.first, rtErr(e).c_str());
                cudaGraphDestroy(graph);
                continue;
            }
            const std::pair<const char*, cudaStream_t> launches[] = {{"green", green}, {"normal", normal}};
            for (const auto& l : launches) {
                char label[64];
                snprintf(label, sizeof label, "(capture=%s) on %s stream", cap.first, l.first);
                launchGraphOn(label, exec, l.second);
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }
        dropGreen(gn);
    }
    CK(cudaStreamDestroy(normal));
}

// ---------- mode: return ----------

// The chunk-boundary decision: a VLM chunk ran on a limited stream and the Expert is done. Where can
// the next chunk go, and what does each choice cost? One row per option; times are for one sweep chunk.
void modeReturn(CUdevice dev, const CUdevResource& full, long long iters) {
    cudaStream_t normal;
    CK(cudaStreamCreateWithFlags(&normal, cudaStreamNonBlocking));
    std::vector<int> ids;
    std::string err;
    auto chunk = [&](cudaStream_t s) { smid_sweep<<<g.blocks, g.threads, 0, s>>>(g_seen, iters); };
    auto row = [&](unsigned int quota, const char* where, cudaStream_t s) {
        const Timing t = measure(s, 2, g.reps, chunk, err);
        if (!sweepOn(s, iters, ids, err)) return;
        printf("[return]   %-6u %-28s %9.3f %8d  SMs=%s (%zu)\n", quota, where, t.minMs, t.mhz,
               fmtSet(ids).c_str(), ids.size());
    };
    printf("[return] next chunk after the boundary (sweep, min of %d runs)\n", g.reps);
    printf("[return]   %-6s %-28s %9s %8s\n", "quota", "where", "min_ms", "gpu_MHz");
    row(full.sm.smCount, "normal stream, no green ctx", normal);
    for (const Quota& q : g_quotas) {
        Green gn;
        if (!makeGreen(full, dev, q, gn) || !gn.gstream) {
            printf("[return] quota=%u: unusable (%s)\n", q.n, gn.note.c_str());
            dropGreen(gn);
            continue;
        }
        if (q.n < full.sm.smCount) {
            row(q.n, "green stream again", (cudaStream_t)gn.gstream);
            row(q.n, "normal stream, ctx alive", normal);
        }
        dropGreen(gn);
        row(q.n, "normal stream, ctx destroyed", normal);
    }
    CK(cudaStreamDestroy(normal));
}

// ---------- mode: cost ----------

// CPU cost of taking SMs away (create) and handing them back (destroy) through a green context.
void modeCost(CUdevice dev, const CUdevResource& full) {
    const int trials = 50;
    printf("[cost] green context + 2 streams, create and destroy CPU time in us, %d trials\n", trials);
    printf("[cost]   %-6s %11s %11s %11s %11s\n", "quota", "create_min", "create_med", "destroy_min", "destroy_med");
    for (unsigned int n : {2u, 4u, 8u, 12u}) {
        if (n > full.sm.smCount) continue;
        std::vector<double> create, destroy;
        for (int i = 0; i < trials; ++i) {
            Green gn;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = makeGreen(full, dev, {n, 0u}, gn);
            const auto t1 = std::chrono::steady_clock::now();
            const std::string note = gn.note;
            dropGreen(gn);
            const auto t2 = std::chrono::steady_clock::now();
            if (!ok) {
                printf("[cost]   quota=%u: %s\n", n, note.c_str());
                break;
            }
            create.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            destroy.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
        }
        if (create.empty()) continue;
        const double cmin = *std::min_element(create.begin(), create.end());
        const double dmin = *std::min_element(destroy.begin(), destroy.end());
        std::sort(create.begin(), create.end());
        std::sort(destroy.begin(), destroy.end());
        printf("[cost]   %-6u %11.1f %11.1f %11.1f %11.1f\n", n, cmin, create[create.size() / 2], dmin,
               destroy[destroy.size() / 2]);
    }
}

// ---------- mode: timing ----------

struct Gemm {
    const char* name;
    int n;
    cudaDataType type;
    void *A = nullptr, *B = nullptr, *C = nullptr;
    std::vector<float> ref;
    float refMax = 0.f;
};

static unsigned short f2bf(float x) {  // float -> bfloat16, round to nearest even
    unsigned int u;
    memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

void initGemm(Gemm& g) {
    const size_t n2 = (size_t)g.n * g.n, esz = g.type == CUDA_R_32F ? 4 : 2;
    CK(cudaMalloc(&g.A, n2 * esz));
    CK(cudaMalloc(&g.B, n2 * esz));
    CK(cudaMalloc(&g.C, n2 * esz));
    std::vector<unsigned char> h(n2 * esz);
    unsigned int seed = 12345u;
    for (int which = 0; which < 2; ++which) {
        for (size_t i = 0; i < n2; ++i) {
            seed = seed * 1664525u + 1013904223u;
            const float v = (int)(seed >> 8) % 2001 / 32000.f - 0.03125f;
            if (esz == 4) {
                memcpy(&h[4 * i], &v, 4);
            } else {
                const unsigned short b = f2bf(v);
                memcpy(&h[2 * i], &b, 2);
            }
        }
        CK(cudaMemcpy(which ? g.B : g.A, h.data(), h.size(), cudaMemcpyHostToDevice));
    }
}

// Row-major C = A*B through the column-major BLAS interface (operands swapped).
void runGemm(cublasHandle_t h, Gemm& g) {
    const float alpha = 1.f, beta = 0.f;
    if (g.type == CUDA_R_32F)
        BK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, g.n, g.n, g.n, &alpha, (const float*)g.B, g.n,
                       (const float*)g.A, g.n, &beta, (float*)g.C, g.n));
    else
        BK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, g.n, g.n, g.n, &alpha, g.B, g.type, g.n, g.A, g.type, g.n,
                        &beta, g.C, g.type, g.n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

std::vector<float> readGemm(const Gemm& g) {
    const size_t n2 = (size_t)g.n * g.n, esz = g.type == CUDA_R_32F ? 4 : 2;
    std::vector<unsigned char> h(n2 * esz);
    CK(cudaMemcpy(h.data(), g.C, h.size(), cudaMemcpyDeviceToHost));
    std::vector<float> v(n2);
    for (size_t i = 0; i < n2; ++i) {
        if (esz == 4) {
            memcpy(&v[i], &h[4 * i], 4);
        } else {
            const unsigned int u = (unsigned int)(h[2 * i] | (h[2 * i + 1] << 8)) << 16;
            memcpy(&v[i], &u, 4);
        }
    }
    return v;
}

void snapshotRef(Gemm& g) {
    g.ref = readGemm(g);
    for (float v : g.ref) g.refMax = std::max(g.refMax, std::fabs(v));
}

// Largest |C - Cref| relative to max |Cref| of the latest run.
float gemmDiff(const Gemm& g) {
    const std::vector<float> v = readGemm(g);
    float d = 0.f;
    for (size_t i = 0; i < v.size(); ++i) d = std::max(d, std::fabs(v[i] - g.ref[i]));
    return g.refMax > 0.f ? d / g.refMax : d;
}

struct Row {
    Quota q{0, 0};
    unsigned int granted = 0;
    int seen = -1;
    Timing t;
    std::string note;
};

void printTable(const char* name, const std::vector<Row>& rows) {
    printf("\n[timing] %s  (min of %d runs after 2 warm-ups; ideal = full x SMs/granted)\n", name, g.reps);
    printf("[timing]   %-5s %-7s %-7s %9s %9s %9s %8s %-7s %s\n", "quota", "granted", "sm_seen", "min_ms", "med_ms",
           "ideal_ms", "T/Tideal", "gpu_MHz", "note");
    for (const Row& r : rows) {
        const Row& f = rows[0];
        const double ideal = f.t.minMs > 0 ? f.t.minMs * f.granted / std::max(1u, r.granted) : 0.0;
        const double ratio = ideal > 0 && r.t.minMs > 0 ? r.t.minMs / ideal : 0.0;
        printf("[timing]   %-5u %-7u %-7s %9.3f %9.3f %9.3f %8.2f %-7d %s\n", r.q.n, r.granted,
               r.seen < 0 ? "-" : std::to_string(r.seen).c_str(), r.t.minMs, r.t.medMs, ideal, ratio, r.t.mhz,
               r.note.c_str());
        csvRow("timing", name, r.q, r.granted, r.seen, r.t, r.note);
    }
}

using Work = std::pair<const char*, std::function<void(cudaStream_t)>>;

// The four timed workloads; keeps the cuBLAS handle and GEMM buffers alive.
struct Workloads {
    cublasHandle_t bh;
    Gemm gf{"cublas_sgemm_fp32_2048", 2048, CUDA_R_32F}, gh{"cublas_gemmex_bf16_4096", 4096, CUDA_R_16BF};
    std::vector<Work> works;

    Workloads(long long sweepIters, long long fmaIters) {
        BK(cublasCreate(&bh));
        initGemm(gf);
        initGemm(gh);
        works = {
            {"smid_sweep", [sweepIters](cudaStream_t s) { smid_sweep<<<g.blocks, g.threads, 0, s>>>(g_seen, sweepIters); }},
            {"fma_burn", [fmaIters](cudaStream_t s) { fma_burn<<<g.blocks, g.threads, 0, s>>>(g_sink, fmaIters); }},
            {gf.name, [this](cudaStream_t s) { BK(cublasSetStream(bh, s)); runGemm(bh, gf); }},
            {gh.name, [this](cudaStream_t s) { BK(cublasSetStream(bh, s)); runGemm(bh, gh); }},
        };
    }
    ~Workloads() { cublasDestroy(bh); }
};

// One timed row per workload on stream s, appended to table; the sweep row also reports the SMs it saw.
// `reference` snapshots the GEMM outputs instead of comparing against them.
void measureAll(const std::vector<Work>& works, cudaStream_t s,
                Quota q, unsigned int granted, long long sweepIters, bool reference, Gemm& gf, Gemm& gh,
                std::vector<std::vector<Row>>& table) {
    std::vector<int> ids;
    std::string err;
    for (size_t w = 0; w < works.size(); ++w) {
        Row row;
        row.q = q;
        row.granted = granted;
        if (w == 0 && sweepOn(s, sweepIters, ids, err)) row.seen = (int)ids.size();
        row.t = measure(s, 2, g.reps, works[w].second, err);
        if (!err.empty()) row.note = err;
        if (w >= 2 && err.empty()) {
            Gemm& g = w == 2 ? gf : gh;
            if (reference) {
                snapshotRef(g);
                row.note = "reference";
            } else {
                char note[48];
                snprintf(note, sizeof note, "maxdiff=%.1e", gemmDiff(g));
                row.note = note;
            }
        }
        table[w].push_back(row);
    }
}

void modeTiming(CUdevice dev, const CUdevResource& full, long long sweepIters, long long fmaIters) {
    Workloads set(sweepIters, fmaIters);
    std::vector<std::vector<Row>> table(set.works.size());
    cudaStream_t normal;
    CK(cudaStreamCreateWithFlags(&normal, cudaStreamNonBlocking));
    measureAll(set.works, normal, {full.sm.smCount, 0u}, full.sm.smCount, sweepIters, true, set.gf, set.gh, table);
    for (const Quota& q : g_quotas) {
        Green gn;
        if (!makeGreen(full, dev, q, gn) || !gn.gstream) {
            Row bad;
            bad.q = q;
            bad.note = "unusable: " + gn.note;
            for (auto& rows : table) rows.push_back(bad);
            dropGreen(gn);
            continue;
        }
        measureAll(set.works, (cudaStream_t)gn.gstream, q, gn.granted, sweepIters, false, set.gf, set.gh, table);
        dropGreen(gn);
    }
    for (size_t w = 0; w < set.works.size(); ++w) printTable(set.works[w].first, table[w]);
    CK(cudaStreamDestroy(normal));
}

// ======================== libsmctrl ========================
// libsmctrl masks TPCs on ordinary streams; in its masks a SET bit means the TPC is DISABLED.
// Stream masking has no CUDA 13.x entry upstream, so these modes need --mask-off (or a patched build).

uint32_t g_tpcs = 0;  // TPCs on this GPU, two SMs each

// Mask that leaves exactly the TPCs in `enabled` switched on.
uint64_t tpcMask(uint64_t enabled) { return ((1ull << g_tpcs) - 1) & ~enabled; }

void modeSmInfo() {
    printf("[smctrl-info] %u TPCs, %u SMs per TPC\n", g_tpcs, g_tpcs ? 16 / g_tpcs : 0);
}

void modeSmGlobal(long long iters) {
    const std::pair<const char*, uint64_t> cases[] = {
        {"TPC 0", 1ull << 0}, {"TPCs 0-3", 0xFull}, {"TPC 7 only", 1ull << 7}, {"TPCs 4-7", 0xF0ull}};
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<int> ids;
    std::string err;
    for (const auto& c : cases) {
        libsmctrl_set_global_mask(tpcMask(c.second));
        if (sweepOn(s, iters, ids, err))
            printf("[smctrl-global] enabled %-11s: SMs=%s (%zu)\n", c.first, fmtSet(ids).c_str(), ids.size());
        else
            printf("[smctrl-global] enabled %-11s: FAILED %s\n", c.first, err.c_str());
    }
    libsmctrl_set_global_mask(0);
    if (sweepOn(s, iters, ids, err))
        printf("[smctrl-global] mask cleared      : SMs=%s (%zu)\n", fmtSet(ids).c_str(), ids.size());
    CK(cudaStreamDestroy(s));
}

void modeSmNext(long long iters) {
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<int> ids;
    std::string err;
    libsmctrl_set_next_mask(tpcMask(1));
    if (sweepOn(s, iters, ids, err))
        printf("[smctrl-next] launch after set_next_mask(TPC 0): SMs=%s (%zu)\n", fmtSet(ids).c_str(), ids.size());
    if (sweepOn(s, iters, ids, err))
        printf("[smctrl-next] following launch, no new mask : SMs=%s (%zu)\n", fmtSet(ids).c_str(), ids.size());
    CK(cudaStreamDestroy(s));
}

// libsmctrl's own test masks a blocking stream that has already run a kernel, and afterwards queues
// nothing but kernels on it. One trial per combination of those three choices.
void maskedStreamTrial(const char* tag, bool blocking, bool warmUp, const std::pair<const char*, uint64_t>* cases,
                       int nCases, long long iters) {
    cudaStream_t s;
    if (blocking)
        CK(cudaStreamCreate(&s));
    else
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<int> ids;
    std::string err;
    if (warmUp && !sweepOn(s, std::max(8LL, iters / 16), ids, err)) {
        printf("[smctrl-stream] %-34s warm-up launch: FAILED %s\n", tag, err.c_str());
        return;
    }
    // Two spellings of "leave only these TPCs on": disable only the 8 TPCs that exist, or all 64 bits
    // the way libsmctrl's own test does (non-existent TPCs marked disabled too).
    for (int i = 0; i < nCases; ++i) {
        const std::pair<const char*, uint64_t> spellings[] = {{"existing TPCs", tpcMask(cases[i].second)},
                                                              {"full 64 bits", ~cases[i].second}};
        bool ok = false;
        for (const auto& sp : spellings) {
            libsmctrl_set_stream_mask(s, sp.second);
            if (sweepOn(s, iters, ids, err)) {
                printf("[smctrl-stream] %-34s enabled %-11s (%s): SMs=%s (%zu)\n", tag, cases[i].first, sp.first,
                       fmtSet(ids).c_str(), ids.size());
                ok = true;
                break;
            }
            printf("[smctrl-stream] %-34s enabled %-11s (%s): FAILED %s\n", tag, cases[i].first, sp.first,
                   err.c_str());
        }
        if (!ok) return;
    }
    const std::pair<const char*, uint64_t> clears[] = {{"existing TPCs", 0ull}, {"full 64 bits", ~0ull}};
    for (const auto& c : clears) {
        libsmctrl_set_stream_mask(s, c.second);
        if (sweepOn(s, iters, ids, err)) {
            printf("[smctrl-stream] %-34s cleared (%s, no TPC on): SMs=%s (%zu)\n", tag, c.first, fmtSet(ids).c_str(),
                   ids.size());
            break;
        }
    }
    printf("[smctrl-stream] %-34s cudaStreamDestroy: %s\n", tag, cudaGetErrorName(cudaStreamDestroy(s)));
}

// One masked launch after another for an offset scan (tools/scan_smctrl_offset.sh), one process per offset.
// PASS needs every launch to complete AND its sweep to run on exactly the SMs of the TPC the mask leaves on:
// TPC 0, then TPC 5 and TPC 7 (the first, the middle and the last of eight), so that the field patched is seen
// to follow the mask. (Until 2026-12-11 any two SMs passed the first launch: a wrong offset that confined the
// sweep elsewhere would have been taken.)
// libsmctrl's own test only looks at the output buffer, which stays zero when a masked launch fails
// asynchronously. Exits without CUDA teardown, because a stream with a wrong field patched may crash on cleanup.
void modeSmOffset(long long iters) {
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    std::vector<int> ids;
    std::string err;
    if (!sweepOn(s, std::max(8LL, iters / 16), ids, err)) {
        printf("[smctrl-offset] warm-up launch FAILED %s\n", err.c_str());
        _exit(2);
    }
    const unsigned perTpc = g_tpcs ? 16 / g_tpcs : 2;  // as modeSmInfo counts them
    const int alone[3] = {0, g_tpcs > 6 ? 5 : static_cast<int>(g_tpcs) / 2, static_cast<int>(g_tpcs) - 1};
    bool pass = true;
    for (int tpc : alone) {
        libsmctrl_set_stream_mask(s, ~(1ull << tpc));  // every TPC disabled except this one
        if (!sweepOn(s, iters, ids, err)) {
            printf("[smctrl-offset] TPC %d left on, masked launch FAILED %s\n", tpc, err.c_str());
            _exit(3);
        }
        std::vector<int> want;
        for (unsigned k = 0; k < perTpc; ++k) want.push_back(perTpc * tpc + k);
        const bool exact = ids == want;  // ids is sorted, as readSeen collects it
        printf("[smctrl-offset] TPC %d left on, masked launch %s: SMs=%s (%zu); TPC %d's SMs are %s\n", tpc,
               exact ? "PASS" : "NOT AS THE MASK SAYS", fmtSet(ids).c_str(), ids.size(), tpc, fmtSet(want).c_str());
        pass = pass && exact;
    }
    printf("[smctrl-offset] %s\n", pass ? "PASS: the offset is the mask field's" : "not this offset");
    _exit(pass ? 0 : 1);
}

void modeSmStream(long long iters) {
    const std::pair<const char*, uint64_t> cases[] = {
        {"TPC 0", 1ull << 0}, {"TPCs 0-3", 0xFull}, {"TPC 7 only", 1ull << 7}, {"TPC 5 only", 1ull << 5}};
    const struct {
        const char* tag;
        bool blocking, warmUp;
    } trials[] = {
        {"blocking stream, used before", true, true},
        {"non-blocking stream, used before", false, true},
        {"blocking stream, never used", true, false},
        {"non-blocking stream, never used", false, false},
    };
    for (int k = 0; k < 4; ++k) {
        if (g.smConfig && k + 1 != g.smConfig) continue;
        maskedStreamTrial(trials[k].tag, trials[k].blocking, trials[k].warmUp, cases, 4, iters);
    }
}

// A = the long "VLM" job on a masked stream, B = the short "Expert" job on an ordinary stream.
// Shows whether the ordinary stream stays off A's TPCs (as it does with green contexts) or roams freely.
void modeSmCorun(long long itersA, long long itersB) {
    const size_t bytes = (size_t)g.blocks * 3 * sizeof(unsigned long long);
    unsigned long long *dTrA, *dTrB;
    CK(cudaMalloc(&dTrA, bytes));
    CK(cudaMalloc(&dTrB, bytes));
    std::vector<unsigned long long> hA(bytes / 8), hB(bytes / 8);
    cudaStream_t a, normal;
    CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&normal, cudaStreamNonBlocking));

    traceOn(normal, g_seen2, dTrB, itersB);
    CK(cudaStreamSynchronize(normal));
    CK(cudaMemcpy(hB.data(), dTrB, bytes, cudaMemcpyDeviceToHost));
    const Span bAlone = analyzeTrace(hB.data(), g.blocks);
    printf("[smctrl-corun] B alone on an ordinary stream: span=%.2f ms, SMs=%s (%zu)\n", bAlone.spanMs(),
           fmtSet(bAlone.ids).c_str(), bAlone.ids.size());

    const std::pair<const char*, uint64_t> cases[] = {{"TPCs 0-1 (4 SMs)", 0x3ull}, {"TPCs 0-3 (8 SMs)", 0xFull}};
    for (const auto& c : cases) {
        libsmctrl_set_stream_mask(a, tpcMask(c.second));
        traceOn(a, g_seen, dTrA, itersA);
        CK(cudaStreamSynchronize(a));
        CK(cudaMemcpy(hA.data(), dTrA, bytes, cudaMemcpyDeviceToHost));
        const Span aAlone = analyzeTrace(hA.data(), g.blocks);
        traceOn(a, g_seen, dTrA, itersA);
        traceOn(normal, g_seen2, dTrB, itersB);
        CK(cudaStreamSynchronize(a));
        CK(cudaStreamSynchronize(normal));
        CK(cudaGetLastError());
        CK(cudaMemcpy(hA.data(), dTrA, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hB.data(), dTrB, bytes, cudaMemcpyDeviceToHost));
        printf("[smctrl-corun] stream A masked to %s (A iters=%lld, B iters=%lld)\n", c.first, itersA, itersB);
        printSpans("smctrl-corun", aAlone, bAlone, analyzeTrace(hA.data(), g.blocks),
                   analyzeTrace(hB.data(), g.blocks));
    }
    libsmctrl_set_stream_mask(a, 0);
    CK(cudaStreamDestroy(a));
    CK(cudaStreamDestroy(normal));
    CK(cudaFree(dTrA));
    CK(cudaFree(dTrB));
}

// Does a graph keep the mask of the stream it was captured on, or take the one it is launched on?
void modeSmGraph(long long sweepIters) {
    const int nodes = 8;
    const long long perNode = std::max(8LL, sweepIters / nodes);
    cudaStream_t a, normal;
    CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&normal, cudaStreamNonBlocking));
    const std::pair<const char*, cudaStream_t> streams[] = {{"masked", a}, {"ordinary", normal}};
    for (int maskedAtCapture : {1, 0}) {
        libsmctrl_set_stream_mask(a, maskedAtCapture ? tpcMask(0xF) : 0ull);
        printf("[smctrl-graph] stream A %s at capture time (graph of %d sweep nodes)\n",
               maskedAtCapture ? "masked to TPCs 0-3" : "unmasked", nodes);
        for (const auto& cap : streams) {
            cudaGraph_t graph = nullptr;
            if (!captureSweepGraph(cap.second, nodes, perNode, &graph)) continue;
            cudaGraphExec_t exec = nullptr;
            CK(cudaGraphInstantiate(&exec, graph, 0));
            // The mask at launch time is whatever stream A has now.
            libsmctrl_set_stream_mask(a, maskedAtCapture ? tpcMask(0xF) : tpcMask(0x3));
            char label[96];
            for (const auto& l : streams) {
                snprintf(label, sizeof label, "(capture=%s, A now %s) on %s stream", cap.first,
                         maskedAtCapture ? "TPCs 0-3" : "TPCs 0-1", l.first);
                launchGraphOn(label, exec, l.second);
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }
    }
    libsmctrl_set_stream_mask(a, 0);
    CK(cudaStreamDestroy(a));
    CK(cudaStreamDestroy(normal));
}

void modeSmTiming(long long sweepIters, long long fmaIters) {
    Workloads set(sweepIters, fmaIters);
    std::vector<std::vector<Row>> table(set.works.size());
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    // n = 0 is the unmasked stream; n > 0 keeps TPCs 0..n-1.
    for (uint32_t n = 0; n <= g_tpcs; ++n) {
        libsmctrl_set_stream_mask(s, n ? tpcMask((1ull << n) - 1) : 0ull);
        const unsigned int sms = n ? 2 * n : 2 * g_tpcs;
        measureAll(set.works, s, {sms, 0u}, sms, sweepIters, n == 0, set.gf, set.gh, table);
    }
    for (size_t w = 0; w < set.works.size(); ++w) printTable(set.works[w].first, table[w]);

    std::vector<double> streamUs, nextUs;
    for (int i = 0; i < 50; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        libsmctrl_set_stream_mask(s, tpcMask(0xF));
        const auto t1 = std::chrono::steady_clock::now();
        libsmctrl_set_next_mask(tpcMask(0xF));
        const auto t2 = std::chrono::steady_clock::now();
        streamUs.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        nextUs.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
    }
    std::sort(streamUs.begin(), streamUs.end());
    std::sort(nextUs.begin(), nextUs.end());
    printf("\n[smctrl-timing] CPU cost (50 calls): set_stream_mask min %.2f us, med %.2f us; set_next_mask min %.2f us,"
           " med %.2f us\n",
           streamUs.front(), streamUs[25], nextUs.front(), nextUs[25]);
    libsmctrl_set_stream_mask(s, 0);
    CK(cudaStreamDestroy(s));
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);  // keep results when a mode crashes later on
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) fatal("option " + a, "missing value");
            return argv[++i];
        };
        if (a == "--cubin") o.cubin = value();
        else if (a == "--csv") o.csv = value();
        else if (a == "--quotas") o.quotas = value();
        else if (a == "--mask-off") o.maskOff = value();
        else if (a == "--sm-config") o.smConfig = atoi(value().c_str());
        else if (a == "--blocks") o.blocks = atoi(value().c_str());
        else if (a == "--threads") o.threads = atoi(value().c_str());
        else if (a == "--reps") o.reps = atoi(value().c_str());
        else if (a == "--target-ms") o.targetMs = atof(value().c_str());
        else if (a == "info") o.info = o.any = true;
        else if (a == "pure") o.pure = o.any = true;
        else if (a == "streams") o.streams = o.any = true;
        else if (a == "idle") o.idle = o.any = true;
        else if (a == "corun") o.corun = o.any = true;
        else if (a == "pair") o.pair = o.any = true;
        else if (a == "graph") o.graph = o.any = true;
        else if (a == "return") o.ret = o.any = true;
        else if (a == "cost") o.cost = o.any = true;
        else if (a == "timing") o.timing = o.any = true;
        else if (a == "smctrl-offset") o.smOffset = o.any = o.anySm = true;
        else if (a == "smctrl-info") o.smInfo = o.any = o.anySm = true;
        else if (a == "smctrl-global") o.smGlobal = o.any = o.anySm = true;
        else if (a == "smctrl-next") o.smNext = o.any = o.anySm = true;
        else if (a == "smctrl-stream") o.smStream = o.any = o.anySm = true;
        else if (a == "smctrl-corun") o.smCorun = o.any = o.anySm = true;
        else if (a == "smctrl-graph") o.smGraph = o.any = o.anySm = true;
        else if (a == "smctrl-timing") o.smTiming = o.any = o.anySm = true;
        else fatal("argument " + a, "unknown mode or option");
    }
    if (!o.any)
        o.info = o.pure = o.streams = o.idle = o.corun = o.pair = o.graph = o.ret = o.cost = o.timing = true;
    // libsmctrl's stream masking reads this on every call; see tools/scan_smctrl_offset.sh.
    if (!o.maskOff.empty()) setenv("MASK_OFF", o.maskOff.c_str(), 1);
    g = o;
    if (!g.csv.empty()) {
        g_csv.open(g.csv, std::ios::trunc);
        g_csv << "mode,workload,quota,granted,sm_seen,min_ms,med_ms,gpu_mhz,note\n";
    }

    CK(cudaFree(0));  // bring up the primary context first, as cuGreenCtxCreate's docs advise
    CUdevice dev = 0;
    DK(cuDeviceGet(&dev, 0));
    CUcontext pctx = nullptr;
    DK(cuDevicePrimaryCtxRetain(&pctx, dev));
    DK(cuCtxSetCurrent(pctx));
    CUdevResource full{};
    CUresult r = cuCtxGetDevResource(pctx, &full, CU_DEV_RESOURCE_TYPE_SM);
    if (r != CUDA_SUCCESS) fatal("cuCtxGetDevResource", drvErr(r));
    CK(cudaMalloc(&g_seen, kMaxSm * sizeof(unsigned int)));
    CK(cudaMalloc(&g_seen2, kMaxSm * sizeof(unsigned int)));
    CK(cudaMalloc(&g_sink, sizeof(float)));

    if (g.info) modeInfo(dev, full);

    const std::vector<unsigned int> coarse = accepted(full, 0), fine = accepted(full, kFine);
    if (!g.quotas.empty()) {
        for (size_t pos = 0; pos < g.quotas.size();) {
            const size_t comma = g.quotas.find(',', pos);
            const std::string tok = g.quotas.substr(pos, comma == std::string::npos ? comma : comma - pos);
            if (!tok.empty()) g_quotas.push_back({(unsigned int)atoi(tok.c_str()), 0u});
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else {
        for (unsigned int n : coarse) g_quotas.push_back({n, 0u});
        // Also show the smallest quota only reachable when SM co-scheduling constraints are ignored.
        if (!fine.empty() && (coarse.empty() || fine.front() < coarse.front()))
            g_quotas.insert(g_quotas.begin(), {fine.front(), kFine});
    }
    std::string quotaList;
    for (const Quota& q : g_quotas)
        quotaList += " " + std::to_string(q.n) + (q.flags & kFine ? "(fine)" : "");
    printf("[quotas]%s\n", quotaList.c_str());
    if (g_quotas.empty()) {
        printf("[quotas] no SM quota is accepted on this GPU; nothing more to test\n");
        return 0;
    }

    if (g.smOffset) {
        if (int r = libsmctrl_get_tpc_info_cuda(&g_tpcs, 0)) fatal("libsmctrl_get_tpc_info_cuda", "error " + std::to_string(r));
        modeSmOffset(4000);
    }
    cudaStream_t ref;
    CK(cudaStreamCreateWithFlags(&ref, cudaStreamNonBlocking));
    const long long sweepIters = calibrateSweep(ref, 1000), fmaIters = calibrateFma(ref, 20000);
    CK(cudaStreamDestroy(ref));
    printf("[calib] grid=%dx%d, sweep iters=%lld, fma iters=%lld for ~%.0f ms on the full GPU, gpu_mhz=%d\n",
           g.blocks, g.threads, sweepIters, fmaIters, g.targetMs, gpuFreqMHz());

    if (g.pure) modePure(dev, pctx, full, sweepIters);
    if (g.streams) modeStreams(dev, full, sweepIters);
    if (g.idle) modeIdle(dev, full, sweepIters);
    if (g.corun) modeCorun(dev, full, sweepIters, std::max(8LL, sweepIters / 3));
    if (g.pair) modePair(dev, full, sweepIters, std::max(8LL, sweepIters / 3));
    if (g.graph) modeGraph(dev, full, sweepIters);
    if (g.ret) modeReturn(dev, full, sweepIters);
    if (g.cost) modeCost(dev, full);
    if (g.timing) modeTiming(dev, full, sweepIters, fmaIters);
    if (g.anySm) {
        if (int r = libsmctrl_get_tpc_info_cuda(&g_tpcs, 0)) fatal("libsmctrl_get_tpc_info_cuda", "error " + std::to_string(r));
        if (g.smInfo) modeSmInfo();
        if (g.smOffset) modeSmOffset(4000);
        if (g.smGlobal) modeSmGlobal(sweepIters);
        if (g.smNext) modeSmNext(sweepIters);
        if (g.smStream) modeSmStream(sweepIters);
        if (g.smCorun) modeSmCorun(sweepIters, std::max(8LL, sweepIters / 3));
        if (g.smGraph) modeSmGraph(sweepIters);
        if (g.smTiming) modeSmTiming(sweepIters, fmaIters);
    }
    printf("[done]\n");
    return 0;
}
