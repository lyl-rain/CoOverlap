// A start gate for measurements that begin on several streams at once (pi05/partition.py: StartGate).
// Compiled into build/libsmid_witness.so together with its C launcher, probe/smid_witness.cu.

// Holds its stream for delay_ns. Streams that wait on an event recorded behind it start together, however long
// the host took to enqueue their work — it enqueues them while the gate is closed, and nothing has to reach the
// GPU afterwards to open it. That is deliberate: the first version was opened by a kernel launched later, and in
// the first armed iteration of a process that kernel was not executed until the gate had opened by itself
// (2026-12-09, results/20261209-pair-smoke). Bounded by construction, so nothing can keep spinning on this
// shared board.
extern "C" __global__ void spin_gate(long long delay_ns) {
    unsigned long long t0, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) : : "memory");
    do {
        __nanosleep(500);  // sm_70+
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) : : "memory");
    } while (now - t0 < (unsigned long long)delay_ns);
}
