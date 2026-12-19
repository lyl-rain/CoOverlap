"""SM partitioning for the block graphs, from Python.

libsmctrl (third_party/libsmctrl/libsmctrl.so, with this board's stream-mask offset) restricts the SMs a
stream's kernels run on. For CUDA graphs the mask that counts is the one on the capturing stream: a graph
captured under a mask stays masked whichever stream replays it (checked on 2026-12-09 by tools/pi05_blocks.sh
check: every block graph captured under a mask of n TPCs ran on SMs {0 .. 2n-1} and left the same bitwise
state as the unmasked one). Mask bits name TPCs that are disabled; TPC i is the SM pair {2i, 2i+1}; the Orin
has 8 TPCs.

Two helpers live in build/libsmid_witness.so (probe/smid_kernel.cu): the smid witness, which tells which SMs a
graph really ran on when it is recorded into the same graph, and a start gate, on which two streams can be
started together.
"""
import ctypes
import statistics
import time

import numpy as np
import torch


class StreamMasks:
    """libsmctrl's per-stream TPC masks on torch streams. Quotas are lists of TPC ids."""

    def __init__(self, library, tpcs=8):
        self.lib = ctypes.CDLL(str(library))
        self.lib.libsmctrl_set_stream_mask.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self.lib.libsmctrl_set_stream_mask.restype = None
        self.tpcs = tpcs

    def lowest(self, n):
        return list(range(n))

    def highest(self, n):
        return list(range(self.tpcs - n, self.tpcs))

    def others(self, tpcs):
        return [tpc for tpc in range(self.tpcs) if tpc not in set(tpcs)]

    def mask(self, enabled):
        """libsmctrl mask (set bits = disabled TPCs) that leaves exactly the TPCs in `enabled` on."""
        return ((1 << self.tpcs) - 1) & ~sum(1 << tpc for tpc in set(enabled))

    def set(self, stream, enabled):
        self.lib.libsmctrl_set_stream_mask(ctypes.c_void_p(stream.cuda_stream),
                                           ctypes.c_uint64(self.mask(enabled)))

    def clear(self, stream):
        self.lib.libsmctrl_set_stream_mask(ctypes.c_void_p(stream.cuda_stream), ctypes.c_uint64(0))

    def masked_stream(self, enabled):
        """A new torch.cuda.Stream with the mask set on it (so that graphs captured on it carry the mask)."""
        stream = torch.cuda.Stream()
        self.set(stream, enabled)
        return stream


class SmidWitness:
    """smid_sweep through its C launcher. The launch takes the stream it is given, so it can be captured."""

    def __init__(self, library, sms=16, blocks_per_sm=8):
        self.lib = ctypes.CDLL(str(library))
        self.lib.launch_smid_sweep.argtypes = [ctypes.c_void_p, ctypes.c_int64,
                                               ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.lib.launch_smid_sweep.restype = ctypes.c_int
        self.sms, self.blocks = sms, sms * blocks_per_sm

    def buffer(self):
        return torch.zeros(self.sms + 8, dtype=torch.int32, device="cuda")

    def record(self, seen):
        """Mark seen[smid] for every SM the grid runs on, on the current stream."""
        code = self.lib.launch_smid_sweep(ctypes.c_void_p(seen.data_ptr()), ctypes.c_int64(1),
                                          ctypes.c_int(self.blocks), ctypes.c_int(32),
                                          ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if code:
            raise RuntimeError(f"the smid witness did not launch: CUDA error {code}")

    def seen_sms(self, seen):
        return sorted(int(i) for i in np.nonzero(seen.cpu().numpy())[0])

    def sms_of(self, graph):
        """-> the SMs the witness of a graph from Blocks._capture ran on when it was last replayed."""
        graph["seen"].zero_()
        graph["graph"].replay()
        torch.cuda.synchronize()
        return self.seen_sms(graph["seen"])


class StartGate:
    """A start line for several streams. arm() puts a timed gate kernel on a private stream and an event behind
    it, and makes the given streams wait on that event: the kernel holds the stream for delay_ns, then the event
    fires and the streams start together, however long the host took to enqueue their work — which it does while
    the gate is closed. Nothing has to reach the GPU afterwards to open the gate. (A first version was opened by
    a kernel launched later; in the first armed iteration of a process that kernel was not executed until the
    gate had opened by itself, 2026-12-09.) The event's timestamp is t0 of the measurements."""

    def __init__(self, library, delay_ns=50_000_000):
        self.lib = ctypes.CDLL(str(library))
        self.lib.launch_spin_gate.argtypes = [ctypes.c_int64, ctypes.c_void_p]
        self.lib.launch_spin_gate.restype = ctypes.c_int
        self.delay_ns = delay_ns

    def arm(self, streams):
        gate = torch.cuda.Stream()
        code = self.lib.launch_spin_gate(ctypes.c_int64(self.delay_ns), ctypes.c_void_p(gate.cuda_stream))
        if code:
            raise RuntimeError(f"the start gate did not launch: CUDA error {code}")
        self.gate = gate  # kept alive: it holds the kernel and the event until the next arm()
        self.go = torch.cuda.Event(enable_timing=True)
        self.go.record(gate)
        for stream in streams:
            stream.wait_event(self.go)


def cpu_cost_us(fn, iters=50):
    """CPU time in µs of `iters` calls of `fn` (a launch, a mask change): median, min, max."""
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e6)
    torch.cuda.synchronize()
    return {"n": len(times), "median": statistics.median(times), "min": min(times), "max": max(times)}
