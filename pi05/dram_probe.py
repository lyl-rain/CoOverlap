#!/usr/bin/env python3
"""A load whose bytes are known, in phases marked with NVTX ranges, to calibrate nsys's SoC metrics against: the memory
controller's DRAM throughput there is a percentage of the peak sustained (t234.config: GPU, CPU and DBB sources, read and
write apart; the total). Phases, in order: idle, streaming copy (a 1 GiB read and a 1 GiB write an iteration), idle,
streaming fill (a 1 GiB write an iteration), idle. Each phase's bytes are exact; its time is measured with CUDA events,
so its achieved GB/s is known from the GPU's own side, and what the counters read over the same interval is the
calibration. Plain torch, no checkpoint. The numbers under the profiler are not performance numbers.

Usage (through tools/hold_board.sh, on the board):
  nsys profile -o OUT --force-overwrite true --soc-metrics=true --trace nvtx,cuda \\
      python dram_probe.py --seconds 6 --out OUT.json
"""
import argparse
import json
import pathlib
import time

import torch

GIB = 1 << 30


def run_phase(name, bytes_per_iteration, body, seconds):
    """One NVTX-marked phase: `body` again and again for `seconds` of GPU time. Returns the phase's own figures."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    host_start = time.monotonic()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push(name)
    start.record()
    iterations = 0
    while True:
        body()
        iterations += 1
        # the loop ends on the GPU's own time: the events of the iterations so far
        end.record()
        end.synchronize()
        if start.elapsed_time(end) >= seconds * 1000:
            break
    torch.cuda.nvtx.range_pop()
    host_end = time.monotonic()
    ms = start.elapsed_time(end)
    return {"phase": name, "iterations": iterations, "ms": ms, "bytes": iterations * bytes_per_iteration,
            "GB_per_s": iterations * bytes_per_iteration / (ms * 1e-3) / 1e9, "host_start_s": host_start,
            "host_end_s": host_end}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=6.0, help="GPU time a phase lasts")
    p.add_argument("--idle-seconds", type=float, default=4.0, help="an idle phase's length")
    p.add_argument("--gib", type=int, default=1, help="the buffers' size, GiB")
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    n = args.gib * GIB
    source, target = torch.empty(n, dtype=torch.uint8, device="cuda"), torch.empty(n, dtype=torch.uint8, device="cuda")
    for _ in range(3):   # warm-up
        target.copy_(source)
        target.fill_(1)
    torch.cuda.synchronize()
    idle = lambda: time.sleep(args.idle_seconds)
    phases = [run_phase("idle_1", 0, idle, args.idle_seconds),
              run_phase("copy", 2 * n, lambda: target.copy_(source), args.seconds),
              run_phase("idle_2", 0, idle, args.idle_seconds),
              run_phase("fill", n, lambda: target.fill_(1), args.seconds),
              run_phase("idle_3", 0, idle, args.idle_seconds)]
    args.out.write_text(json.dumps({"gib": args.gib, "phases": phases}, indent=1))
    for r in phases:
        print(f"{r['phase']:7s} {r['iterations']:5d} iterations {r['ms']:9.1f} ms  {r['GB_per_s']:7.1f} GB/s")


if __name__ == "__main__":
    main()
