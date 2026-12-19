#!/usr/bin/env python3
"""How many SMs a library kernel really ran on, read from the GPU's own counters — the profiler's form of task
book §5.3's "check the actual SM distribution" for library operators.

The smid witness cannot be put inside a closed library kernel, and an execution probe beside one sees only what
takes an SM's registers. The GPU counts, per SM, the cycles it was active during a kernel. Over the SMs of one
kernel launch, sm__cycles_active says: .sum / .max is about how many SMs the kernel ran on, and .min / .max how
evenly — 0 when some SMs stood idle. Nsight Compute reads it:

    ncu --clock-control none --nvtx --nvtx-include "counters/" \\
        --metrics sm__cycles_active.sum,sm__cycles_active.max,sm__cycles_active.min --csv \\
        python counters_run.py launch --smctrl LIB --helpers LIB --tpcs 1,2,4 [--paths mask|green] > counters.csv
    counters_run.py table --csv counters.csv --tpcs 1,2,4 [--paths mask|green]

--paths mask (the default): each of two cuBLAS GEMMs with no partition and under a TPC mask (libsmctrl on the
stream) of every quota — once launched directly on the stream, once as a graph captured on it, which is how the
model's blocks carry their library kernels. --paths green: the same in green contexts (pi05/greenctx.py).
(--clock-control none: this is a shared board; cycle counts do not need a clock, and nothing here may pin one.)

A profiler run, apart from every performance number of the project (task book §5.3). Whether ncu's injection
leaves libsmctrl's launch hook in force is not assumed — it is what the table shows. Found on 2026-12-11
(results/20261211-s53-compat): with its default clock control ncu could not prepare a kernel launched in a green
context for profiling on this board ("Failed to prepare kernel for profiling", "The application returned an error
code (9)", "Found outstanding GPU clock reset"); with --clock-control none both paths profile. Under a TPC mask
the counters of all 16 SMs are read and the masked-out ones stand at 0; in a green context the profiler reads the
context's SMs only (so .min / .max is about 1 there, and .sum / .max is still the number of SMs used).
"""
import argparse
import csv
import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from greenctx import GreenShares  # noqa: E402
from partition import StreamMasks  # noqa: E402

GEMMS = (("cublas bf16 4096^3", torch.bfloat16, 4096), ("cublas fp32 2048^3", torch.float32, 2048))
MARK = "counters"  # the NVTX range every measured launch is nested in: ncu's --nvtx-include "counters/"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["launch", "table"])
    p.add_argument("--smctrl", type=pathlib.Path, help="libsmctrl.so (tools/build.sh)")
    p.add_argument("--helpers", type=pathlib.Path, help="libctx_helpers.so (tools/build_ctx_helpers.sh)")
    p.add_argument("--tpcs", default="1,2,4", help="TPC quotas of the partition paths")
    p.add_argument("--paths", default="mask", choices=["mask", "green"],
                   help="mask: no partition and the TPC masks; green: the green contexts")
    p.add_argument("--csv", type=pathlib.Path, help="table: ncu's --csv output")
    return p.parse_args()


def path_names(args):
    """[(label, TPCs or None)] of the paths, in the order the launches are made and the table lists them."""
    quotas = [int(x) for x in args.tpcs.split(",")]
    if args.paths == "green":
        return [(f"green {n} TPC(s)", n) for n in quotas]
    return [("no partition", None)] + [(f"mask {n} TPC(s)", n) for n in quotas]


def marked(label, work):
    """work() inside an NVTX range MARK/label — two nested push/pop ranges. (A name with a slash in it is one
    range, which ncu's "counters/" does not match: the first try of 2026-12-11 profiled nothing.)"""
    torch.cuda.nvtx.range_push(MARK)
    torch.cuda.nvtx.range_push(label)
    try:
        work()
    finally:
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_pop()


def run_on(stream, work):
    """work() inside stream `stream`, and the stream waited for before anything else is launched."""
    with torch.cuda.stream(stream):
        work()
        stream.synchronize()


def cmd_launch(args):
    masks, shares = StreamMasks(args.smctrl), GreenShares(args.helpers)
    paths = [(label, torch.cuda.Stream() if n is None else
              (masks.masked_stream(masks.lowest(n)) if args.paths == "mask" else shares.masked_stream(shares.lowest(n))))
             for label, n in path_names(args)]
    for label, dtype, n in GEMMS:
        a = torch.randn(n, n, dtype=dtype, device="cuda") * 0.03
        b = torch.randn(n, n, dtype=dtype, device="cuda") * 0.03
        c = torch.empty_like(a)
        for name, stream in paths:
            # Once directly on the stream, and once as a graph captured on it.
            marked(f"{label} | {name} | direct", lambda: run_on(stream, lambda: torch.mm(a, b, out=c)))
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    torch.mm(a, b, out=c)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    torch.mm(a, b, out=c)
            marked(f"{label} | {name} | graph", lambda: run_on(stream, graph.replay))
    torch.cuda.synchronize()
    shares.close()
    print("launched: " + "; ".join(f"{label} | {name} | {how}" for label, _, _ in GEMMS for name, _ in paths
                                   for how in ("direct", "graph")), flush=True)


def cmd_table(args):
    order = [(label, name, how) for label, _, _ in GEMMS for name, _ in path_names(args) for how in ("direct", "graph")]
    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(line for line in f if line.startswith('"')))
    launches = {}
    for r in rows:
        entry = launches.setdefault(int(r["ID"]), {"kernel": r["Kernel Name"], "grid": r["Grid Size"],
                                                    "block": r["Block Size"]})
        entry[r["Metric Name"]] = float(r["Metric Value"].replace(",", ""))
    print(f"sm__cycles_active of one kernel launch over the SMs (a profiler run: Nsight Compute; path {args.paths})")
    print(f"  {'GEMM':20s} {'path':15s} {'how':6s} {'SMs used = sum/max':>19s} {'min/max':>8s}  kernel, grid, block")
    table = []
    for i, (label, name, how) in enumerate(order[:len(launches)]):
        e = launches[i]
        used = e["sm__cycles_active.sum"] / e["sm__cycles_active.max"]
        balance = e["sm__cycles_active.min"] / e["sm__cycles_active.max"]
        table.append({"gemm": label, "path": name, "how": how, "sms_used": used, "min_over_max": balance,
                      "kernel": e["kernel"], "grid": e["grid"], "block": e["block"]})
        print(f"  {label:20s} {name:15s} {how:6s} {used:19.2f} {balance:8.3f}  {e['kernel'][:60]}, {e['grid']}, {e['block']}")
    print(f"  {len(launches)} of {len(order)} launches profiled" + (
        f": ncu stopped before the rest — its messages are in the .err file beside the csv" if len(launches) < len(order) else ""))
    args.csv.with_suffix(".json").write_text(json.dumps(table, indent=2) + "\n")


def main():
    args = parse_args()
    {"launch": cmd_launch, "table": cmd_table}[args.mode](args)


if __name__ == "__main__":
    main()
