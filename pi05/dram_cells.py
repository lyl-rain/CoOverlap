#!/usr/bin/env python3
"""Every block alone on the full GPU and under TPC masks — the quota cells of blocks_run.py — each inside an NVTX
range, for the memory controller's counters that nsys's SoC metrics hold over it (dram_nsys.py reads them: the DRAM
throughput of a cell in GB/s). The same graphs, replays and order as the quota window of
results/20261210-pair-k8-locked/a-quota-blocks, and before them dram_probe.py's two loads whose bytes are exact
(copy, fill), so that one report holds the calibration and the cells at the same clocks. The profiler is on: the
times written here are not performance numbers; the ms column of the curve stays the quota window's.

Usage (tools/pi05_dram.sh fills in the paths and runs nsys; run it locked, on a quiet board):
  nsys profile -o DIR/cells --force-overwrite true --soc-metrics=true --trace nvtx,cuda \\
      python dram_cells.py --layout contract --block-layers 3,2,3,2,3,2,3 --out DIR --iters 20
  nsys export --type sqlite --force-overwrite true -o DIR/cells.sqlite DIR/cells.nsys-rep
  python dram_nsys.py DIR/cells.sqlite --probe DIR/calib.json --prefix "cell " --cells DIR/cells.csv
The options are layout_run.py quota's (tools/pi05_layout.sh) and --calib-seconds (0: no calibration)."""
import csv
import json
import pathlib
import statistics
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blocks_run  # noqa: E402
import layout_run  # noqa: E402
from blocks import timed_ms  # noqa: E402
from dram_probe import run_phase  # noqa: E402
from partition import SmidWitness, StreamMasks  # noqa: E402


def split_own(argv):
    """-> (the command line without it, the value): --calib-seconds is this script's one own option."""
    argv = list(argv)
    seconds = 2.0
    if "--calib-seconds" in argv:
        at = argv.index("--calib-seconds")
        seconds = float(argv[at + 1])
        del argv[at:at + 2]
    return argv, seconds


def calibration(gib, seconds):
    """dram_probe.py's copy and fill, `seconds` each: loads whose bytes are exact, in NVTX ranges of their own."""
    n = gib << 30
    source, target = (torch.empty(n, dtype=torch.uint8, device="cuda") for _ in range(2))
    for _ in range(3):  # warm-up
        target.copy_(source)
        target.fill_(1)
    torch.cuda.synchronize()
    return [run_phase("copy", 2 * n, lambda: target.copy_(source), seconds),
            run_phase("fill", n, lambda: target.fill_(1), seconds)]


def main():
    rest, seconds = split_own(sys.argv[1:])
    sys.argv = [sys.argv[0], "quota", *rest]
    args = layout_run.parse_own()
    args.tpcs = [1, 2, 3, 4, 5, 6, 7] if args.tpcs is None else [int(x) for x in args.tpcs.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = layout_run.setup_in_layout(args)
    environment = layout_run.environment(args, ctx)
    print(f"loaded; token layout {args.layout}: {environment['positions_computed']} positions computed, "
          f"{environment['positions_live']} live; prompt {ctx['n_tokens']} tokens", flush=True)

    phases = calibration(1, seconds) if seconds > 0 else []
    for r in phases:
        print(f"  calibration {r['phase']:5s} {r['GB_per_s']:7.1f} GB/s by its own count, {r['ms']:.0f} ms", flush=True)

    blocks = blocks_run.make_blocks(args, ctx)
    blocks.capture()
    blocks.replay(ctx["noise"])  # every buffer now holds a real inference's values
    masks, witness = StreamMasks(args.smctrl), SmidWitness(args.witness)
    # Every row replays a graph that also holds the witness node, so the full-GPU row and the masked rows differ
    # in nothing but the mask.
    plain = torch.cuda.Stream()
    for name in blocks.names:
        blocks.capture_block(name, (name, 8), plain, witness=witness)
    for tpcs in args.tpcs:
        stream = masks.masked_stream(masks.lowest(tpcs))
        for name in blocks.names:
            blocks.capture_block(name, (name, tpcs), stream, witness=witness)
        masks.clear(stream)

    rows = []
    for quota in [8, *args.tpcs]:
        for name in blocks.names:
            key = (name, quota)
            seen = blocks.sets[key][name]["seen"]
            seen.zero_()
            torch.cuda.nvtx.range_push(f"cell {name} {quota}")
            blocks.replay_block(name, key)  # the witness's replay: which SMs the graph really ran on
            torch.cuda.synchronize()
            ms = timed_ms(lambda: blocks.replay_block(name, key), args.iters, args.warmup)
            torch.cuda.nvtx.range_pop()
            rows.append({"block": name, "tpcs": quota, "sms": 2 * quota, "n": len(ms),
                         "median": statistics.median(ms), "min": min(ms), "max": max(ms),
                         "seen_sms": witness.seen_sms(seen)})
            print(f"  {name:7s} under {quota} TPC(s): {rows[-1]['median']:8.2f} ms under the profiler, SMs seen "
                  f"{rows[-1]['seen_sms']}", flush=True)

    with open(args.out / "cells.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[n for n in rows[0] if n != "seen_sms"] + ["seen_sms"])
        writer.writeheader()
        writer.writerows({**row, "seen_sms": " ".join(map(str, row["seen_sms"]))} for row in rows)
    (args.out / "calib.json").write_text(json.dumps({"gib": 1, "phases": phases}, indent=1) + "\n")
    summary = {"environment": environment, "kernels": "the quota window's graphs, the profiler on",
               "calibration": phases, "quota": rows}
    (args.out / "summary_dram.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / 'cells.csv'}, calib.json, summary_dram.json", flush=True)
    failed = blocks_run.failed_checks(summary)
    if failed:
        raise SystemExit(f"not as it should be: {failed}")


if __name__ == "__main__":
    main()
