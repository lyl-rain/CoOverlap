#!/usr/bin/env python3
"""The Expert unit beside one VLM sub-block — the fixed-partition cells of pi05/pair_run.py — each inside an NVTX
range, for the memory controller's counters that nsys's SoC metrics hold over it (pi05/dram_nsys.py reads them: the
DRAM throughput of a co-run cell in GB/s). It closes the gap M3 step 2's profiling tables name, "DRAM traffic under
co-execution: not profiled" (results/20261212-dram holds the pieces alone).

What runs is pair_run.py's own: its objects (Pair: the Expert side and a second Blocks for the VLM side, every graph
with the smid witness), its graphs of the quota (the VLM's on the lowest n TPCs, the Expert's on the others), and
its Expert unit — the step graph as many times as --expert-steps, the timestep copied before each. Only the launch
is this script's: pair_run.py starts an iteration from a gate that holds the GPU for 50 ms, which would be idle time
inside the range; here the sub-block is enqueued first and the Expert's steps behind it, both let go by one event.
Each cell is --warmup + --iters co-runs of one sub-block beside the Expert unit, in a range "cell co-<block> <quota>".
Before the cells, dram_probe.py's two loads whose bytes are exact (copy, fill), so that one report holds the
calibration and the cells at the same clocks (as dram_cells.py does for the pieces alone).

The profiler is on: the ms written here are not performance numbers — the pair tool's are (results/m3/profiles).

Usage (run it locked, on a quiet board, from a login that holds the debug group — CUPTI's):
  nsys profile -o DIR/pairs --force-overwrite true --soc-metrics=true --trace nvtx,cuda \\
      python dram_pair.py --checkpoint ... --tokenizer ... --openpi-src ... --smctrl ... --witness ... --out DIR \\
          --layout contract --block-layers 3,2,3,2,3,2,3 --expert-steps 10 --groups 'siglip;pg0;pg1;pg2;pg3;pg4;pg5;pg6' \\
          --vlm-tpcs 1,2,3,4,5,6,7 --iters 10 --warmup 2
  nsys export --type sqlite --force-overwrite true -o DIR/pairs.sqlite DIR/pairs.nsys-rep
  python dram_nsys.py DIR/pairs.sqlite --probe DIR/calib.json --prefix "cell " --cells DIR/pairs.csv --dram-out DIR/quota_dram.csv
The options are pair_run.py's (tools/pi05_pair.sh fills in the paths) and --calib-seconds (0: no calibration)."""
import csv
import json
import pathlib
import statistics
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pair_run  # noqa: E402
from blocks_run import setup  # noqa: E402
from dram_cells import calibration, split_own  # noqa: E402
from layout import contract_model, positions  # noqa: E402
from pair_run import Pair, timed  # noqa: E402
from partition import SmidWitness, StreamMasks  # noqa: E402


def corun(pair, quota, name, steps):
    """One co-run of a cell -> the Expert unit's time and the sub-block's own, CUDA events from the start line, and
    the makespan."""
    expert, vlm = pair.expert, pair.vlm
    e, v = torch.cuda.Stream(), torch.cuda.Stream()
    start, go, expert_done, began, ended = (timed() for _ in range(5))
    start.record(e)
    go.record(e)
    with torch.no_grad():
        with torch.cuda.stream(v):
            v.wait_event(go)
            began.record(v)
            vlm.replay_block(name, (name, quota))
            ended.record(v)
        with torch.cuda.stream(e):
            for k in range(steps):
                expert.timestep.copy_(expert.times[k])
                expert.replay_block("expert", ("expert", quota))
            expert_done.record(e)
        torch.cuda.synchronize()
    expert_ms, vlm_ms = start.elapsed_time(expert_done), began.elapsed_time(ended)
    return {"expert_ms": expert_ms, "vlm_ms": vlm_ms, "start_ms": start.elapsed_time(began),
            "makespan_ms": max(expert_ms, start.elapsed_time(ended))}


def smss(tpcs):
    """the SMs of a list of TPCs: TPC i is the SM pair {2i, 2i + 1}"""
    return sorted(2 * tpc + i for tpc in tpcs for i in (0, 1))


def main():
    rest, seconds = split_own(sys.argv[1:])
    sys.argv = [sys.argv[0], *rest]
    args = pair_run.parse_args()
    if len(args.vlm_tpcs) != len(set(args.vlm_tpcs)) or args.expert_steps < 1:
        raise SystemExit("--vlm-tpcs: distinct quotas; --expert-steps: at least one")
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = setup(args)
    if args.layout == "contract":  # the model itself hands every caller the input of the contract layout
        contract_model(ctx["model"])
    computed, live = positions(ctx["model"], ctx["observation"], args.layout)
    print(f"loaded; token layout {args.layout}: {computed} positions computed, {live} live; "
          f"prompt {ctx['n_tokens']} tokens", flush=True)
    masks, witness = StreamMasks(args.smctrl), SmidWitness(args.witness)
    with torch.no_grad():
        pair = Pair(ctx, args, masks, witness)
        print(f"graphs captured for VLM quotas {args.vlm_tpcs} TPCs; the Expert unit is {pair.steps} step(s); "
              f"{len(pair.blocks)} sub-blocks, each its own group", flush=True)
        phases = calibration(1, seconds) if seconds > 0 else []
        for r in phases:
            print(f"  calibration {r['phase']:5s} {r['GB_per_s']:7.1f} GB/s by its own count, {r['ms']:.0f} ms", flush=True)

        rows, proof = [], {}
        for quota in args.vlm_tpcs:
            vlm_tpcs, expert_tpcs = pair.tpcs[quota]
            want_vlm, want_expert = smss(vlm_tpcs), smss(expert_tpcs)
            graphs = {"expert": pair.expert.sets[("expert", quota)]["expert"],
                      **{name: pair.vlm.sets[(name, quota)][name] for name in pair.blocks}}
            # once per quota: every graph's witness read after one co-run of each sub-block beside the Expert unit
            for graph in graphs.values():
                graph["seen"].zero_()
            torch.cuda.synchronize()
            for name in pair.blocks:
                corun(pair, quota, name, pair.steps)
            sms = {name: witness.seen_sms(graph["seen"]) for name, graph in graphs.items()}
            wrong = {name: seen for name, seen in sms.items() if seen != (want_expert if name == "expert" else want_vlm)}
            if wrong:
                raise SystemExit(f"at VLM {quota} TPCs graphs ran outside their quota's SMs: {wrong}")
            proof[str(quota)] = {"vlm_sms": want_vlm, "expert_sms": want_expert, "seen": sms}
            print(f"VLM {quota} / Expert {masks.tpcs - quota} TPCs, read after the co-runs: the Expert's graph on SMs "
                  f"{sms['expert']}, every VLM graph on {sms[pair.blocks[0]]}", flush=True)
            for name in pair.blocks:
                torch.cuda.nvtx.range_push(f"cell co-{name} {quota}")
                runs = [corun(pair, quota, name, pair.steps) for _ in range(args.warmup + args.iters)]
                torch.cuda.nvtx.range_pop()
                kept = runs[args.warmup:]
                span = [run["makespan_ms"] for run in kept]
                rows.append({"block": f"co-{name}", "tpcs": quota, "expert_tpcs": masks.tpcs - quota,
                             "sms": 2 * quota, "n": len(kept), "median": statistics.median(span), "min": min(span),
                             "max": max(span),
                             "expert_median_ms": statistics.median(run["expert_ms"] for run in kept),
                             "vlm_median_ms": statistics.median(run["vlm_ms"] for run in kept),
                             "expert_sms": " ".join(map(str, sms["expert"])), "vlm_sms": " ".join(map(str, sms[name]))})
                print(f"  {name:7s} beside the Expert unit, VLM {quota} TPC(s): {rows[-1]['median']:8.2f} ms under the "
                      f"profiler (Expert unit {rows[-1]['expert_median_ms']:.2f}, the sub-block {rows[-1]['vlm_median_ms']:.2f}), "
                      f"SMs seen Expert {sms['expert']}, sub-block {sms[name]}", flush=True)

    with open(args.out / "pairs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "calib.json").write_text(json.dumps({"gib": 1, "phases": phases}, indent=1) + "\n")
    summary = {
        "environment": {
            "host": pair_run.socket.gethostname(), "python": pair_run.platform.python_version(),
            "torch": torch.__version__, "device": torch.cuda.get_device_name(0), "openpi_commit": ctx["commit"],
            "checkpoint": str(args.checkpoint), "checkpoint_layout": ctx["cfg"].layout,
            "prompt_tokens": ctx["n_tokens"], "num_steps": args.num_steps,
            "token_layout": args.layout, "positions_computed": computed, "positions_live": live,
            "layers_per_block": args.layers_per_block,
        },
        "pair": {"quotas": {str(n): {"vlm_tpcs": v, "expert_tpcs": e} for n, (v, e) in pair.tpcs.items()},
                 "expert_steps": pair.steps, "iters": args.iters, "warmup": args.warmup,
                 "blocks": pair.blocks, "launch": "the sub-block enqueued first, the Expert's steps behind it, "
                                                    "one event lets both go (pair_run.py's graphs and unit)",
                 "graph_sms_alone": pair.sms, "corun_sms": proof},
        "kernels": "pair_run.py's graphs of the quota, the profiler on", "calibration": phases, "cells": rows,
    }
    (args.out / "summary_dram_pair.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / 'pairs.csv'}, calib.json, summary_dram_pair.json", flush=True)


if __name__ == "__main__":
    main()
