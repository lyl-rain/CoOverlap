#!/usr/bin/env python3
"""Serial control cycles of one chunked VLM refresh on the block graphs — the task book's §1.1 numbers on this board.

One cycle: an Expert job (--steps denoise steps, on the key/value cache of the last refresh that completed), then
one VLM sub-block. One refresh: every sub-block of the split in chain order, one per cycle, so a refresh spans as
many cycles as the split has sub-blocks. Nothing else runs on the GPU, nothing is partitioned, there is no period
clock and no deadline: this measures what one serial cycle costs, not whether it meets a budget.

Per cycle, CUDA-event ms: expert_ms (the job), block_ms (the sub-block), gap_ms (Expert done -> sub-block started),
cycle_ms (cycle start -> sub-block done). Launch stepwise: the host waits for each cycle's end before the next one
starts, and the marks add turnaround_ms (previous cycle done -> this cycle started) and period_ms (previous cycle
done -> this cycle done). Launch pipeline: every cycle is enqueued first.

--layout names how many positions the model computes (pi05/layout.py): openpi, 968 positions of which 561 are
live — what every number before 2026-12-10 was taken in — or contract, 561 positions, what FlashRT runs. The
default is contract: the user decided on 2026-12-10 that the experiments run in that layout from here on.

Usage (tools/pi05_k8.sh fills in the paths):
    k8_serial.py --out DIR [--block-layers 3,2,3,2,3,2,3] [--steps 10,2] [--refreshes 250] [--launch stepwise,pipeline]
                 [--layout contract|openpi]
Run it through tools/run_locked.sh; the numbers are only comparable under locked clocks.
"""
import argparse
import csv
import json
import pathlib
import platform
import socket
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pi05_ref as ref  # noqa: E402
from blocks import Blocks  # noqa: E402
from blocks_run import add_split_options, setup, split_of  # noqa: E402
from layout import LAYOUTS, handed_model, positions  # noqa: E402

MARKS = ("expert_ms", "gap_ms", "block_ms", "cycle_ms", "turnaround_ms", "period_ms")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--num-steps", type=int, default=10)
    add_split_options(p)
    p.add_argument("--layout", choices=LAYOUTS, default="contract",
                   help="token layout the model computes: contract = 561 positions (the default — the layout the "
                        "experiments run in since 2026-12-10); openpi = 968 positions, 561 live")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path)
    p.add_argument("--steps", default="10",
                   help="denoise steps per Expert job, as a list; these are the first steps of the schedule")
    p.add_argument("--launch", default="stepwise", help="stepwise, pipeline, or both")
    p.add_argument("--refreshes", type=int, default=250, help="timed refreshes per step count, launch stepwise")
    p.add_argument("--pipeline-refreshes", type=int, default=0, help="timed refreshes per step count, launch pipeline")
    p.add_argument("--warmup", type=int, default=2, help="untimed refreshes before each timed series")
    args = p.parse_args()
    args.steps = [int(x) for x in args.steps.split(",")]
    args.launch = args.launch.split(",")
    return args


def timed():
    return torch.cuda.Event(enable_timing=True)


def distribution(values):
    """n, median, p99 and max of a list of ms; the p99 by linear interpolation (numpy.percentile's default)."""
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    data = torch.tensor(values, dtype=torch.float64)
    return {"n": len(values), "median": float(torch.quantile(data, 0.5)), "p99": float(torch.quantile(data, 0.99)),
            "min": min(values), "max": max(values)}


class Serial:
    """An Expert job and the sub-blocks of the next refresh on the same model and the same input.

    The Expert side is an inference whose prefix has run: its Expert graph reads that prefix's key/value cache.
    The VLM side is a second Blocks object on the same input — as in a pipeline, where the Expert of one cycle
    meets the VLM of the next — so neither side overwrites what the other reads."""

    def __init__(self, ctx, args):
        def make():
            return Blocks(ctx["model"], ctx["cfg"], ctx["observation"], args.num_steps, args.layers_per_block,
                          split_of(args))

        self.expert, self.vlm = make(), make()
        self.expert.capture()
        self.vlm.capture()
        self.expert.replay_plan([(name, None) for name in self.expert.prefix], ctx["noise"])
        self.vlm.replay_plan([(name, None) for name in self.vlm.prefix], ctx["noise"])
        self.blocks, self.noise = list(self.vlm.prefix), ctx["noise"]
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())

    def refresh(self, steps, launch):
        """One refresh -> the marks of its cycles."""
        events, rows = [], []
        with torch.no_grad(), torch.cuda.stream(self.stream):
            for index, name in enumerate(self.blocks):
                start, expert_done, block_start, block_end = (timed() for _ in range(4))
                start.record(self.stream)
                self.expert.x_t.copy_(self.noise)  # a job denoises from the noise
                for k in range(steps):
                    self.expert.timestep.copy_(self.expert.times[k])
                    self.expert.replay_block("expert")
                expert_done.record(self.stream)
                block_start.record(self.stream)
                self.vlm.replay_block(name)
                block_end.record(self.stream)
                events.append((index, name, start, expert_done, block_start, block_end))
                if launch == "stepwise":
                    block_end.synchronize()  # the GPU has finished this cycle: only then the next one starts
        torch.cuda.synchronize()
        previous = None
        for index, name, start, expert_done, block_start, block_end in events:
            turnaround = previous.elapsed_time(start) if previous is not None else None
            rows.append({"cycle": index, "block": name, "expert_ms": start.elapsed_time(expert_done),
                         "gap_ms": expert_done.elapsed_time(block_start),
                         "block_ms": block_start.elapsed_time(block_end),
                         "cycle_ms": start.elapsed_time(block_end), "turnaround_ms": turnaround,
                         "period_ms": turnaround + start.elapsed_time(block_end) if turnaround is not None else None})
            previous = block_end
        if launch == "pipeline":  # nothing waited between the cycles, so no gap may be hidden in the turnaround
            for row in rows:
                row["turnaround_ms"] = row["period_ms"] = None
        first, last = events[0][2], events[-1][5]
        return rows, {"refresh_ms": first.elapsed_time(last), "sum_cycle_ms": sum(r["cycle_ms"] for r in rows)}


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = setup(args)
    ctx["raw_model"], ctx["model"] = ctx["model"], handed_model(ctx["model"], ctx["observation"], args.layout)
    computed, live = positions(ctx["raw_model"], ctx["observation"], args.layout)
    print(f"loaded; token layout {args.layout}: {computed} positions computed, {live} live; "
          f"prompt {ctx['n_tokens']} tokens", flush=True)
    rows, refreshes, runs = [], [], {}
    with torch.no_grad():
        serial = Serial(ctx, args)
        print(f"graphs captured; sub-blocks {serial.blocks}; Expert job from {args.steps} denoise step(s)", flush=True)
        for steps in args.steps:
            for launch in args.launch:
                for _ in range(args.warmup):
                    serial.refresh(steps, launch)
                count = args.refreshes if launch == "stepwise" else args.pipeline_refreshes
                began = time.perf_counter()
                series = []
                for r in range(count):
                    marks, whole = serial.refresh(steps, launch)
                    for mark in marks:
                        rows.append({"n_steps": steps, "launch": launch, "refresh": r, **mark})
                    refreshes.append({"n_steps": steps, "launch": launch, "refresh": r, **whole})
                    series += marks
                    if (r + 1) % 50 == 0 or r + 1 == count:
                        print(f"  N={steps} {launch}: refresh {r + 1}/{count}, {time.perf_counter() - began:.0f} s",
                              flush=True)
                key = f"N={steps}/{launch}"
                runs[key] = {
                    "refreshes": count,
                    "expert_job_ms": distribution(r["expert_ms"] for r in series),
                    "blocks": {name: {mark: distribution(r[mark] for r in series if r["block"] == name) for mark in MARKS}
                               for name in serial.blocks},
                    "refresh_ms": distribution(r["refresh_ms"] for r in refreshes
                                               if r["n_steps"] == steps and r["launch"] == launch),
                }
    summary = {
        "environment": {
            "host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0), "openpi_commit": ctx["commit"],
            "checkpoint": str(args.checkpoint), "checkpoint_layout": ctx["cfg"].layout,
            "token_layout": args.layout, "positions_computed": computed, "positions_live": live,
            "prompt_tokens": ctx["n_tokens"], "schedule_steps": args.num_steps,
            "layers_per_block": args.layers_per_block, "block_layers": split_of(args),
            "kernels": "openpi eager kernels, each block one CUDA graph over fixed buffers; no partition, no clock",
            # pi05_ref of 2026-12-10 12:03 has LEAN_LOAD (loading for a 16-GB board); the AGX's copy of that day has not
            "model_load": "lean (COOVERLAP_LEAN_LOAD=1)" if getattr(ref, "LEAN_LOAD", False) else "standard",
            "load_seconds": {k: round(v, 1) for k, v in ctx["load_seconds"].items()},
        },
        "blocks": {"names": serial.blocks, "layer_blocks": serial.vlm.layer_blocks,
                   "layers": [hi - lo for lo, hi in serial.vlm.layer_blocks]},
        "marks": "CUDA-event ms; cycle_ms = Expert job + gap + sub-block; turnaround_ms and period_ms only stepwise",
        "runs": runs,
    }
    (args.out / "summary_k8.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(args.out / "cycles.csv", "w", newline="") as f:
        keys = ["n_steps", "launch", "refresh", "cycle", "block", *MARKS]
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    with open(args.out / "refreshes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["n_steps", "launch", "refresh", "refresh_ms", "sum_cycle_ms"])
        writer.writeheader()
        writer.writerows(refreshes)

    for key, run in runs.items():
        job = run["expert_job_ms"]
        print(f"\n{key}: {run['refreshes']} refresh(es); Expert job median {job['median']:.2f} ms, p99 {job['p99']:.2f}, "
              f"max {job['max']:.2f}; one refresh median {run['refresh_ms']['median']:.2f} ms, p99 {run['refresh_ms']['p99']:.2f}",
              flush=True)
        stepwise = key.endswith("/stepwise")
        print(f"  {'cycle':5s} {'block':7s} {'Expert':>8s} {'VLM block':>10s} {'p99':>7s} {'max':>7s} {'gap':>6s} "
              f"{'cycle':>8s} {'p99':>8s} {'max':>8s}" + ("   turnaround   period   p99" if stepwise else ""), flush=True)
        for index, name in enumerate(serial.blocks):
            cell = run["blocks"][name]
            block, cycle = cell["block_ms"], cell["cycle_ms"]
            line = (f"  {index:<5d} {name:7s} {cell['expert_ms']['median']:8.2f} {block['median']:10.2f} {block['p99']:7.2f} "
                    f"{block['max']:7.2f} {cell['gap_ms']['median']:6.3f} {cycle['median']:8.2f} {cycle['p99']:8.2f} "
                    f"{cycle['max']:8.2f}")
            if stepwise:
                turn, period = cell["turnaround_ms"], cell["period_ms"]
                line += (f"   {turn['median']:10.3f} {period['median']:7.2f} {period['p99']:7.2f}" if turn
                         else "    (the first cycle of a refresh: none)")
            print(line + "   ms", flush=True)
    print(f"\nwrote {args.out / 'cycles.csv'}, refreshes.csv and summary_k8.json", flush=True)


if __name__ == "__main__":
    main()
