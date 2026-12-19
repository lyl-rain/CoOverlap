#!/usr/bin/env python3
"""The same graphs with a profiler attached and without one — task book §5.3: "SM probes and detailed tracing are
for diagnosis; final performance comes from plain, non-intrusive timing; results with a profiler and without one
are kept apart."

Since 2026-12-11 the account may use CUPTI (lyl is in the board's debug group; until then torch.profiler failed
with CUPTI_ERROR_INSUFFICIENT_PRIVILEGES and no GPU kernel had ever been recorded here). Two things are made
here, both profiler runs and neither a performance number of the project:
    times   every block's graph and the whole inference, timed by CUDA events with no profiler attached, and
            again inside torch.profiler with CUPTI tracing on: what attaching the profiler costs
    trace   one inference replay by replay, with a witness kernel (smid_sweep, launched directly on the stream)
            as a marker before each replay: per block its kernels from the trace — how many, which, how long on
            the GPU. The marker's own GPU time is the witness kernel's duration: the probe's cost, read directly.
            The whole trace is exported with the run (trace.json.gz).
No run of this project is timed under a profiler; the numbers without one here are only the ones to compare
with.

Usage (paths as tools/pi05_blocks.sh gives them): profiler_run.py --witness LIB --out DIR [--iters N]
"""
import argparse
import gzip
import json
import pathlib
import platform
import socket
import statistics
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from blocks import stats, timed_ms  # noqa: E402
from blocks_run import add_split_options, make_blocks, setup, split_of  # noqa: E402
from layout import LAYOUTS, contract_model, positions  # noqa: E402
from partition import SmidWitness  # noqa: E402

GPU_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--witness", required=True, type=pathlib.Path, help="libsmid_witness.so (tools/build.sh)")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--num-steps", type=int, default=10)
    add_split_options(p)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path)
    p.add_argument("--layout", choices=LAYOUTS, default="contract")
    p.add_argument("--iters", type=int, default=20, help="timed replays a block, and of the whole inference")
    p.add_argument("--warmup", type=int, default=3)
    return p.parse_args()


def timed_all(blocks, noise, iters, warmup):
    """CUDA-event times of every block's graph and of the whole inference -> {name: stats}."""
    out = {name: stats(timed_ms(lambda n=name: blocks.replay_block(n), iters, warmup)) for name in blocks.names}
    out["inference"] = stats(timed_ms(lambda: blocks.replay(noise), iters, warmup))
    return out


def traced_inference(blocks, noise, witness, steps):
    """One inference replay by replay on one stream, a witness kernel ahead of every replay as a marker. -> the
    profiler object holding the trace."""
    from torch.profiler import ProfilerActivity, profile

    seen = witness.buffer()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        blocks.x_t.copy_(noise)
        torch.cuda.synchronize()
        for _ in range(2):  # the first inference warms the profiler up; the second is read
            for name in blocks.prefix:
                witness.record(seen)
                blocks.replay_block(name)
            for k in range(steps):
                blocks.timestep.copy_(blocks.times[k])
                witness.record(seen)
                blocks.replay_block("expert")
        torch.cuda.synchronize()
    return prof


def trace_table(path, prefix, steps):
    """The exported trace -> {"markers": the µs of each marker kernel of the second inference, "segments": what
    ran on the GPU between consecutive markers — one replay each, in the order the inference replays them}."""
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    gpu = sorted((e for e in events if e.get("cat") in GPU_CATEGORIES and e.get("ph") == "X"), key=lambda e: e["ts"])
    gpu.sort(key=lambda e: e["ts"])
    marks = [i for i, e in enumerate(gpu) if e["name"].startswith("smid_sweep")]
    labels = [*prefix, *("expert",) * steps]
    if len(marks) != 2 * len(labels):
        raise SystemExit(f"the trace has {len(marks)} marker kernels, not the {2 * len(labels)} launched: "
                         f"CUPTI did not record the graph replays as this run expects")
    bounds = [*marks, len(gpu)]
    segments = []
    for j in range(len(labels), 2 * len(labels)):  # the second inference is the one read
        kernels = gpu[bounds[j] + 1:bounds[j + 1]]
        kinds = {}
        for e in kernels:
            entry = kinds.setdefault(e["name"], {"name": e["name"][:70], "count": 0, "us": 0.0})
            entry["count"] += 1
            entry["us"] += e["dur"]
        top = sorted(kinds.values(), key=lambda k: -k["us"])
        segments.append({
            "label": labels[j - len(labels)], "kernels": len(kernels),
            "gpu_us": round(sum(e["dur"] for e in kernels), 1),
            "span_us": round(kernels[-1]["ts"] + kernels[-1]["dur"] - kernels[0]["ts"], 1) if kernels else 0.0,
            "top": [{**k, "us": round(k["us"], 1)} for k in top[:8]]})
    second = [gpu[i] for i in marks[len(labels):]]
    return {"markers_us": stats([e["dur"] for e in second]), "segments": segments,
            "kernel_kinds": len({e["name"] for e in gpu})}


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = setup(args)
    if args.layout == "contract":
        contract_model(ctx["model"])
    computed, live = positions(ctx["model"], ctx["observation"], args.layout)
    ctx["positions_computed"] = computed
    blocks = make_blocks(args, ctx)
    noise = ctx["noise"]
    witness = SmidWitness(args.witness)
    from torch.profiler import ProfilerActivity, profile

    with torch.no_grad():
        # CUPTI records the kernels of a CUDA graph only if tracing was on when the graph was instantiated (the
        # smoke of 2026-12-11: graphs captured with no profiler attached left no kernel in any later trace). So the
        # graphs are captured inside a session that is thrown away; every session below is a profiler run.
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
            blocks.capture()
        blocks.replay(noise)
        # No profiler attached for the timings (CUPTI was on when the graphs were made; nothing records now).
        plain = timed_all(blocks, noise, args.iters, args.warmup)
        # Inside torch.profiler, CUPTI tracing on.
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(args.warmup):
                blocks.replay(noise)
            torch.cuda.synchronize()
            traced = timed_all(blocks, noise, args.iters, args.warmup)
        # (After the session: it collects its events when it ends.)
        kinds = len({e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})
        if kinds == 0:
            raise SystemExit("no GPU kernel was recorded in the session. Either CUPTI is not permitted for this "
                             "account (on the AGX Orin: the account has to be in the debug group, 2026-12-11), or the "
                             "graphs were instantiated with no tracer attached")
        # The trace of one inference, a marker kernel ahead of every replay.
        prof = traced_inference(blocks, noise, witness, args.num_steps)
        path = args.out / "trace.json.gz"
        prof.export_chrome_trace(str(path))
    table = trace_table(path, blocks.prefix, args.num_steps)

    def line(name, a, b):
        return (f"  {name:10s} no profiler {a['median']:9.3f} ms [{a['min']:.3f}, {a['max']:.3f}]   inside "
                f"torch.profiler {b['median']:9.3f} ms [{b['min']:.3f}, {b['max']:.3f}]   "
                f"{100 * (b['median'] / a['median'] - 1):+6.2f} %")

    print(f"token layout {args.layout}: {computed} positions computed; {args.iters} timed replays after "
          f"{args.warmup}; CUDA-event ms, medians", flush=True)
    for name in [*blocks.names, "inference"]:
        print(line(name, plain[name], traced[name]), flush=True)
    marker = table["markers_us"]
    print(f"the marker kernel (smid_sweep, the witness node launched directly) on the GPU: median "
          f"{marker['median']:.1f} µs, {marker['min']:.1f}..{marker['max']:.1f} (n {marker['n']})", flush=True)
    print(f"  {'replay':8s} {'kernels':>7s} {'GPU busy ms':>11s} {'span ms':>8s}  most of the GPU time in", flush=True)
    for segment in table["segments"]:
        print(f"  {segment['label']:8s} {segment['kernels']:7d} {segment['gpu_us'] / 1e3:11.3f} "
              f"{segment['span_us'] / 1e3:8.3f}  " + "; ".join(f"{k['name'][:44]} x{k['count']} {k['us'] / 1e3:.2f}"
                                                             for k in segment["top"][:3]), flush=True)
    summary = {
        "environment": {
            "host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0), "openpi_commit": ctx["commit"],
            "checkpoint_layout": ctx["cfg"].layout, "prompt_tokens": ctx["n_tokens"], "token_layout": args.layout,
            "positions_computed": computed, "positions_live": live, "num_steps": args.num_steps,
            "block_layers": split_of(args), "witness": str(args.witness),
            "load_seconds": {k: round(v, 1) for k, v in ctx["load_seconds"].items()},
        },
        "profiler": "torch.profiler with CUPTI activities (CUDA and CPU); the times inside it are profiler runs",
        "no_profiler": plain, "inside_profiler": traced, "kernel_kinds": kinds, "trace": str(path),
        "marker_kernel_us": marker, "segments": table["segments"],
    }
    (args.out / "summary_profiler.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / 'summary_profiler.json'} and {path}", flush=True)


if __name__ == "__main__":
    main()
