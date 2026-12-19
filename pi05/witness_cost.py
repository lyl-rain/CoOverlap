#!/usr/bin/env python3
"""What the SM witness node costs inside a timed graph — task book §5.3: "SM probes and detailed tracing are for
diagnosis; final performance comes from plain, non-intrusive timing".

Every graph of the pairing runs (pair_run.py), the quota runs (blocks_run.py quota) and the co-execution replays
(replay_run.py --co-run dual|fixed|return) carries the smid witness as its first node; the serial replays carry
none. Until this run its cost was an estimate from the roofs record (a kernel node in a graph costs about 1.3 µs),
not a measurement.

Here every block is two graphs, captured one after the other on the same stream and differing in nothing but that
node — on the full GPU and under TPC masks — and so is the whole inference (every graph of the chain):
    single   one replay of each, by turns, each between its own two CUDA events. The difference is taken pair by
             pair — a replay with the witness and one without, right after each other — so whatever drifts during
             the run touches both alike.
    train    N replays of the same graph back to back between two events; the two trains' difference per replay.
All of it is CUDA-event timing with no profiler attached. A CUPTI trace of the witness kernel, where the account is
permitted one, is kept apart from these numbers (pi05/profiler_run.py).

Usage (paths as tools/pi05_blocks.sh gives them): witness_cost.py --out DIR [--tpcs 8,4,2,1] [--pairs N] [--train-reps N]
"""
import argparse
import json
import pathlib
import platform
import socket
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from blocks_run import add_split_options, make_blocks, setup, split_of  # noqa: E402
from layout import LAYOUTS, contract_model, positions  # noqa: E402
from partition import SmidWitness, StreamMasks  # noqa: E402

WITH, WITHOUT = "with", "without"  # set keys: the graph with the witness node first in it, and the one without


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--smctrl", required=True, type=pathlib.Path, help="libsmctrl.so (tools/build.sh)")
    p.add_argument("--witness", required=True, type=pathlib.Path, help="libsmid_witness.so (tools/build.sh)")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--num-steps", type=int, default=10)
    add_split_options(p)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path)
    p.add_argument("--layout", choices=LAYOUTS, default="contract")
    p.add_argument("--tpcs", default="8,4,2,1", help="TPC quotas of the graphs (8 = an ordinary stream)")
    p.add_argument("--pairs", default="40,20,20,12", help="pairs of replays per block and quota, as many as quotas")
    p.add_argument("--train-reps", default="20,10,8,6", help="replays in one train, per quota")
    p.add_argument("--trains", type=int, default=3, help="trains of each graph per block and quota")
    p.add_argument("--chain-pairs", type=int, default=20, help="pairs of whole-inference replays")
    p.add_argument("--chain-train-reps", type=int, default=10)
    return p.parse_args()


def event():
    return torch.cuda.Event(enable_timing=True)


def singles(with_graph, without_graph, pairs):
    """`pairs` times one replay of each graph, by turns, each between its own events -> [(with ms, without ms)]"""
    marks = [(event(), event(), event(), event()) for _ in range(pairs)]
    for start_w, end_w, start_n, end_n in marks:
        start_w.record()
        with_graph["graph"].replay()
        end_w.record()
        start_n.record()
        without_graph["graph"].replay()
        end_n.record()
    torch.cuda.synchronize()
    return [(start_w.elapsed_time(end_w), start_n.elapsed_time(end_n))
            for start_w, end_w, start_n, end_n in marks]


def train(graph, reps):
    """CUDA-event ms of `reps` back-to-back replays of one graph."""
    start, end = event(), event()
    start.record()
    for _ in range(reps):
        graph["graph"].replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def difference(pairs_ms):
    """The with-witness replay minus the one without it, pair by pair, in µs: median, quartiles, and the standard
    error of the median (0.93 x quartile distance / sqrt(n))."""
    d = np.array([w - n for w, n in pairs_ms], dtype=np.float64) * 1000.0
    q25, q50, q75 = (float(x) for x in np.percentile(d, [25, 50, 75]))
    return {"n": len(d), "median_us": q50, "p25_us": q25, "p75_us": q75,
            "se_us": 0.93 * (q75 - q25) / np.sqrt(len(d)), "min_us": float(d.min()), "max_us": float(d.max()),
            "with_median_ms": float(np.median([w for w, _ in pairs_ms])),
            "without_median_ms": float(np.median([n for _, n in pairs_ms]))}


def measure(label, with_graph, without_graph, pairs, train_reps, trains, rows):
    """One pair of graphs (or of chains): -> rows[label]; prints a line."""
    with_graph["graph"].replay()
    without_graph["graph"].replay()  # one untimed replay of each first
    torch.cuda.synchronize()
    record = difference(singles(with_graph, without_graph, pairs))
    record["train_us"] = None
    if train_reps:
        per_replay = [(train(with_graph, train_reps) - train(without_graph, train_reps)) * 1000.0 / train_reps
                      for _ in range(trains)]
        record["train_us"] = {"n": len(per_replay), "median": float(np.median(per_replay)), "min": float(min(per_replay)),
                              "max": float(max(per_replay))}
    ms = record["without_median_ms"]
    record["percent_of_block"] = 100.0 * record["median_us"] / 1000.0 / ms if ms else None
    rows[label] = record
    print(f"  {label:22s} without {ms:9.3f} ms, with {record['with_median_ms']:9.3f} ms | single replays: "
          f"{record['median_us']:+8.1f} µs (se {record['se_us']:.1f}, n {record['n']}), {record['percent_of_block']:+.4f} %"
          + (f" | trains: {record['train_us']['median']:+8.1f} µs a replay" if record["train_us"] else ""), flush=True)


class Chain:
    """The whole inference from graph set `key`, with what measure() and train() replay: a .replay()."""

    def __init__(self, blocks, key, noise):
        self.blocks, self.key, self.noise = blocks, key, noise

    def replay(self):
        self.blocks.replay(self.noise, key=self.key)


def main():
    args = parse_args()
    quotas = [int(x) for x in args.tpcs.split(",")]
    for name, count in (("--pairs", args.pairs), ("--train-reps", args.train_reps)):
        values = [int(x) for x in count.split(",")]
        if len(values) != len(quotas):
            raise SystemExit(f"{name} needs one number per quota ({len(quotas)})")
    pairs_of = dict(zip(quotas, (int(x) for x in args.pairs.split(","))))
    reps_of = dict(zip(quotas, (int(x) for x in args.train_reps.split(","))))
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = setup(args)
    if args.layout == "contract":
        contract_model(ctx["model"])
    computed, live = positions(ctx["model"], ctx["observation"], args.layout)
    ctx["positions_computed"] = computed
    blocks = make_blocks(args, ctx)
    masks, witness = StreamMasks(args.smctrl), SmidWitness(args.witness)
    rows, chain = {}, {}
    with torch.no_grad():
        blocks.capture()  # the base set, and every buffer filled by a real inference, as the quota runs have it
        blocks.replay(ctx["noise"])
        for quota in quotas:
            stream = torch.cuda.Stream() if quota == masks.tpcs else masks.masked_stream(masks.lowest(quota))
            for name in blocks.names:
                with_graph = blocks.capture_block(name, (WITH, name, quota), stream, witness=witness)
                without_graph = blocks.capture_block(name, (WITHOUT, name, quota), stream)
                seen = with_graph["seen"]
                seen.zero_()
                torch.cuda.synchronize()
                with_graph["graph"].replay()
                torch.cuda.synchronize()
                if witness.seen_sms(seen) != list(range(2 * quota)):
                    raise SystemExit(f"{name} under {quota} TPC(s): the witness ran on SMs {witness.seen_sms(seen)}")
                measure(f"{name} @ {quota} TPC", with_graph, without_graph, pairs_of[quota], reps_of[quota],
                        args.trains, rows)
            masks.clear(stream)
        # The whole inference: every graph of the chain with the node, and every graph without it.
        full = torch.cuda.Stream()
        blocks.capture(key=WITH, stream=full, witness=witness)
        blocks.capture(key=WITHOUT, stream=full)
        measure(f"whole inference ({len(blocks.prefix) + args.num_steps} graphs)",
                {"graph": Chain(blocks, WITH, ctx["noise"])}, {"graph": Chain(blocks, WITHOUT, ctx["noise"])},
                args.chain_pairs, args.chain_train_reps, args.trains, chain)
    summary = {
        "environment": {
            "host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0), "openpi_commit": ctx["commit"],
            "checkpoint_layout": ctx["cfg"].layout, "prompt_tokens": ctx["n_tokens"], "token_layout": args.layout,
            "positions_computed": computed, "positions_live": live, "num_steps": args.num_steps,
            "block_layers": split_of(args), "witness": str(args.witness),
            "timing": "CUDA events, no profiler", "load_seconds": {k: round(v, 1) for k, v in ctx["load_seconds"].items()},
        },
        "method": {
            "single": "one replay with the witness node and one without, by turns, each between its own events; "
                      "the difference pair by pair",
            "train": "N back-to-back replays of one graph between two events; the two trains' difference per replay",
            "quotas": quotas, "pairs": pairs_of, "train_reps": reps_of, "trains": args.trains,
            "chain_pairs": args.chain_pairs, "chain_train_reps": args.chain_train_reps,
        },
        "blocks": rows,
        "whole_inference": chain,
    }
    (args.out / "summary_witness.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / 'summary_witness.json'}", flush=True)


if __name__ == "__main__":
    main()
