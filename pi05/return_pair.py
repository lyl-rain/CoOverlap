#!/usr/bin/env python3
"""实验三 — the elastic-return opportunity (the user's design of 2026-14-12), as five local pairings of a refresh's
second beat, all in one process on pair_run.Pair's proven machinery (the pairing grid came from it).

The second beat: a prefix of SigLIP + 2 PaliGemma layers has run once (real activations, the machinery's own
prefix replay); beside it the Expert job of 10 denoise steps, VLM 2 TPCs / Expert 6 TPCs, SM mask, locked clocks.
The two splits:
    A  2,6,1,6,3   pg1 = the 6-layer block, pg2 = the 1-layer tail
    B  2,7,6,3     pg1 = the 7-layer block
The five configurations (5 warm-ups + 30 measured rounds each, round robin, so drift touches every one alike):
    E0  A, pg1                    fixed, pipeline   the 6-layer reference
    E1  B, pg1                    fixed, pipeline   the 7-layer reference (A6's other side: 7 layers both)
    E2  A, pg1+pg2                fixed, pipeline   the 6+1 split, enqueued together
    E3  A, pg1+pg2                fixed, stepwise   the host submits the tail at block6's completion
    E4  A, pg1+pg2                return, stepwise  at the boundary the host asks the Expert's GPU completion
                                                    event (pair_run's return-by online): finished -> the tail
                                                    runs with all TPCs (returned); not -> the tail stays masked
Every measured run records (CUDA-event ms from the start line): expert_done_ms, block6_done_ms (the first
sub-block's end), tail_start_ms, tail_done_ms, returned (the tail ran unrestricted), restricted, the joint
(makespan, both sides done), dt_ms = block6_done - expert_done (the user's Δt; positive = the Expert finished
first), return_latency_ms, and — from the smid witness, its counters zeroed before the run — the SMs the Expert
graph, the 6-layer block and the tail actually ran on. Case A of the user's sketch = returned; case B = not.

Usage (tools/pi05_pair.sh fills in the paths): return_pair.py --out DIR [--iters 30] [--warmup 5]
Timed runs go through tools/run_locked.sh. The reading of the figures is the student's.
"""
import argparse
import csv
import json
import pathlib
import statistics
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from blocks_run import add_split_options, make_blocks, setup  # noqa: E402
from layout import LAYOUTS, contract_model, positions  # noqa: E402
from pair_run import Pair  # noqa: E402
from partition import SmidWitness, StreamMasks  # noqa: E402

SPLIT_A = "2,6,1,6,3"   # pg1 = 6 layers (the block), pg2 = 1 layer (the tail)
SPLIT_B = "2,7,6,3"     # pg1 = 7 layers (the unsplit reference)
# the second round's splits (the user's table, phase 2): the same second beat, cut 3+1 or 3+2, at the 1/7 quota —
# there the Expert finishes ~12 ms before the 3-layer block, so the boundary meets a finished Expert
SPLIT_C = "2,3,1,6,6"   # pg1 = 3 layers (the block), pg2 = 1 layer (the tail)
SPLIT_D = "2,3,2,5,6"   # pg1 = 3 layers (the block), pg2 = 2 layers (the tail)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--smctrl", required=True, type=pathlib.Path)
    p.add_argument("--witness", required=True, type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--num-steps", type=int, default=10)
    add_split_options(p)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path)
    p.add_argument("--layout", choices=LAYOUTS, default="contract")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--vlm-tpcs", type=int, default=2, help="the VLM's TPCs (the lowest ones); the Expert gets the rest")
    p.add_argument("--expert-steps", type=int, default=10, help="denoise steps in the Expert job")
    p.add_argument("--split-a", default=None, help="override the A split, e.g. 2,3,1,6,6 (its pg1 = the block)")
    p.add_argument("--phase2", action="store_true",
                   help="the second round: two runs only — the split's 3-layer block + its tail as fixed/stepwise "
                        "and return/stepwise (30 each), at --vlm-tpcs; --split-a names the split")
    return p.parse_args()


def namespace(args, block_layers, groups):
    """pair_run.Pair reads the split and the groups off its args: one namespace per split."""
    clone = argparse.Namespace(**{**vars(args), "block_layers": block_layers, "groups": groups,
                                  "vlm_tpcs": [args.vlm_tpcs]})   # Pair reads the quotas as a list
    return clone


def check_split(label, pair, want_layers):
    """the split must give the experiment's blocks their layer counts (pg1 of A = 6 + pg2 = 1; pg1 of B = 7)"""
    got = [hi - lo for lo, hi in (pair.vlm.layer_blocks[i] for i in range(1, len(want_layers) + 1))]
    if got != want_layers:
        raise SystemExit(f"split {label} ({SPLIT_A if label == 'A' else SPLIT_B}) gives blocks pg1.. {got} layers, "
                         f"the experiment needs {want_layers}")


def zeros(graphs):
    for graph in graphs:
        graph["seen"].zero_()


def sms_of(witness, graph):
    return witness.seen_sms(graph["seen"])


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = setup(args)
    if args.layout == "contract":
        contract_model(ctx["model"])
    computed, live = positions(ctx["model"], ctx["observation"], args.layout)
    ctx["positions_computed"] = computed
    print(f"loaded; token layout {args.layout}: {computed} positions computed, {live} live; "
          f"prompt {ctx['n_tokens']} tokens", flush=True)
    masks, witness = StreamMasks(args.smctrl), SmidWitness(args.witness)
    quota = args.vlm_tpcs   # the scalar quota every run runs at
    split_a = args.split_a or SPLIT_A
    if args.phase2:
        sizes = [int(x) for x in split_a.split(",")]
        configs = [("F", "A", "fixed", "stepwise", ["pg1", "pg2"]),
                   ("R", "A", "return", "stepwise", ["pg1", "pg2"])]
    else:
        sizes = None
        configs = [
            ("E0", "A", "fixed", "pipeline", ["pg1"]),
            ("E1", "B", "fixed", "pipeline", ["pg1"]),
            ("E2", "A", "fixed", "pipeline", ["pg1", "pg2"]),
            ("E3", "A", "fixed", "stepwise", ["pg1", "pg2"]),
            ("E4", "A", "return", "stepwise", ["pg1", "pg2"]),
        ]
    with torch.no_grad():
        pairs = {"A": Pair(ctx, namespace(args, split_a, [["pg1"], ["pg1", "pg2"]]), masks, witness)}
        if not args.phase2:
            pairs["B"] = Pair(ctx, namespace(args, SPLIT_B, [["pg1"]]), masks, witness)
            check_split("B", pairs["B"], [7])
        if args.phase2:
            check_split("A", pairs["A"], [sizes[1], sizes[2]])
        else:
            check_split("A", pairs["A"], [6, 1])
        print("graphs captured; the six-layer block alone ran on "
              f"{pairs['A'].sms.get('pg1 @ ' + str(masks.lowest(quota)), 'n/a')} and the Expert on "
              f"{pairs['A'].sms.get('expert @ ' + str(masks.others(masks.lowest(quota))), 'n/a')}", flush=True)
        rows = []
        for iteration in range(args.warmup + args.iters):
            measured = iteration >= args.warmup
            for name, side, mode, launch, names in configs:
                pair = pairs[side]
                graphs = [pair.vlm.sets[None][n] for n in names] \
                    + [pair.vlm.sets[(n, quota)][n] for n in names] \
                    + [pair.expert.sets[None]["expert"], pair.expert.sets[("expert", quota)]["expert"]]
                if measured:
                    zeros(graphs)
                row = pair.run(mode, launch, quota, names=names)
                if not measured:
                    continue
                restricted = row["restricted"]
                tail_graph = (pair.vlm.sets[(names[-1], quota)][names[-1]]
                              if restricted[-1] == "1" else pair.vlm.sets[None][names[-1]])
                block_graph = pair.vlm.sets[(names[0], quota)][names[0]]
                expert_graph = pair.expert.sets[("expert", quota)]["expert"]
                ends = row["vlm_block_end_ms"]
                rows.append({
                    "config": name, "iteration": iteration - args.warmup, "mode": mode, "launch": launch,
                    "blocks": "+".join(names), "quota": quota,
                    "expert_done_ms": row["expert_done_ms"],
                    "block6_done_ms": ends[0],
                    "tail_start_ms": row["vlm_block_start_ms"][1] if len(ends) > 1 else "",
                    "tail_done_ms": ends[-1],
                    "joint_done_ms": row["makespan_ms"],
                    "dt_ms": ends[0] - row["expert_done_ms"],
                    "returned": (restricted[-1] == "0") if len(ends) > 1 else "",
                    "restricted": restricted,
                    "return_latency_ms": row["return_latency_ms"] if row["return_latency_ms"] is not None else "",
                    "tail_sms": " ".join(map(str, sms_of(witness, tail_graph))),
                    "block_sms": " ".join(map(str, sms_of(witness, block_graph))),
                    "expert_sms": " ".join(map(str, sms_of(witness, expert_graph))),
                })
                print(f"  {name} it {rows[-1]['iteration']}: expert {rows[-1]['expert_done_ms']:.2f}, block6 "
                      f"{rows[-1]['block6_done_ms']:.2f}, tail {rows[-1]['tail_start_ms'] if rows[-1]['tail_start_ms'] != '' else '-'}"
                      f"→{rows[-1]['tail_done_ms']:.2f}, joint {rows[-1]['joint_done_ms']:.2f}, returned "
                      f"{rows[-1]['returned']}, tail SMs {rows[-1]['tail_sms']}", flush=True)
    marks = [k for k in rows[0] if k not in ("tail_sms", "block_sms", "expert_sms")]
    with open(args.out / "return_pairs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=marks + ["tail_sms", "block_sms", "expert_sms"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "environment": {"splits": {"A": SPLIT_A, "B": SPLIT_B}, "vlm_tpcs": args.vlm_tpcs,
                        "expert_steps": args.expert_steps, "iters": args.iters, "warmup": args.warmup,
                        "layout": args.layout, "prompt_tokens": ctx["n_tokens"],
                        "positions_computed": computed},
        "note": "returned = the tail was submitted after the Expert's GPU completion (pair_run's return-by online): "
                "case A of the user's sketch; not returned = case B",
    }
    (args.out / "summary_return_pair.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / 'return_pairs.csv'} ({len(rows)} measured runs) and summary_return_pair.json", flush=True)


if __name__ == "__main__":
    main()
