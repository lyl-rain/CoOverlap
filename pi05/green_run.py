#!/usr/bin/env python3
"""The real block graphs under CUDA Green Contexts — task book §5.3's "bare operators, library operators and real
sub-graphs are accepted separately", for the board's second partition path.

The same block graphs, checkpoint and input as blocks_run.py (whose checks this mirrors one for one), but every
restricted graph was captured on a stream of a green context (pi05/greenctx.py), not on a TPC-masked stream:
    green_run.py check --out DIR   each block in a green context on the lowest n TPCs' SMs and in the complement
                                    of that split: the same state, bitwise, as its base graph; its witness read
                                    after a launch on an ordinary stream and on its own green stream; a graph of the
                                    primary context launched on the green stream; the whole chain, and the chain as
                                    the fixed partition runs it (VLM in one context, Expert in the other)
    green_run.py quota --out DIR   every block alone in a green context of 2, 4, .. 14 SMs (run it locked): the
                                    quota response, measured as blocks_run.py quota measures it under TPC masks
    green_run.py pair  --out DIR   task book §1.2's executions with the partition made by green contexts:
                                    pair_run.Pair as it is, given GreenShares where it asks for the stream masks
What is expected on the AGX Orin is what probe/greenctx_probe.cu measured on it (results/20261209-greenctx-acceptance):
a context of n SMs runs on SMs {0 .. n-1}, the complement of a split of the lowest n on {n .. 15}; a graph keeps
the partition of its capture on whichever stream it is launched, and a graph of the primary context runs on all 16
SMs, launched on a green stream too. Quotas are in TPCs (2 SMs each), as everywhere else in this project.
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
from blocks import stats, timed_ms  # noqa: E402
from blocks_run import add_split_options, compare, make_blocks, same_output, setup, split_of  # noqa: E402
from greenctx import GreenShares  # noqa: E402
from layout import LAYOUTS, contract_model, positions  # noqa: E402
from pair_run import LIST_MARKS, Pair, configurations, summarize  # noqa: E402
from partition import SmidWitness, cpu_cost_us  # noqa: E402

LOW, HIGH = "green", "green-high"  # set keys: the lowest n TPCs' context, and the complement of that split


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "quota", "pair"])
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--helpers", required=True, type=pathlib.Path, help="libctx_helpers.so (tools/build_ctx_helpers.sh)")
    p.add_argument("--witness", required=True, type=pathlib.Path, help="libsmid_witness.so (tools/build.sh)")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--num-steps", type=int, default=10)
    add_split_options(p)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path)
    p.add_argument("--tpcs", default=None, help="TPC quotas, as e.g. 1,2,4 (default: 1 through 7)")
    p.add_argument("--iters", type=int, default=20, help="quota: timed replays per block and quota")
    p.add_argument("--warmup", type=int, default=3)
    # pair_run.py's options of the pairing
    p.add_argument("--modes", default="serial,dual,fixed,return")
    p.add_argument("--launch", default="pipeline,stepwise")
    p.add_argument("--return-by", default="online", choices=["online", "boundary"])
    p.add_argument("--boundary", type=int, help="--return-by boundary: how many VLM sub-blocks run restricted")
    p.add_argument("--vlm-tpcs", default="4",
                   help="TPCs of the VLM side (the lowest ones, as a green context), one number or a list")
    p.add_argument("--expert-steps", type=int, default=1, help="denoise steps in the Expert unit")
    p.add_argument("--layout", choices=LAYOUTS, default="contract",
                   help="token layout the model computes (pi05/layout.py); contract = the layout the experiments "
                        "run in since 2026-12-10")
    args = p.parse_args()
    args.tpcs = [1, 2, 3, 4, 5, 6, 7] if args.tpcs is None else [int(x) for x in args.tpcs.split(",")]
    args.modes, args.launch = args.modes.split(","), args.launch.split(",")
    args.vlm_tpcs = [int(x) for x in args.vlm_tpcs.split(",")]
    args.groups = None  # the whole VLM, in chain order (pair_run.Pair fills it in)
    return args


def replay_on(graph, stream, witness):
    """Replay one graph of a Blocks set on `stream`; -> the SMs its witness ran on."""
    if graph["seen"] is None:
        raise SystemExit("a graph without the witness node cannot say where it ran")
    graph["seen"].zero_()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        graph["graph"].replay()
    torch.cuda.synchronize()
    return witness.seen_sms(graph["seen"])


def cmd_check(args, ctx, summary, shares):
    blocks = make_blocks(args, ctx)
    noise = ctx["noise"]
    witness = SmidWitness(args.witness)
    summary["blocks"] = {"names": blocks.names, "layer_blocks": blocks.layer_blocks, "num_steps": args.num_steps,
                         "block_layers": split_of(args)}
    summary["shares"] = {}
    records, primary_on_green, chains = [], [], []
    with torch.no_grad():
        blocks.capture()
        graphed = blocks.replay(noise)[0]
        summary["graph_repeat"] = compare(graphed, blocks.replay(noise)[0])
        # The reference graphs: the primary context, with the witness node like every graph read below.
        plain = torch.cuda.Stream()
        for name in blocks.names:
            blocks.capture_block(name, (name, "primary"), plain, witness=witness)
        primary_sms = {name: replay_on(blocks.sets[(name, "primary")][name], torch.cuda.current_stream(), witness)
                       for name in blocks.names}
        summary["primary_graphs_sms"] = primary_sms

        for tpcs in args.tpcs:
            low_sms, high_sms = shares.quota_sms(tpcs)
            low = shares.masked_stream(shares.lowest(tpcs))
            high = shares.masked_stream(shares.others(shares.lowest(tpcs)))
            summary["shares"][str(tpcs)] = {"low_sms": low_sms, "high_sms": high_sms,
                                            "granted": shares.splits[len(low_sms)]["granted"]}
            for name in blocks.names:
                low_key, high_key = (name, LOW, tpcs), (name, HIGH, tpcs)
                variant = blocks.capture_block(name, low_key, low, witness=witness)
                on_low = replay_on(variant, low, witness)  # launched on its own green stream
                variant["seen"].zero_()
                torch.cuda.synchronize()
                record = same_output(blocks, name, low_key)  # launched on the ordinary stream; `seen` read after it
                records.append({"block": name, "share": LOW, "tpcs": tpcs, "expected_sms": low_sms,
                                "seen_sms": witness.seen_sms(variant["seen"]), "seen_sms_on_its_stream": on_low,
                                **record})
                variant = blocks.capture_block(name, high_key, high, witness=witness)
                on_high = replay_on(variant, high, witness)
                variant["seen"].zero_()
                torch.cuda.synchronize()
                record = same_output(blocks, name, high_key)
                records.append({"block": name, "share": HIGH, "tpcs": tpcs, "expected_sms": high_sms,
                                "seen_sms": witness.seen_sms(variant["seen"]), "seen_sms_on_its_stream": on_high,
                                **record})
                # A graph of the primary context, launched on a green stream: the partition is the capture's.
                seen = replay_on(blocks.sets[(name, "primary")][name], low, witness)
                primary_on_green.append({"block": name, "tpcs": tpcs, "expected_sms": list(range(shares.sms)),
                                         "seen_sms": seen})
            # The whole chain with every graph in the low context, against the unmasked chain ...
            blocks.capture(key=(LOW, tpcs), stream=low)
            chains.append({"chain": "every graph in the low context", "tpcs": tpcs,
                           **compare(graphed, blocks.replay(noise, key=(LOW, tpcs))[0])})
            # ... and the chain as the fixed partition runs it: the VLM's graphs in one context, the Expert's in the other.
            plan = [(name, (name, LOW, tpcs)) for name in blocks.prefix] + [("expert", ("expert", HIGH, tpcs))] * args.num_steps
            chains.append({"chain": "VLM in the low context, Expert in its complement", "tpcs": tpcs,
                           **compare(graphed, blocks.replay_plan(plan, noise)[0])})
        summary["green_blocks"] = records
        summary["primary_graph_on_green_stream"] = primary_on_green
        summary["chains"] = chains

    print(f"blocks {blocks.names}; prompt {ctx['n_tokens']} tokens", flush=True)
    repeat = summary["graph_repeat"]
    print(f"  graph repeat: bitwise {repeat['bitwise_equal']}, max |diff| {repeat['max_abs_diff']:.3g}", flush=True)
    print("  graphs of the primary context, launched on an ordinary stream: " + "; ".join(
        f"{name} on {len(sms)} SMs" for name, sms in primary_sms.items()), flush=True)
    for tpcs in args.tpcs:
        share = summary["shares"][str(tpcs)]
        print(f"  split {tpcs} TPC(s): contexts of {share['granted']['low']} and {share['granted']['high']} SMs, "
              f"on SMs {share['low_sms'][0]}..{share['low_sms'][-1]} and {share['high_sms'][0]}..{share['high_sms'][-1]}",
              flush=True)
        for record in (r for r in records if r["tpcs"] == tpcs):
            print(f"    {record['block']:7s} in the {record['share']:10s}: SMs seen {record['seen_sms']} (on its own stream "
                  f"{record['seen_sms_on_its_stream']}), state bitwise {record['bitwise_equal']} "
                  f"({record['tensors_compared']} buffers" + (f", differing {record['differing']}" if record["differing"] else "")
                  + ")", flush=True)
        for record in (r for r in primary_on_green if r["tpcs"] == tpcs):
            print(f"    {record['block']:7s} of the primary context, launched on the green stream: SMs seen {record['seen_sms']}",
                  flush=True)
        for chain in (c for c in chains if c["tpcs"] == tpcs):
            print(f"    {chain['chain']}: bitwise {chain['bitwise_equal']}, max |diff| {chain['max_abs_diff']:.3g}", flush=True)


def cmd_quota(args, ctx, summary, shares):
    """blocks_run.py's quota run, graph for graph: here the restricted graphs were captured in green contexts."""
    blocks = make_blocks(args, ctx)
    blocks.capture()
    blocks.replay(ctx["noise"])  # every buffer now holds a real inference's values
    witness = SmidWitness(args.witness)
    summary["blocks"] = {"names": blocks.names, "layer_blocks": blocks.layer_blocks, "num_steps": args.num_steps,
                         "block_layers": split_of(args)}
    # Every row replays a graph that also holds the witness node, as under TPC masks: the rows differ in nothing
    # but where the graph was captured.
    plain = torch.cuda.Stream()
    for name in blocks.names:
        blocks.capture_block(name, (name, 8), plain, witness=witness)
    for tpcs in args.tpcs:
        stream = shares.masked_stream(shares.lowest(tpcs))
        for name in blocks.names:
            blocks.capture_block(name, (name, tpcs), stream, witness=witness)

    rows = []
    for quota in [shares.tpcs, *args.tpcs]:
        for name in blocks.names:
            key = (name, quota)
            seen = blocks.sets[key][name]["seen"]
            seen.zero_()
            blocks.replay_block(name, key)
            torch.cuda.synchronize()
            rows.append({"block": name, "tpcs": quota, "sms": shares.per_tpc * quota, "seen_sms": witness.seen_sms(seen),
                         **stats(timed_ms(lambda: blocks.replay_block(name, key), args.iters, args.warmup))})
    summary["quota"] = rows
    with open(args.out / "quota.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[n for n in rows[0] if n != "seen_sms"] + ["seen_sms"])
        writer.writeheader()
        writer.writerows({**row, "seen_sms": " ".join(map(str, row["seen_sms"]))} for row in rows)
    quota = {}
    for row in rows:
        quota.setdefault(row["block"], {})[row["tpcs"]] = row["median"]
    summary["quota_median_ms"] = quota
    print(f"prompt {ctx['n_tokens']} tokens; {args.iters} replays per cell, median ms", flush=True)
    for name, values in quota.items():
        print(f"  {name:7s}: " + "  ".join(f"{tpcs} TPC {ms:7.2f}" for tpcs, ms in values.items()), flush=True)


def cmd_pair(args, ctx, summary, shares):
    """pair_run.py's run with GreenShares where Pair asks for the stream masks: its summary files, its marks."""
    witness = SmidWitness(args.witness)
    t0 = time.perf_counter()
    with torch.no_grad():
        pair = Pair(ctx, args, shares, witness)
        print(f"graphs captured in {time.perf_counter() - t0:.1f} s; each graph alone ran on these SMs: "
              + "; ".join(f"{name} {sms if len(sms) < 6 else str(len(sms)) + ' SMs'}" for name, sms in pair.sms.items()),
              flush=True)
        corun = pair.corun_sms()
        for quota, record in corun.items():
            print(f"one fixed iteration, VLM {quota} TPCs, witnesses read after it: Expert done "
                  f"{record['expert_done_ms']:.1f} ms, sub-blocks ended {['%.1f' % x for x in record['vlm_block_end_ms']]} ms; "
                  + "; ".join(f"{name} on SMs {sms}" for name, sms in record["sms"].items()), flush=True)
        configs, notes = configurations(args, pair.vlm.prefix, shares.tpcs)
        rows = []
        for iteration in range(args.warmup + args.iters):
            for group, mode, launch, quota in configs:  # round robin: whatever drifts touches every execution alike
                print(f"  iteration {iteration}: {'+'.join(group)} {mode}/{launch}" + (f"@{quota}" if quota else ""),
                      flush=True)
                row = pair.run(mode, launch, quota, args.return_by, args.boundary, names=group)
                if iteration >= args.warmup:
                    rows.append({"iteration": iteration - args.warmup, **row})
        costs = {
            "graph_launch_expert_primary": cpu_cost_us(lambda: pair.expert.replay_block("expert")),
            "graph_launch_expert_green": cpu_cost_us(
                lambda: pair.expert.replay_block("expert", ("expert", pair.first_quota))),
            "graph_launch_vlm_primary": cpu_cost_us(lambda: pair.vlm.replay_block(pair.blocks[-1])),
            "graph_launch_vlm_green": cpu_cost_us(
                lambda: pair.vlm.replay_block(pair.blocks[-1], (pair.blocks[-1], pair.first_quota))),
        }
        sms = pair.sms
    summary["pair"] = {"path": "CUDA Green Contexts, one split per quota (pi05/greenctx.py)",
                       "groups": ["+".join(group) for group in args.groups],
                       "layer_blocks": pair.vlm.layer_blocks,
                       "quotas": {str(n): {"vlm_sms": shares.quota_sms(n)[0], "expert_sms": shares.quota_sms(n)[1]}
                                  for n in args.vlm_tpcs},
                       "expert_steps": args.expert_steps, "return_by": args.return_by, "boundary": args.boundary,
                       "iters": args.iters, "warmup": args.warmup, "cannot_run": notes,
                       "graph_sms": sms, "corun_sms": corun}
    summary["marks"] = "CUDA-event ms from the start line; vlm_after_expert_ms = vlm_done_ms - expert_done_ms"
    summary["executions"] = summarize(rows)
    summary["cpu_cost_us"] = costs
    (args.out / "summary_pairs.json").write_text(json.dumps(summary, indent=2) + "\n")
    marks = [name for name in rows[0] if name not in ("gaps", *LIST_MARKS)]
    with open(args.out / "pairs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=marks + list(LIST_MARKS))
        writer.writeheader()
        for row in rows:
            writer.writerow({**{name: row[name] for name in marks},
                             **{name: " ".join(f"{x:.3f}" for x in row[name]) for name in LIST_MARKS}})

    print(f"Expert unit {args.expert_steps} step(s); VLM quota(s) {args.vlm_tpcs} TPCs, as green contexts (the Expert "
          f"gets the complement); {args.iters} iterations after {args.warmup}", flush=True)
    for note in notes:
        print(f"  not run: {note}", flush=True)
    print(f"  {'execution':44s} {'expert done':>11s} {'vlm done':>9s} {'makespan':>9s} {'vlm after expert':>17s}"
          f"  block after the Expert   return latency", flush=True)
    for key, entry in summary["executions"].items():
        latency = entry["return_latency_ms"]
        print(f"  {key:44s} {entry['expert_done_ms']['median']:9.2f} ms {entry['vlm_done_ms']['median']:7.2f} ms"
              f" {entry['makespan_ms']['median']:7.2f} ms {entry['vlm_after_expert_ms']['median']:12.2f} ms"
              f"  {entry['after_expert_block']}"
              + (f"   {latency['median']:.3f} ms [{latency['min']:.3f}, {latency['max']:.3f}]" if latency else "")
              + f"   restricted {entry['restricted']}", flush=True)
    print("  CPU cost of a graph launch, median µs: " + ", ".join(f"{name} {cost['median']:.1f}" for name, cost in costs.items()),
          flush=True)
    print(f"wrote {args.out / 'pairs.csv'} and summary_pairs.json", flush=True)


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = setup(args)
    if args.layout == "contract":  # the model itself hands every caller the input of the contract layout
        contract_model(ctx["model"])
    computed, live = positions(ctx["model"], ctx["observation"], args.layout)
    ctx["positions_computed"] = computed
    shares = GreenShares(args.helpers)
    summary = {
        "environment": {
            "host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0), "openpi_commit": ctx["commit"],
            "checkpoint": str(args.checkpoint), "checkpoint_layout": ctx["cfg"].layout,
            "prompt_tokens": ctx["n_tokens"], "token_layout": args.layout, "positions_computed": computed,
            "positions_live": live, "num_steps": args.num_steps, "layers_per_block": args.layers_per_block,
            "block_layers": split_of(args), "witness": str(args.witness), "helpers": str(args.helpers),
            "path": f"CUDA Green Contexts: {shares.sms} SMs, the smallest partition the driver reports {shares.min_partition}",
            "kernels": "openpi eager kernels, each block one CUDA graph over fixed buffers, captured in a green context",
            "load_seconds": {k: round(v, 1) for k, v in ctx["load_seconds"].items()},
        },
    }
    print(f"loaded; token layout {args.layout}: {computed} positions computed, {live} live; prompt {ctx['n_tokens']} tokens; "
          f"{shares.sms} SMs, smallest green context {shares.min_partition} SMs", flush=True)
    with torch.no_grad():
        {"check": cmd_check, "quota": cmd_quota, "pair": cmd_pair}[args.mode](args, ctx, summary, shares)
    (args.out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / f'summary_{args.mode}.json'}", flush=True)
    failed = failed_checks(summary)
    shares.close()
    if failed:
        raise SystemExit(f"not as it should be: {failed}")


def failed_checks(summary):
    """-> the checks of the check mode that did not pass: a comparison that is not bitwise equal, or a graph that
    did not run on the SMs its share names"""
    failed = []
    if "graph_repeat" in summary and not summary["graph_repeat"]["bitwise_equal"]:
        failed.append("graph repeat differs")
    for record in summary.get("green_blocks", []):
        if not record["bitwise_equal"]:
            failed.append(f"{record['block']} in the {record['share']} under {record['tpcs']} TPC(s): differs in "
                          f"{record['differing']}")
        for field in ("seen_sms", "seen_sms_on_its_stream"):
            if record[field] != record["expected_sms"]:
                failed.append(f"{record['block']} in the {record['share']} under {record['tpcs']} TPC(s) ran on SMs "
                              f"{record[field]} ({field}), expected {record['expected_sms']}")
    for record in summary.get("primary_graph_on_green_stream", []):
        if record["seen_sms"] != record["expected_sms"]:
            failed.append(f"{record['block']} of the primary context launched on a green stream ({record['tpcs']} TPC(s)) "
                          f"ran on SMs {record['seen_sms']}, expected {record['expected_sms']}")
    for chain in summary.get("chains", []):
        if not chain["bitwise_equal"]:
            failed.append(f"chain '{chain.get('chain', 'masked')}' under {chain['tpcs']} TPC(s) differs")
    for r in summary.get("quota", []):
        if r["seen_sms"] != list(range(r["sms"])):
            failed.append(f"{r['block']} under {r['tpcs']} TPC(s) ran on SMs {r['seen_sms']}, expected {list(range(r['sms']))}")
    return failed


if __name__ == "__main__":
    main()
