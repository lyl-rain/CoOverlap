#!/usr/bin/env python3
"""Task book §1.2 on the block graphs: one Expert unit and one group of VLM sub-blocks, the same input, in four
executions, with the Expert's completion marked and the VLM's completion after it.

Executions (--modes):
    serial   the Expert unit and then the VLM group on one stream (--serial-order vlm-first reverses it)
    dual     two streams, no partition
    fixed    a partition fixed for the whole round: the VLM graphs were captured for --vlm-tpcs TPCs, the
             Expert graph for the other TPCs (a list of quotas gives one fixed and one return per quota)
    return   as fixed while the Expert runs; once its GPU completion event is seen, the VLM sub-blocks not yet
             started run with all TPCs (--return-by). A group of one sub-block has nothing left to return to.

How the VLM sub-blocks are launched (--launch), so that executions can be compared like with like:
    pipeline  the host enqueues every sub-block before the start and is not involved again
    stepwise  one sub-block in flight: the host waits for its end event, then chooses and launches the next
              (task book §3.3: bounded in-flight work, so that a boundary can choose the path)

--return-by online    needs stepwise: before each launch the host asks the Expert's completion event
           boundary   the first --boundary sub-blocks run restricted; the next one waits on that event

Groups (--groups): several VLM sub-block groups can share one run. The per-sub-block pairing table of task book
§3.2 comes from one single-block group per sub-block (e.g. "siglip;pg0;pg1;pg2").

The marks of an iteration are CUDA-event times from a common start line (StartGate: both streams wait on an
event behind a gate kernel that holds for 50 ms, so they start together however long the host took to enqueue):
when each Expert step and each VLM sub-block ended, when the GPU picked up each sub-block. From them: makespan,
the time between the Expert's completion and the VLM's, and the gaps between sub-blocks.

Once per run: the SMs each graph ran on — each graph alone, and read again after one fixed-partition iteration
in which the Expert graph and every VLM graph ran together; the CPU cost of a graph launch and of a stream-mask
change; and the latency from setting a stream mask to the next operator running under it (task book §3.3).

Usage (tools/pi05_pair.sh fills in the paths): pair_run.py --out DIR [--iters N] [--modes ...] [--launch ...]
Timed runs go through tools/run_locked.sh. Which sub-block group, quota split, number of Expert steps and
launch discipline to compare is the experiment's decision; the defaults are placeholders.

--layout is the token layout the model computes (pi05/layout.py): contract by default — the layout the
experiments run in since 2026-12-10 — or openpi, 968 positions of which 561 are live, what every number
before that day was taken in. In the contract one the model's own _preprocess_observation hands every
caller — sample_actions, the blocks, the graphs — the same input: the views whose mask is true and the
caller the same input: the views whose mask is true and the prompt's own tokens (as in blocks_run.py).
"""
import argparse
import csv
import json
import pathlib
import platform
import socket
import statistics
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from blocks import stats  # noqa: E402
from blocks_run import add_split_options, make_blocks, setup, split_of  # noqa: E402
from partition import SmidWitness, StartGate, StreamMasks, cpu_cost_us  # noqa: E402
from layout import LAYOUTS, contract_model, positions  # noqa: E402

LIST_MARKS = ("expert_step_end_ms", "vlm_block_start_ms", "vlm_block_end_ms")
MAIN_MARKS = ("expert_done_ms", "vlm_done_ms", "makespan_ms", "vlm_after_expert_ms", "vlm_gap_ms")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--smctrl", required=True, type=pathlib.Path,
                   help="libsmctrl.so built with this board's stream-mask offset (tools/build.sh)")
    p.add_argument("--witness", required=True, type=pathlib.Path,
                   help="libsmid_witness.so: the smid witness and the start gate (tools/build.sh)")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--num-steps", type=int, default=10)
    add_split_options(p)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path)
    p.add_argument("--modes", default="serial,dual,fixed,return")
    p.add_argument("--launch", default="pipeline,stepwise")
    p.add_argument("--return-by", default="online", choices=["online", "boundary"])
    p.add_argument("--boundary", type=int, help="--return-by boundary: how many VLM sub-blocks run restricted")
    p.add_argument("--serial-order", default="expert-first", choices=["expert-first", "vlm-first"])
    p.add_argument("--vlm-blocks", default=None,
                   help="the VLM sub-block group, in chain order (default: every sub-block of the split)")
    p.add_argument("--groups", default=None,
                   help="several VLM sub-block groups in one run, ';'-separated, each a comma-separated list in "
                        "chain order (the per-sub-block pairing table of task book §3.2 comes from single-block "
                        "groups, e.g. siglip;pg0;pg1;pg2). Default: the one group of --vlm-blocks")
    p.add_argument("--vlm-tpcs", default="4",
                   help="TPCs of the VLM side (the lowest ones), one number or a list; the Expert gets the others")
    p.add_argument("--expert-steps", type=int, default=1, help="denoise steps in the Expert unit")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--layout", choices=LAYOUTS, default="contract",
                   help="token layout the model computes: contract = only the views whose mask is true and the "
                        "prompt's own tokens (the default — the layout the experiments run in since 2026-12-10: "
                        "561 positions for the contract checkpoint's fixed input); openpi = the LIBERO inference "
                        "transforms as they are (968 positions, 561 live)")
    args = p.parse_args()
    args.modes = args.modes.split(",")
    args.launch = args.launch.split(",")
    args.vlm_tpcs = [int(x) for x in args.vlm_tpcs.split(",")]
    # None until the split is known: the default group is every sub-block of the VLM, in chain order
    args.groups = ([group.split(",") for group in args.groups.split(";")] if args.groups
                   else ([args.vlm_blocks.split(",")] if args.vlm_blocks else None))
    return args


def timed():
    return torch.cuda.Event(enable_timing=True)


def histogram(values):
    counts = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return counts


def short(sms):
    """A list of SM ids as it is printed: in full when short, else as a count."""
    return sms if len(sms) < 6 else f"{len(sms)} SMs"


class Pair:
    """One Expert unit beside groups of VLM sub-blocks, on the same model and the same input.

    The Expert side is an inference whose prefix has run: its Expert graphs read that prefix's key/value cache
    and work on its noise buffer. The VLM side is a second Blocks object on the same input — as in a pipeline,
    where the Expert of one cycle meets the VLM of the next — so neither side overwrites what the other reads.
    Every graph holds the witness node, masked or not: the executions differ in nothing but the mask."""

    def __init__(self, ctx, args, masks, witness):
        def make():
            return make_blocks(args, ctx)

        self.expert, self.vlm = make(), make()
        self.expert.capture(witness=witness)
        self.vlm.capture(witness=witness)
        self.expert.replay_plan([(name, None) for name in self.expert.prefix], ctx["noise"])
        self.vlm.replay_plan([(name, None) for name in self.vlm.prefix], ctx["noise"])
        args.groups = args.groups or [list(self.vlm.prefix)]
        self.groups, self.steps, self.witness = args.groups, args.expert_steps, witness
        used = {name for group in self.groups for name in group}
        self.blocks = [name for name in self.vlm.prefix if name in used]  # every sub-block a group uses, in order
        # For every quota: the VLM side's graphs on the lowest n TPCs, the Expert's on the others.
        self.tpcs = {n: (masks.lowest(n), masks.others(masks.lowest(n))) for n in args.vlm_tpcs}
        self.sms = {f"{name} full": witness.sms_of(self.vlm.sets[None][name]) for name in self.blocks}
        self.sms["expert full"] = witness.sms_of(self.expert.sets[None]["expert"])
        for n, (vlm_tpcs, expert_tpcs) in self.tpcs.items():
            vlm_stream, expert_stream = masks.masked_stream(vlm_tpcs), masks.masked_stream(expert_tpcs)
            graphs = {name: self.vlm.capture_block(name, (name, n), vlm_stream, witness=witness)
                      for name in self.blocks}
            graphs["expert"] = self.expert.capture_block("expert", ("expert", n), expert_stream, witness=witness)
            masks.clear(vlm_stream)
            masks.clear(expert_stream)
            self.sms.update({f"{name} @ {vlm_tpcs}": witness.sms_of(graph) for name, graph in graphs.items()})
        self.first_quota = args.vlm_tpcs[0]
        self.gate = StartGate(args.witness)

    def run(self, mode, launch, quota=None, return_by="online", boundary=None, order="expert-first", names=None):
        """One iteration of one execution (at VLM quota `quota` TPCs where the execution has one) -> its marks,
        in ms from the start line."""
        expert, vlm = self.expert, self.vlm
        names = self.groups[0] if names is None else names
        expert_key = ("expert", quota) if mode in ("fixed", "return") else None

        def vlm_key(name):
            return (name, quota) if mode in ("fixed", "return") else None

        serial = mode == "serial"
        v = torch.cuda.Stream()
        e = v if serial else torch.cuda.Stream()
        expert_done = timed()
        expert_marks, start, end, restricted = [], [], [], []

        def expert_work():
            for k in range(self.steps):
                expert.timestep.copy_(expert.times[k])
                expert.replay_block("expert", expert_key)
                expert_marks.append(timed())
                expert_marks[-1].record(e)
            expert_done.record(e)

        def vlm_block(i):
            if mode == "return":
                if return_by == "online":
                    limit = not expert_done.query()  # the Expert's GPU completion, not a CPU thread's return
                else:
                    limit = i < boundary
                    if not limit and all(restricted):
                        v.wait_event(expert_done)  # no TPCs back before the Expert has finished on the GPU
            else:
                limit = mode == "fixed"
            start.append(timed())
            start[-1].record(v)
            vlm.replay_block(names[i], vlm_key(names[i]) if limit else None)
            end.append(timed())
            end[-1].record(v)
            restricted.append(limit)

        self.gate.arm([v] if serial else [v, e])
        with torch.no_grad(), torch.cuda.stream(v):
            if not serial or order == "expert-first":
                with torch.cuda.stream(e):
                    expert_work()
            vlm_block(0)  # enqueued before the start, in every execution
            if launch == "pipeline":
                for i in range(1, len(names)):
                    vlm_block(i)
            if launch == "stepwise":
                for i in range(1, len(names)):
                    end[i - 1].synchronize()  # the GPU has finished sub-block i-1: one sub-block in flight
                    vlm_block(i)
            if serial and order == "vlm-first":
                expert_work()
        torch.cuda.synchronize()

        def ms(event):
            return self.gate.go.elapsed_time(event)

        expert_done_ms = ms(expert_done)
        starts, ends = [ms(x) for x in start], [ms(x) for x in end]
        freed = next((i for i, limit in enumerate(restricted) if not limit), None) if mode == "return" else None
        gaps = [starts[i] - ends[i - 1] for i in range(1, len(names))]
        if launch == "pipeline" and max(gaps, default=0.0) > 1.0:
            raise RuntimeError(f"{mode}/{launch}: {max(gaps):.1f} ms between sub-blocks that were all enqueued "
                               "before the start: the host was late, these marks are no measurement")
        return {
            "vlm_blocks": "+".join(names),
            "mode": mode, "launch": launch, "quota": quota if mode in ("fixed", "return") else None,
            "return_by": return_by if mode == "return" else "",
            "expert_done_ms": expert_done_ms,
            "vlm_done_ms": ends[-1],
            "makespan_ms": max(expert_done_ms, ends[-1]),
            "vlm_after_expert_ms": ends[-1] - expert_done_ms,
            # the first sub-block that started after the Expert completed: the "subsequent work" of §1.2
            "after_expert_block": next((i for i, s in enumerate(starts) if s >= expert_done_ms), None),
            "restricted": "".join("1" if limit else "0" for limit in restricted),
            "return_latency_ms": starts[freed] - expert_done_ms if freed is not None else None,
            "vlm_gap_ms": statistics.median(gaps) if gaps else 0.0,
            "gaps": gaps,
            "expert_step_end_ms": [ms(x) for x in expert_marks],
            "vlm_block_start_ms": starts,
            "vlm_block_end_ms": ends,
        }

    def corun_sms(self):
        """The direct form of "real operators run at the same time" (task book §2.1): one fixed-partition iteration
        per quota in which the Expert graph and every VLM graph take part, and only afterwards the witness of each
        graph is read. -> {quota: {"sms": {graph: [SMs]}, "expert_done_ms", "vlm_block_end_ms"}}"""
        out = {}
        for quota in self.tpcs:
            graphs = {"expert": self.expert.sets[("expert", quota)]["expert"]}
            graphs.update({name: self.vlm.sets[(name, quota)][name] for name in self.blocks})
            for graph in graphs.values():
                graph["seen"].zero_()
            torch.cuda.synchronize()
            row = self.run("fixed", "pipeline", quota, names=self.blocks)
            out[quota] = {"sms": {name: self.witness.seen_sms(graph["seen"]) for name, graph in graphs.items()},
                          "expert_done_ms": row["expert_done_ms"],
                          "vlm_block_end_ms": row["vlm_block_end_ms"]}
        return out


def cpu_costs(pair, masks):
    """CPU time of one graph launch (full and masked graphs) and of one stream-mask change, in µs."""
    stream = torch.cuda.Stream()
    launches = {
        "expert_full": lambda: pair.expert.replay_block("expert"),
        "expert_masked": lambda: pair.expert.replay_block("expert", ("expert", pair.first_quota)),
        "vlm_full": lambda: pair.vlm.replay_block(pair.blocks[-1]),
        "vlm_masked": lambda: pair.vlm.replay_block(pair.blocks[-1], (pair.blocks[-1], pair.first_quota)),
    }
    costs = {f"graph_launch_{name}": cpu_cost_us(fn, iters=20) for name, fn in launches.items()}
    quota = pair.tpcs[pair.first_quota][0]

    def change():
        nonlocal quota
        quota = masks.others(quota)
        masks.set(stream, quota)

    costs["stream_mask_change"] = cpu_cost_us(change)
    masks.clear(stream)
    return costs


def mask_set_to_effect(masks, witness, quota, iters=50):
    """Task book §3.3's "latency from setting to the next operator taking effect", for a stream mask. An event is
    recorded on an idle stream, the mask is set from the host, and the smid probe is launched right behind it; the
    GPU time from that event to an event behind the probe, with the set and without it, in µs. The probe's SMs
    show that each set had taken effect for the very next launch."""
    stream = torch.cuda.Stream()
    seen = witness.buffer()
    inside, outside = masks.lowest(quota), masks.others(masks.lowest(quota))
    result = {}
    for label in ("with_set", "without_set"):
        if label == "without_set":
            masks.set(stream, inside)
        gpu_us, sms = [], []
        for i in range(iters):
            before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            seen.zero_()
            torch.cuda.synchronize()
            before.record(stream)
            if label == "with_set":
                masks.set(stream, inside if i % 2 == 0 else outside)
            with torch.cuda.stream(stream):
                witness.record(seen)
            after.record(stream)
            torch.cuda.synchronize()
            gpu_us.append(before.elapsed_time(after) * 1000)
            sms.append(tuple(witness.seen_sms(seen)))
        masks.clear(stream)
        result[label] = {"gpu_us": stats(gpu_us), "probe_sms": [list(s) for s in sorted(set(sms))]}
    result["set_to_effect_us"] = {  # the set call, as the GPU saw it: the difference between the two
        "median": result["with_set"]["gpu_us"]["median"] - result["without_set"]["gpu_us"]["median"]}
    return result


def summarize(rows):
    """The marks of every execution: median [min, max], and how often each boundary came out"""
    groups = {}
    for row in rows:
        key = "/".join(x for x in (row["vlm_blocks"], row["mode"], row["launch"], row["return_by"],
                                   f"@{row['quota']} TPCs" if row["quota"] else "") if x)
        groups.setdefault(key, []).append(row)
    summary = {}
    for key, group in groups.items():
        entry = {"n": len(group)}
        for mark in MAIN_MARKS:
            entry[mark] = stats([row[mark] for row in group])
        latencies = [row["return_latency_ms"] for row in group if row["return_latency_ms"] is not None]
        entry["return_latency_ms"] = stats(latencies) if latencies else None
        entry["after_expert_block"] = histogram(row["after_expert_block"] for row in group)
        entry["restricted"] = histogram(row["restricted"] for row in group)
        summary[key] = entry
    return summary


def configurations(args, prefix, tpcs):
    """-> ([(group, mode, launch, quota)], [why an execution cannot run]); quota is None where it plays no part"""
    if not all(1 <= n < tpcs for n in args.vlm_tpcs):
        raise SystemExit(f"--vlm-tpcs must leave at least one of the {tpcs} TPCs to each side")
    for group in args.groups:
        if [name for name in prefix if name in group] != group:
            raise SystemExit(f"--groups / --vlm-blocks: {group} is not a group of {prefix} in chain order")
    if not 1 <= args.expert_steps <= args.num_steps:
        raise SystemExit(f"--expert-steps must be between 1 and --num-steps {args.num_steps}")
    if "return" in args.modes and args.return_by == "boundary" and args.boundary is None:
        raise SystemExit("--return-by boundary needs --boundary")
    configs, notes = [], set()
    for group in args.groups:
        for quota in [None, *args.vlm_tpcs]:
            for launch in args.launch:
                for mode in args.modes:
                    if (mode in ("fixed", "return")) != (quota is not None):
                        continue
                    if mode == "return" and launch == "pipeline" and args.return_by == "online":
                        notes.add("return/pipeline: an online return needs the host at the boundaries")
                    elif mode == "return" and len(group) == 1:
                        notes.add("return for a single-sub-block group: nothing is left to run after the Expert")
                    else:
                        configs.append((group, mode, launch, quota))
    return configs, sorted(notes)


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = setup(args)
    if args.layout == "contract":  # the model itself hands every caller the input of the contract layout
        contract_model(ctx["model"])
    computed, live = positions(ctx["model"], ctx["observation"], args.layout)
    ctx["positions_computed"] = computed
    print(f"loaded; token layout {args.layout}: {computed} positions computed, {live} live; "
          f"prompt {ctx['n_tokens']} tokens", flush=True)
    masks, witness = StreamMasks(args.smctrl), SmidWitness(args.witness)
    with torch.no_grad():
        pair = Pair(ctx, args, masks, witness)
        print("graphs captured; each graph alone ran on these SMs: "
              + "; ".join(f"{name} {short(sms)}" for name, sms in pair.sms.items()), flush=True)
        corun = pair.corun_sms()
        for quota, record in corun.items():
            print(f"one fixed iteration, VLM {quota} TPCs, witnesses read after it: Expert done "
                  f"{record['expert_done_ms']:.1f} ms, sub-blocks ended {['%.1f' % x for x in record['vlm_block_end_ms']]} ms; "
                  + "; ".join(f"{name} on SMs {sms}" for name, sms in record["sms"].items()), flush=True)
        configs, notes = configurations(args, pair.vlm.prefix, masks.tpcs)
        rows = []
        for iteration in range(args.warmup + args.iters):
            # round robin: whatever drifts during the run touches every execution alike
            for group, mode, launch, quota in configs:
                print(f"  iteration {iteration}: {'+'.join(group)} {mode}/{launch}" + (f"@{quota}" if quota else ""),
                      flush=True)
                row = pair.run(mode, launch, quota, args.return_by, args.boundary, args.serial_order, names=group)
                if iteration >= args.warmup:
                    rows.append({"iteration": iteration - args.warmup, **row})
        costs = cpu_costs(pair, masks)
        mask_latency = mask_set_to_effect(masks, witness, pair.first_quota)
    summary = {
        "environment": {
            "host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0), "openpi_commit": ctx["commit"],
            "checkpoint": str(args.checkpoint), "checkpoint_layout": ctx["cfg"].layout,
            "prompt_tokens": ctx["n_tokens"], "num_steps": args.num_steps,
            "token_layout": args.layout, "positions_computed": computed, "positions_live": live,
            "layers_per_block": args.layers_per_block, "block_layers": split_of(args),
            "load_seconds": {k: round(v, 1) for k, v in ctx["load_seconds"].items()},
        },
        "pair": {"groups": ["+".join(group) for group in args.groups],
                 "layer_blocks": pair.vlm.layer_blocks,
                 "quotas": {str(n): {"vlm_tpcs": v, "expert_tpcs": e} for n, (v, e) in pair.tpcs.items()},
                 "expert_steps": args.expert_steps, "serial_order": args.serial_order,
                 "return_by": args.return_by, "boundary": args.boundary, "iters": args.iters,
                 "warmup": args.warmup, "cannot_run": notes, "graph_sms": pair.sms, "corun_sms": corun},
        "marks": "CUDA-event ms from the start line; vlm_after_expert_ms = vlm_done_ms - expert_done_ms",
        "executions": summarize(rows),
        "cpu_cost_us": costs,
        "mask_set_to_effect": mask_latency,
    }
    (args.out / "summary_pairs.json").write_text(json.dumps(summary, indent=2) + "\n")
    marks = [name for name in rows[0] if name not in ("gaps", *LIST_MARKS)]
    with open(args.out / "pairs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=marks + list(LIST_MARKS))
        writer.writeheader()
        for row in rows:
            writer.writerow({**{name: row[name] for name in marks},
                             **{name: " ".join(f"{x:.3f}" for x in row[name]) for name in LIST_MARKS}})

    print(f"Expert unit {args.expert_steps} step(s); VLM quota(s) {args.vlm_tpcs} TPCs (the Expert gets the others); "
          f"{args.iters} iterations after {args.warmup}", flush=True)
    for note in notes:
        print(f"  not run: {note}", flush=True)
    print(f"  {'execution':44s} {'expert done':>11s} {'vlm done':>9s} {'makespan':>9s} {'vlm after expert':>17s}"
          f"  block after the Expert   return latency", flush=True)
    for key, entry in summary["executions"].items():
        blocks = entry["after_expert_block"]
        latency = entry["return_latency_ms"]
        print(f"  {key:44s} {entry['expert_done_ms']['median']:9.2f} ms {entry['vlm_done_ms']['median']:7.2f} ms"
              f" {entry['makespan_ms']['median']:7.2f} ms {entry['vlm_after_expert_ms']['median']:12.2f} ms"
              f"  {blocks}"
              + (f"   {latency['median']:.3f} ms [{latency['min']:.3f}, {latency['max']:.3f}]" if latency else "")
              + f"   restricted {entry['restricted']}", flush=True)
    print("  CPU cost, median µs: " + ", ".join(f"{name} {cost['median']:.1f}" for name, cost in costs.items()),
          flush=True)
    print(f"  stream mask set, then the probe right behind it — GPU time event to event, median µs: with the set "
          f"{mask_latency['with_set']['gpu_us']['median']:.1f}, without {mask_latency['without_set']['gpu_us']['median']:.1f}; "
          f"the probe ran on SMs {mask_latency['with_set']['probe_sms']}", flush=True)
    print(f"wrote {args.out / 'pairs.csv'} and summary_pairs.json", flush=True)


if __name__ == "__main__":
    main()
