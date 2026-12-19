#!/usr/bin/env python3
"""Step 7.3 — the full-quota executor's functional acceptance (results/20261218-step73-acceptance): the executor's own
run, with this acceptance's instruments around it.

pi05/replay_run.py runs here unmodified — its main(), its capture of every sub-block's graph under each quota of
--online-quotas beside the unmasked ones, its job check, its witness proof, its warm-up, its timed replays and its
report, byte for byte as the batch's frozen copy has it. The wrapper adds, around that:

  capture    what each captured graph cost: the device memory torch's allocator reserved for it (its graph pool) and
             the time — read after every capture (Blocks._capture and the job graphs' Replay._capture_job), counted by
             quota and by version; the executor's own summary holds only the process's peaks. The per-graph rows are
             written as acc_capture.csv beside the executor's files
  outputs    after the timed replays, when nothing is timed any more: every quota's graphs against the unmasked ones —
             each sub-block's graph of set (name, q) beside the base graph from the same state (blocks_run.same_output:
             the whole state after it, bitwise), the whole refresh built under quota q beside the unmasked build (the
             key/value the Expert reads), and the reader's x_t from the job graph of every side — the serial one and each
             quota's — on every one of those builds, both versions, bitwise against the init proof's reference
  decision   one lookup's own time in each table of the batch (--acc-tables), from every prefix at a few delays: the
             cost of the table logic itself, off the period clock
  memory     at the end, read only: the allocator's segments split into those of the CUDA graphs' own pools and the rest
             (the model's live tensors and the cache the warm-up runs before each capture leave, kept a stream) — what
             capturing all seven quotas really costs; the per-capture deltas above are read around the calls and mix the
             two (the board's first dry run: 0.9 GiB of graph pools against 22.9 GiB reserved)

The results go under "acceptance" in the summary's environment; the batch's acc.py reads them with the executor's own
records (the proof, the periods' rows, the life cycle's figures). Only this acceptance runs a window through the
wrapper: a window measured for its figures runs replay_run.py itself.

Usage: acc_run.py --acc-tables A.json[,B.json] -- <replay_run.py's options>"""
import csv
import pathlib
import statistics
import sys
import time

DELAYS = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0)   # ms: the delays one lookup is timed at
REPEATS = 100
GIB = 2 ** 30
STATE = {"replay": None, "log": [], "key": [None], "tables": [], "seen": {}, "memory": {}}


def install(ns):
    """Around replay_run.py's names, in the namespace its main() reads them in (the module's __dict__): every capture
    is logged, the replay the run built is kept, and the summary's environment gets the block "acceptance" before the
    tool's own report writes it. The executor's own code is not changed — every wrapped call is the original one,
    and what is read is read around it."""
    if getattr(ns["Blocks"], "_acc_run", False):
        return                                              # already around this namespace (a test's second call)
    torch, Blocks, Replay = ns["torch"], ns["Blocks"], ns["Replay"]
    Blocks._acc_run = True
    real_online, real_report, real_job = ns["OnlineReplay"], ns["report"], Replay._capture_job
    real_capture, real_block, real_graph = Blocks.capture, Blocks.capture_block, Blocks._capture
    log, key, seen, memory = STATE["log"], STATE["key"], STATE["seen"], STATE["memory"]

    def note(kind, blocks, name, before, started):
        allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
        memory.setdefault("start", [before[0], before[1]])
        memory["end"] = [allocated, reserved]
        if id(blocks) not in seen:
            seen[id(blocks)] = len(seen)          # the life cycle's versions are captured in order: version 0 first
        log.append({"kind": kind, "version": seen[id(blocks)], "name": name, "key": None if key[0] is None else list(key[0]),
                    "seconds": time.perf_counter() - started, "allocated_bytes": allocated - before[0],
                    "reserved_bytes": reserved - before[1]})

    def capture(blocks, *args, **more):           # the unmasked set: every sub-block and the Expert's step graph
        before, started = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved()), time.perf_counter()
        key[0] = args[0] if args else more.get("key")
        try:
            return real_capture(blocks, *args, **more)
        finally:
            note("set", blocks, "", before, started)

    def capture_block(blocks, name, set_key, stream, *args, **more):   # one graph of a quota's set
        before, started = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved()), time.perf_counter()
        key[0] = set_key
        try:
            return real_block(blocks, name, set_key, stream, *args, **more)
        finally:
            note("block", blocks, name, before, started)

    def graph(blocks, name, stream, *args, **more):                    # the capture itself, inside the two above
        before, started = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved()), time.perf_counter()
        out = real_graph(blocks, name, stream, *args, **more)
        note("graph", blocks, name, before, started)
        return out

    def job(self, stream, *args, **more):                              # a job graph: the side of the last set captured
        before, started = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved()), time.perf_counter()
        out = real_job(self, stream, *args, **more)
        note("job", args[1] if len(args) > 1 and args[1] is not None else more.get("version_blocks") or self.expert,
             "job", before, started)
        return out

    Blocks.capture, Blocks.capture_block, Blocks._capture, Replay._capture_job = capture, capture_block, graph, job

    class Kept(real_online):
        """The executor's own class; the run's instance is kept for the checks after the timed replays."""

        def __init__(self, *args, **more):
            super().__init__(*args, **more)
            STATE["replay"] = self

    def report(out, environment, blocks, summary):
        environment["acceptance"] = acceptance(STATE["replay"], ns, pathlib.Path(out))
        real_report(out, environment, blocks, summary)

    ns["OnlineReplay"], ns["report"] = Kept, report


def remember(replay):
    """A replay built elsewhere (a test's) is what the checks after the timed replays read."""
    STATE["replay"] = replay
    return None


def memory_split(torch):
    """What the device memory torch's allocator holds, read from its snapshot: the segments of the CUDA graphs' own pools
    and all the rest — the model's live tensors and the allocator's cache (free segments it keeps; the eager warm-up runs
    before every capture leave one set a capture stream). Read only."""
    snap = torch.cuda.memory_snapshot()
    mine = lambda segments: sum(b["size"] for s in segments for b in s["blocks"] if b["state"] == "active_allocated")  # noqa: E731
    pools = [s for s in snap if (s.get("segment_pool_id") or [0, 0])[1] != 0]
    rest = [s for s in snap if (s.get("segment_pool_id") or [0, 0])[1] == 0]
    return {"graph_pools_gib": sum(s["total_size"] for s in pools) / GIB, "graph_pools_live_gib": mine(pools) / GIB,
            "graph_pool_segments": len(pools), "other_segments_gib": sum(s["total_size"] for s in rest) / GIB,
            "other_live_gib": mine(rest) / GIB, "other_segments": len(rest),
            "reserved_gib": torch.cuda.memory_reserved() / GIB, "allocated_gib": torch.cuda.memory_allocated() / GIB}


def capture_summary(replay, out):
    """The capture log counted: per side (the serial one, each quota) and class, the graphs, their time and the device
    memory they hold; the log itself as acc_capture.csv. None when nothing was logged (no capture ran through the
    wrapper)."""
    log = STATE["log"]
    if not log or replay is None:
        return None
    groups = {}
    for row in log:
        quota = "serial" if not row["key"] else str(row["key"][1])
        kind = row["kind"] if row["kind"] in ("job", "set", "block") else ("expert" if row["name"] == "expert" else "vlm")
        groups.setdefault((quota, kind), []).append(row)
    by_quota = {}
    for (quota, kind), rows in groups.items():
        one = by_quota.setdefault(quota, {"versions": sorted({r["version"] for r in rows})})
        calls = [r for r in rows if r["kind"] in ("set", "block", "job")]      # the constructor's calls: their time
        graphs = rows if kind == "job" else [r for r in rows if r["kind"] == "graph"]
        if graphs:
            reserved = sorted(r["reserved_bytes"] for r in graphs)
            one[kind] = {"graphs": len(graphs), "reserved_bytes": sum(reserved), "allocated_bytes": sum(r["allocated_bytes"] for r in graphs),
                         "reserved_mib": {"min": reserved[0] / 2 ** 20, "median": statistics.median(reserved) / 2 ** 20, "max": reserved[-1] / 2 ** 20}}
        if calls:                                  # the time of the constructor's calls, and what they left reserved
            one[kind + "_seconds"] = round(sum(r["seconds"] for r in calls), 3)
            one[kind + "_reserved_bytes"] = sum(r["reserved_bytes"] for r in calls)
    masked = [q for q in by_quota if q != "serial"]
    memory = STATE["memory"]
    with open(out / "acc_capture.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["version", "quota", "kind", "name", "set", "seconds", "allocated_bytes", "reserved_bytes"])
        writer.writeheader()
        for row in log:
            writer.writerow({"version": row["version"], "quota": "serial" if not row["key"] else str(row["key"][1]), "kind": row["kind"],
                             "name": row["name"], "set": "" if not row["key"] else "/".join(str(x) for x in row["key"]),
                             "seconds": f"{row['seconds']:.6f}", "allocated_bytes": row["allocated_bytes"], "reserved_bytes": row["reserved_bytes"]})
    return {"by_quota": by_quota, "quotas": [int(q) for q in sorted(masked, key=int)],
            "graphs": {"masked_vlm": sum(by_quota[q].get("vlm", {}).get("graphs", 0) for q in masked),
                       "masked_expert_steps": sum(by_quota[q].get("expert", {}).get("graphs", 0) for q in masked),
                       "masked_job": sum(by_quota[q].get("job", {}).get("graphs", 0) for q in masked),
                       "unmasked_vlm": by_quota.get("serial", {}).get("vlm", {}).get("graphs", 0),
                       "unmasked_expert_steps": by_quota.get("serial", {}).get("expert", {}).get("graphs", 0),
                       "unmasked_job": by_quota.get("serial", {}).get("job", {}).get("graphs", 0)},
            "seconds": round(sum(r["seconds"] for r in log if r["kind"] in ("set", "block", "job")), 3),
            "memory_gib": {"allocated_at_first_capture": memory["start"][0] / GIB, "reserved_at_first_capture": memory["start"][1] / GIB,
                           "allocated_after_capture": memory["end"][0] / GIB, "reserved_after_capture": memory["end"][1] / GIB,
                           "reserved_of_the_graphs": (memory["end"][1] - memory["start"][1]) / GIB},
            "versions": len({r["version"] for r in log})}


def outputs(replay, ns):
    """Every quota's graphs against the unmasked ones, both versions, after the timed replays: per sub-block
    (same_output: the graph of set (name, q) beside the base graph from the same state), the whole refresh built under
    the quota beside the unmasked build, and the reader's x_t from every side's job graph on every build. None without
    the life cycle (the batch's windows run with two versions)."""
    lc, torch, compare = replay.lifecycle, ns["torch"], ns["compare"]
    if lc is None or replay.versions is None:
        return None
    began = time.perf_counter()
    home = sys.modules.get(compare.__module__)     # the module the executor's own compare came from (blocks_run)
    compare_states = ns.get("compare_states") or getattr(home, "compare_states", None)
    same_output = ns.get("same_output") or getattr(home, "same_output", None)
    if compare_states is None or same_output is None:
        raise RuntimeError("blocks_run's compare_states and same_output are not reachable from the executor's compare")
    quotas = [str(q) for q in replay.policy_quotas]
    reads = ["serial"] + quotas
    result = {"quotas": quotas, "reads": reads, "inputs": list(lc["observations"]), "layers": {}, "chain": {}, "x_t": {}}

    def job_of(side, version):
        jobs = replay.sides[side][4]
        return jobs[version] if jobs is not None else replay.sides[side][3]

    for v, blocks in enumerate(replay.versions):
        for name, observation in lc["observations"].items():
            replay.set_version_input(v, observation, name)
            reference = lc["references"][name]
            torch.cuda.synchronize()
            layers, chain, x_t = {}, {}, {}
            with torch.no_grad(), torch.cuda.stream(replay.stream):      # the run's own stream; a graph keeps its mask wherever it replays
                blocks.replay_plan([(n, None) for n in replay.blocks])
                torch.cuda.synchronize()
                base = blocks.snapshot()
                chain["unmasked"] = compare_states(base, blocks.state())
                for build in ["unmasked"] + quotas:
                    if build != "unmasked":
                        per = []
                        for n in replay.blocks:
                            one = same_output(blocks, n, (n, int(build)))
                            per.append({"name": n, "bitwise_equal": one["bitwise_equal"], "max_abs_diff": one["max_abs_diff"]})
                        layers[build] = {"bitwise_equal": all(p["bitwise_equal"] for p in per),
                                         "max_abs_diff": max(p["max_abs_diff"] for p in per),
                                         "differing": [p["name"] for p in per if not p["bitwise_equal"]],
                                         "per_block": [[p["bitwise_equal"], p["max_abs_diff"]] for p in per]}
                        blocks.replay_plan([(n, (n, int(build))) for n in replay.blocks])
                        torch.cuda.synchronize()
                        chain[build] = compare_states(base, blocks.state())
                    x_t[build] = {}
                    for read in reads:
                        blocks.x_t.copy_(replay.noise)
                        job_of(read, v)["graph"].replay()
                        torch.cuda.synchronize()
                        x_t[build][read] = compare(reference, blocks.x_t)
            result["layers"][str(v)], result["chain"][str(v)], result["x_t"][str(v)] = layers, chain, x_t
    result["seconds"] = round(time.perf_counter() - began, 3)
    return result


def decision_cost(ns):
    """One lookup's own time in each table of the batch, from every prefix at DELAYS: µs a call, over REPEATS calls
    each after a first one — the table logic's cost off the period clock (the periods' own decision_ms are in the
    executor's rows)."""
    from online_policy import END
    Policy, tables = ns["Policy"], {}
    for file in STATE["tables"]:
        policy = Policy(file)
        times, along = [], []
        for d in DELAYS:
            for prefix in range(END):
                policy.decide("full", prefix, d)
                for _ in range(REPEATS):
                    started = time.perf_counter_ns()
                    policy.decide("full", prefix, d)
                    times.append((time.perf_counter_ns() - started) / 1e3)
        prefix = 0
        while prefix < END:                       # along the table's own plan, nothing lost
            decision = policy.decide("full", prefix, 0.0)
            if decision["status"] != "RUN":
                break
            along.append(decision["edge"].id)
            prefix = decision["edge"].j
        times.sort()
        tables[pathlib.Path(file).name] = {"n": len(times), "median_us": statistics.median(times), "p99_us": times[int(0.99 * len(times))],
                                           "max_us": times[-1], "along_the_plan": along}
    return {"delays_ms": list(DELAYS), "repeats": REPEATS, "tables": tables}


def acceptance(replay, ns, out):
    began = time.perf_counter()
    try:                                 # a reading shown beside the others: if it cannot be taken, the window still stands
        split = memory_split(ns["torch"])
    except Exception as why:
        split = {"error": f"{type(why).__name__}: {why}"[:300]}
    one = {"memory": split, "capture": capture_summary(replay, out),
           "outputs": outputs(replay, ns) if replay is not None else None, "decision": decision_cost(ns)}
    one["seconds"] = round(time.perf_counter() - began, 3)
    return one


def run(argv, ns, main):
    """The command line without the wrapper's own options, then the executor's main(): --acc-tables names the tables
    acc_run.py times a lookup in; what follows the "--" is replay_run.py's own. (ns: the namespace main() reads its
    names in, the module's __dict__.)"""
    if "--acc-tables" in argv:                      # where the driver put it: before, among or after the tool's options
        at = argv.index("--acc-tables")
        if at + 2 >= len(argv) or argv[at + 2] != "--":
            raise SystemExit("usage: acc_run.py [replay_run.py's options] --acc-tables A.json[,B.json] -- [replay_run.py's options]")
        STATE["tables"] = [pathlib.Path(x) for x in argv[at + 1].split(",")]
        argv = argv[:at] + argv[at + 3:]
    install(ns)
    sys.argv = ["replay_run.py"] + argv
    main()


def main():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "pi05"))
    import replay_run
    run(sys.argv[1:], replay_run.__dict__, replay_run.main)


if __name__ == "__main__":
    main()
