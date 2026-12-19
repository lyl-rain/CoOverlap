#!/usr/bin/env python3
"""The schedulers of Step 7.2 — seven ways of deciding one refresh's plan over one timing table, one candidate set and
one executor (the user's "完善调度器对照组" of 2026-12-18).

A refresh is SigLIP + 18 PaliGemma layers on one input snapshot; its state is the prefix i — 0 before SigLIP,
1 + n once SigLIP and n layers are confirmed done, 19 at the end. An edge (i, j, q) is one period's work: the
sub-blocks blocks[i:j] of the single-layer split beside the Expert job, the VLM on the lowest q TPCs and the job on
the others; q = 8 is the serial period, the job on all TPCs first, then the sub-blocks. The edges and their times come
from the frozen timing table (Codex's compile of the five fits' maximum for the 1,520 A3 edges: 190 intervals ×
7 quotas and serial; the sha256 below) — the "原五模型保守预测" of the fixed conditions. An edge passes the gates at the
budget P when E ≤ D and J + δ ≤ P, with D = P and δ = 3 ms.

Every scheduler sees the same table and the same candidate edges (the ones that pass the gates), ranks complete plans
the same way — the fewest periods, then the earliest KV publication (k − 1)·P + U of the last period, then the
largest minimum slack — and runs on the same executor, pi05/replay_run.py: --co-run select for a static plan,
--co-run online for the adaptive one. Only the way of deciding differs:

  serial        the serial edges only (q = 8): the baseline
  manual-fixed  the hand-written plan SigLIP+2 | 6 | 6 | 4 at 2/6 — the same split and quota at every budget; no
                plan where one of its four edges fails a gate
  fixed-q2      the quota-2 edges and the serial ones; the split chosen anew at every budget
  best-fixed    for each quota 1..7 the best plan of that quota (serial allowed), then the best of the seven
  greedy        from the prefix reached, the feasible edge that advances furthest; ties: the earliest publication
                when it is the last period, then the largest slack of this period, then the smaller quota
  dp            the optimum of the whole candidate set: dynamic programming, exact on the ranking's first three counts
                (the tests check it against the enumeration of every shortest plan; on the frozen table the same plan)
  adaptive      the online mechanism: dp's plan is the initial one, and between two periods the table compiled by
                tools/pi05_full_tpc.py (dispatch_rule best_publish_suffix, read by pi05/online_policy.py's full
                policy) re-chooses the suffix by the prefix reached and the time d the period has already lost

What is recorded of each (scheduler, budget): the plan (one row a period: the layers, the two sides' TPCs, the
predicted Expert and joint times, the slack left), the period count k, the predicted publication, the smallest slack,
whether the plan uses edges no measurement of the same configuration covers (model extrapolation), the planning time
and the compute it took, and the gap to the exhaustive optimum of the model — every shortest plan of the scheduler's
own candidate set enumerated, and the same for the whole set.

Standard library only. The entry is tools/pi05_scheduler.py.
"""
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
import pathlib
import statistics
import sys
import time
from dataclasses import dataclass

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
END, TPCS = 19, 8                     # the prefixes 0..19 (SigLIP + 18 layers); the board's TPCs
MARGIN = 3.0                          # δ of the joint gate (the fixed conditions' 安全余量)
QUOTAS = tuple(range(1, 8))           # the VLM's TPC quotas beside the Expert job
EPS = 1e-9
TIMING_SHA256 = "d51b4a4c320f362c5272f47c8ca877f6243fd1df32ccee5a80114e1837b83abb"
TIMING_SOURCES = ("results/20261218-step72-schedulers/codex/timing.csv",      # where the frozen table lives in this tree
                  "results/20261218-step653-l2/codex/timing.csv")
FULL_TPC = ROOT / "tools" / "pi05_full_tpc.py"       # Codex's compiler of the online table (the adaptive scheduler's)
SCHEDULERS = ("serial", "manual-fixed", "fixed-q2", "best-fixed", "greedy", "dp", "adaptive")
STATIC = SCHEDULERS[:6]                              # the ones whose plan is fixed before the refresh starts
MANUAL_PLAN = ("0-3/SigLIP+2/2/Fixed", "3-9/6/2/Fixed", "9-15/6/2/Fixed", "15-19/4/2/Fixed")
STUDY = (150.0, 220.0)                               # the budget range the timing table was studied on
LEAD_IN = 8                                          # periods the replayer's clock runs before the first counted one
PATH_CAP = 2_000_000                                 # the enumeration of the shortest plans stops beyond this count
SELECT_HEADER = ("block", "execution", "vlm_tpcs", "expert_tpcs")   # what the replayer's read_plan expects

SPACE = {"serial": "serial edges", "manual-fixed": "the hand-written plan", "fixed-q2": "quota 2 and serial",
         "best-fixed": "one quota a plan (1..7) and serial", "greedy": "all candidates", "dp": "all candidates",
         "adaptive": "all candidates (the online table)"}


@dataclass(frozen=True)
class Edge:
    """One candidate: the period's work from prefix i to j at quota q, with the five fits' maximum of its times."""
    id: str
    i: int
    j: int
    q: int
    known: int            # 1: a measurement of the same configuration exists; 0: the model extrapolates
    expert: float         # E: release → the Expert job's completion (ms)
    joint: float          # J: release → both sides' completion notified
    publish: float        # U: release → the period's last VLM event observed
    tail: float           # serial edges: the full-GPU time of the sub-blocks after the job (0 otherwise)

    @property
    def serial(self):
        return self.q == TPCS

    @property
    def need(self):
        """The budget the edge needs: the larger of its two gates."""
        return max(self.expert, self.joint + MARGIN)

    @property
    def label(self):
        return self.id.split("/")[1]                  # SigLIP, SigLIP+2, 6 …

    @property
    def layers(self):
        """The PaliGemma layers the edge runs (SigLIP is not counted)."""
        return self.j - self.i - (1 if self.i == 0 else 0)


def r5(x):
    return round(x, 5)


# ---- the table and the candidates -------------------------------------------------------------------------

def load_timing(path=None):
    """The frozen timing table -> (the 1,520 edges, the file they came from). Without a path: the first of
    TIMING_SOURCES that exists under the tree; the sha256 is checked either way."""
    if path is None:
        found = [ROOT / rel for rel in TIMING_SOURCES if (ROOT / rel).is_file()]
        if not found:
            raise ValueError(f"the frozen timing table is in none of {', '.join(TIMING_SOURCES)} under {ROOT}: pass --timing")
        path = found[0]
    path = pathlib.Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"the timing table {path} cannot be read: {exc.strerror}") from None
    if hashlib.sha256(raw).hexdigest() != TIMING_SHA256:
        raise ValueError(f"{path} is not the frozen timing table: its sha256 is not {TIMING_SHA256}")
    rows = [Edge(r["id"], int(r["i"]), int(r["j"]), int(r["q"]), int(r["known"]), float(r["max_expert"]),
                 float(r["max_joint"]), float(r["max_publish"]), float(r["max_tail"] or 0))
            for r in csv.DictReader(raw.decode().splitlines())]
    grid = {(i, j, q) for i in range(END) for j in range(i + 1, END + 1) for q in range(1, TPCS + 1)}
    if len(rows) != len(grid) or {(e.i, e.j, e.q) for e in rows} != grid or len({e.id for e in rows}) != len(rows):
        raise ValueError(f"{path} is not the A3 grid: 190 intervals x 7 quotas and serial")
    return tuple(rows), path


def candidates(edges, period, quotas=QUOTAS):
    """The edges that pass both gates at this budget, by prefix — the candidate set every scheduler draws from."""
    if not math.isfinite(period) or period <= 0:
        raise ValueError("the budget must be a positive number of ms")
    adj = [[] for _ in range(END + 1)]
    for e in edges:
        if (e.serial or e.q in quotas) and e.need <= period + EPS:
            adj[e.i].append(e)
    return adj


# ---- what is said of a plan -------------------------------------------------------------------------------

def rank(path):
    """Complete plans against each other: the fewest periods, the earliest publication, the largest minimum slack,
    then the fewest extrapolated edges, then the edge ids (so the choice is determined)."""
    return (len(path), path[-1].publish, max(e.need for e in path), sum(e.known == 0 for e in path),
            tuple(e.id for e in path))


def label(path):
    """A plan as one line, as the comparison script writes it: SigLIP+2@2|6@2|6@2|4@3 (S = serial)."""
    return "|".join(f"{e.label}@{'S' if e.serial else e.q}" for e in path)


def plan_id(path):
    """The plan's name for files: its label with _ for |."""
    return label(path).replace("|", "_")


def facts(path, period):
    """The figures of a complete plan at one budget."""
    k = len(path)
    return {"k": k,
            "publish_ms": (k - 1) * period + path[-1].publish,        # the KV's publication observed
            "ready_ms": (k - 1) * period + path[-1].joint,            # both sides of the last period done
            "min_slack_ms": period - max(e.need for e in path),
            "min_joint_slack_ms": min(period - MARGIN - e.joint for e in path),
            "min_expert_slack_ms": min(period - e.expert for e in path),
            "extrapolated_edges": sum(e.known == 0 for e in path),
            "quotas": "|".join(str(q) for q in sorted({e.q for e in path if not e.serial})),
            "path": label(path),
            "plan_id": plan_id(path)}


PLAN_COLUMNS = ("period", "start_layer", "end_layer", "layers", "execution", "vlm_tpcs", "expert_tpcs", "expert_ms",
                "joint_ms", "slack_ms", "edge_id", "publish_ms", "joint_slack_ms", "expert_slack_ms", "known")
PLAN_COLUMNS_ZH = ("周期", "起始层", "结束层", "层数", "执行方式", "VLM TPC", "Expert TPC", "预测Expert时间", "预测联合时间",
                   "剩余余量", "边的编号", "预测发布观测", "联合侧余量", "Expert侧余量", "有同配置实测")


def plan_rows(path, period):
    """The plan table of one budget: one row a period — the layers it runs (1-based PaliGemma layers; SigLIP names the
    first period's start), the two sides' TPCs, the predicted Expert and joint times and the slack left."""
    rows = []
    for tick, e in enumerate(path, 1):
        rows.append({"period": tick, "start_layer": "SigLIP" if e.i == 0 else e.i,
                     "end_layer": e.j - 1 if e.layers else "SigLIP", "layers": e.layers,
                     "execution": "serial" if e.serial else "co-run", "vlm_tpcs": e.q,
                     "expert_tpcs": TPCS if e.serial else TPCS - e.q,
                     "expert_ms": round(e.expert, 3), "joint_ms": round(e.joint, 3),
                     "slack_ms": round(period - e.need, 3), "edge_id": e.id, "publish_ms": round(e.publish, 3),
                     "joint_slack_ms": round(period - MARGIN - e.joint, 3),
                     "expert_slack_ms": round(period - e.expert, 3), "known": e.known})
    return rows


# ---- the schedulers -----------------------------------------------------------------------------------------

def dp(adj, period, quotas=QUOTAS):
    """The best complete plan of the candidate set: forward over the prefixes, one best path kept a prefix.
    Exact on the ranking's first three counts — among paths of equal length to a prefix the one with the smaller
    peak leads to a plan at least as good on the smallest slack under every continuation, and the other two counts do
    not depend on the prefix. Among plans that tie on all three it keeps the one whose prefixes have the smaller peak,
    then the fewer extrapolated edges, then the smaller ids (Codex's compiler's choice too; on the frozen table the
    enumerated optimum everywhere, as tests/test_schedulers.py checks).
    -> (the plan, or None when no complete plan passes the gates; what it took)."""
    best = {0: ((), (), 0.0)}                       # prefix -> (its key, its path, the path's peak)
    examined = relaxed = 0
    for i in range(END):
        if i not in best:
            continue
        _, path, peak = best[i]
        for e in adj[i]:
            if not e.serial and e.q not in quotas:
                continue
            examined += 1
            load = max(peak, e.need)
            n = len(path) + 1
            if e.j in best and len(best[e.j][1]) < n:
                continue
            relaxed += 1
            candidate = path + (e,)
            key = (n, e.publish if e.j == END else 0.0, load, sum(x.known == 0 for x in candidate),
                   tuple(x.id for x in candidate))
            if e.j not in best or key < best[e.j][0]:
                best[e.j] = (key, candidate, load)
    return (best[END][1] if END in best else None), {"examined": examined, "relaxed": relaxed, "dp_calls": 1}


def greedy(adj, period, quotas=QUOTAS):
    """From the prefix reached, the edge that advances furthest; ties: the earliest publication when it is the last
    period, then the smallest need (the largest slack of this period), then the smaller quota (the comparison script's
    rule). Myopic: nothing of the rest of the refresh is looked at."""
    i, path, examined = 0, (), 0
    while i < END:
        options = []
        for e in adj[i]:
            if e.serial or e.q in quotas:
                examined += 1
                options.append(e)
        if not options:
            return None, {"examined": examined, "relaxed": len(path), "dp_calls": 0}
        e = min(options, key=lambda x: (-x.j, x.publish if x.j == END else 0.0, x.need, x.q))
        path, i = path + (e,), e.j
    return path, {"examined": examined, "relaxed": len(path), "dp_calls": 0}


def best_fixed(adj, period, quotas=QUOTAS):
    """The best single quota: the best plan of each quota (serial allowed in each), then the best of those — the same
    ranking; an exact tie leaves the smaller quota (the comparison script's order)."""
    taken = {"examined": 0, "relaxed": 0, "dp_calls": 0}
    plans = []
    for q in quotas:
        path, used = dp(adj, period, (q,))
        for key in taken:
            taken[key] += used[key]
        if path is not None:
            plans.append(path)
    return (min(plans, key=rank) if plans else None), taken


def manual_fixed(by_id, period):
    """The hand-written plan, whatever the budget: None when one of its edges fails a gate."""
    path = tuple(by_id[edge] for edge in MANUAL_PLAN)
    if any(e.need > period + EPS for e in path):
        return None, {"examined": len(path), "relaxed": 0, "dp_calls": 0}
    return path, {"examined": len(path), "relaxed": len(path), "dp_calls": 0}


def shortest_paths(adj, quotas=QUOTAS):
    """Every plan of the fewest periods that passes the gates: backward distances to the end (a breadth-first search)
    prune what cannot be shortest, then a walk lists what remains. [] when no complete plan exists."""
    live = [[e for e in out if e.serial or e.q in quotas] for out in adj]
    dist = {END: 0}
    depth = 0
    while 0 not in dist:
        wave = [i for i in range(END) if i not in dist and any(e.j in dist for e in live[i])]
        if not wave:
            return []
        depth += 1
        dist.update({i: depth for i in wave})

    def walk(i, path):
        if i == END:
            yield path
            return
        for e in live[i]:
            if dist.get(e.j) == dist[i] - 1:
                yield from walk(e.j, path + (e,))

    paths = []
    for path in walk(0, ()):
        paths.append(path)
        if len(paths) > PATH_CAP:
            raise RuntimeError(f"more than {PATH_CAP} shortest plans: the enumeration was stopped")
    return paths


def exhaustive(adj, quotas=QUOTAS):
    """The model's exhaustive optimum of a candidate set: every shortest plan enumerated, the best under rank().
    -> (the plan or None, how many shortest plans there are)."""
    paths = shortest_paths(adj, quotas)
    return min(paths, key=rank, default=None), len(paths)


# ---- one budget: every scheduler, its record, its cost -------------------------------------------------------

RECORD_COLUMNS = ("scheduler", "period_ms", "status", "why", "k", "publish_ms", "ready_ms", "min_slack_ms",
                  "min_joint_slack_ms", "min_expert_slack_ms", "extrapolated_edges", "quotas", "path", "plan_id",
                  "space", "opt_k", "opt_publish_ms", "opt_min_slack_ms", "gap_ticks", "gap_publish_ms",
                  "gap_slack_ms", "same_as_optimum", "shortest_paths", "full_opt_k", "full_opt_publish_ms",
                  "full_opt_min_slack_ms", "full_gap_ticks", "full_gap_publish_ms", "full_gap_slack_ms",
                  "same_as_full_optimum", "in_study")
TIMING_COLUMNS = ("scheduler", "period_ms", "candidates_us", "plan_us", "plan_us_min", "plan_us_max", "repeats",
                  "examined", "relaxed", "dp_calls", "table_compile_us", "table_sha256", "decide_us", "decide_us_max",
                  "nominal_path_reproduced")


def timed(call, repeats):
    """call() repeats times (it must give the same answer every time) -> (the answer, its times in µs)."""
    times, first = [], None
    for _ in range(repeats):
        started = time.perf_counter_ns()
        answer = call()
        times.append((time.perf_counter_ns() - started) / 1e3)
        if first is None:
            first = answer
        elif answer != first:
            raise AssertionError("a scheduler gave two answers at one budget")
    return first, times


def gaps(path, optimum, period, prefix=""):
    """A plan against an exhaustive optimum at one budget: the optimum's k, publication and smallest slack; the
    plan's gaps — periods, publication ms, slack ms, all 0 when the plan is the optimum — and whether it is that very
    path. {} when either has no plan."""
    if path is None or optimum is None:
        return {}
    f, o = facts(path, period), facts(optimum, period)
    return {prefix + "opt_k": o["k"], prefix + "opt_publish_ms": r5(o["publish_ms"]),
            prefix + "opt_min_slack_ms": r5(o["min_slack_ms"]),
            prefix + "gap_ticks": f["k"] - o["k"], prefix + "gap_publish_ms": r5(f["publish_ms"] - o["publish_ms"]),
            prefix + "gap_slack_ms": r5(o["min_slack_ms"] - f["min_slack_ms"]),
            prefix + "same_as_optimum": int(path == optimum)}


def full_tpc():
    """Codex's compiler (tools/pi05_full_tpc.py), loaded by path — the adaptive scheduler's table is its output."""
    spec = importlib.util.spec_from_file_location("pi05_full_tpc", FULL_TPC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def online_table(edges, period, quotas=QUOTAS):
    """The adaptive scheduler's table at one budget, as the replay reads it: Codex's compile_table (the publish
    objective, dispatch_rule best_publish_suffix) over the co-run edges of `quotas` and the serial ones — the seven
    quotas give Codex's own table, byte for byte; one quota gives a single-quota scheduler's table, whose every
    decision is that quota's own optimum over the serial edges (Step 7.3's Smoke-1: the best single quota on the
    executor's online path, which captures the graphs of all seven quotas whatever the table can launch).
    -> (the table, its file text)."""
    quotas = tuple(sorted(set(quotas)))
    if not quotas or any(q not in QUOTAS for q in quotas):
        raise ValueError(f"the table's quotas must be some of 1..{TPCS - 1}, not {quotas}")
    table = full_tpc().compile_table([e for e in edges if e.q == TPCS or e.q in quotas], period)
    table["menu_quotas"] = list(quotas)
    return table, json.dumps(table, allow_nan=False, indent=1) + "\n"


def policy_class():
    """pi05/online_policy.py's Policy — what decides between two periods on the board's host thread."""
    return _module("online_policy", HERE / "online_policy.py").Policy


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nominal_trace(table, path, delays=(0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0)):
    """The online table's answer along the initial plan when nothing is lost (d = 0): does each period's decision
    launch the plan's own next edge? And what one decision costs — over the plan's prefixes and a few delays, after a
    first call that warmed the policy up. -> (reproduced, the decision times in µs at d = 0 along the plan, every
    measured decision's time in µs — the walk's own included)."""
    policy = policy_class()(table)
    policy.decide("full", 0, 0.0)
    prefix, edges, along, every = 0, [], [], []
    while prefix < END:
        started = time.perf_counter_ns()
        decision = policy.decide("full", prefix, 0.0)
        along.append((time.perf_counter_ns() - started) / 1e3)
        if decision["status"] != "RUN":
            break
        edges.append(decision["edge"].id)
        prefix = decision["edge"].j
    for d in delays:
        prefix = 0
        for e in path:
            started = time.perf_counter_ns()
            policy.decide("full", prefix, d)
            every.append((time.perf_counter_ns() - started) / 1e3)
            prefix = e.j
    return tuple(edges) == tuple(e.id for e in path), along, along + every


def solve_budget(edges, period, schedulers=SCHEDULERS, repeats=15, table_repeats=3, with_table=False):
    """Every scheduler at one budget over the shared candidate set. -> {period, plans, records, timing, table,
    table_sha256, full_optimum, full_shortest_paths}: plans[scheduler] = its path or None; records and timing = one
    row a scheduler (RECORD_COLUMNS, TIMING_COLUMNS) and, in timing, an `exhaustive-optimum` row = the full
    enumeration's cost; table = the adaptive scheduler's file text when with_table, else None."""
    by_id = {e.id: e for e in edges}
    adj, candidate_times = timed(lambda: candidates(edges, period), max(3, repeats // 3))
    (full_best, full_count), full_times = timed(lambda: exhaustive(adj), max(3, repeats // 3))
    each_quota = {q: exhaustive(adj, (q,)) for q in QUOTAS}
    optima = {"serial": exhaustive(adj, ()), "fixed-q2": each_quota[2],
              "best-fixed": (min((b for b, _n in each_quota.values() if b is not None), key=rank, default=None),
                             sum(n for _b, n in each_quota.values())),
              "greedy": (full_best, full_count), "dp": (full_best, full_count), "adaptive": (full_best, full_count)}
    calls = {"serial": lambda: dp(adj, period, ()), "fixed-q2": lambda: dp(adj, period, (2,)),
             "best-fixed": lambda: best_fixed(adj, period), "greedy": lambda: greedy(adj, period),
             "dp": lambda: dp(adj, period), "adaptive": lambda: dp(adj, period)}
    plans, records, timing, table_text, table_sha = {}, {}, {}, None, ""
    for name in schedulers:
        if name == "manual-fixed":
            (path, used), times = timed(lambda: manual_fixed(by_id, period), repeats)
        else:
            (path, used), times = timed(calls[name], repeats)
        plans[name] = path
        record = {"scheduler": name, "period_ms": r5(period), "space": SPACE[name],
                  "in_study": int(STUDY[0] <= period <= STUDY[1])}
        if path is None:
            failing = next((by_id[e] for e in MANUAL_PLAN if by_id[e].need > period + EPS), None) \
                if name == "manual-fixed" else None
            record.update({"status": "NO_PLAN", "why": f"{failing.id} needs {failing.need:.2f} ms" if failing
                           else "no complete plan passes both gates"})
        else:
            record.update({"status": "RUN", "why": ""}, **facts(path, period))
            record.update({k: r5(v) for k, v in record.items() if isinstance(v, float)})
        own = path if name == "manual-fixed" else optima[name][0]
        own_gaps = gaps(path, own, period)
        if own_gaps:
            own_gaps["shortest_paths"] = 1 if name == "manual-fixed" else optima[name][1]
        record.update(own_gaps)
        full_gaps = gaps(path, full_best, period, "full_")
        record.update({k: v for k, v in full_gaps.items() if k != "full_same_as_optimum"})
        record["same_as_full_optimum"] = full_gaps.get("full_same_as_optimum", "")
        records[name] = {k: record.get(k, "") for k in RECORD_COLUMNS}
        row = {"scheduler": name, "period_ms": r5(period), "candidates_us": r5(statistics.median(candidate_times)),
               "plan_us": r5(statistics.median(times)), "plan_us_min": r5(min(times)), "plan_us_max": r5(max(times)),
               "repeats": repeats, **used}
        if name == "adaptive":
            if path is not None:
                (table, text), table_times = timed(lambda: online_table(edges, period), table_repeats)
                table_text, table_sha = text, hashlib.sha256(text.encode()).hexdigest()
                reproduced, along, every = nominal_trace(table, path)
            else:
                table_times, reproduced, along, every = [], "", [], []
            row.update({"table_compile_us": r5(statistics.median(table_times)) if table_times else "",
                        "table_sha256": table_sha,
                        "decide_us": r5(statistics.median(every)) if every else "",
                        "decide_us_max": r5(max(every)) if every else "", "nominal_path_reproduced": reproduced})
        timing[name] = {k: row.get(k, "") for k in TIMING_COLUMNS}
    oracle = {"scheduler": "exhaustive-optimum", "period_ms": r5(period),
              "candidates_us": r5(statistics.median(candidate_times)), "plan_us": r5(statistics.median(full_times)),
              "plan_us_min": r5(min(full_times)), "plan_us_max": r5(max(full_times)), "repeats": len(full_times),
              "examined": "", "relaxed": full_count, "dp_calls": 0}
    timing["exhaustive-optimum"] = {k: oracle.get(k, "") for k in TIMING_COLUMNS}
    return {"period": period, "plans": plans, "records": records, "timing": timing,
            "table": table_text if with_table else None, "table_sha256": table_sha,
            "full_optimum": full_best, "full_shortest_paths": full_count}


# ---- the executable forms: the replayer's plan file and its options --------------------------------------------

def select_rows(path):
    """--co-run select's rows for a plan on the single-layer split: one row a sub-block — siglip, pg0 … pg17, in
    chain order — with its period's execution and the two sides' TPCs."""
    rows = []
    for e in path:
        names = (["siglip"] if e.i == 0 else []) + [f"pg{n}" for n in range(max(e.i - 1, 0), e.j - 1)]
        entry = ("serial", TPCS, TPCS) if e.serial else ("co-run", e.q, TPCS - e.q)
        rows += [(name, *entry) for name in names]
    if [row[0] for row in rows] != ["siglip"] + [f"pg{n}" for n in range(END - 1)]:
        raise AssertionError("a plan does not cover SigLIP and the 18 layers once, in chain order")
    return rows


def select_text(path, note=""):
    """The plan file's text: comment lines, then the columns the replayer reads (pi05/replay_run.py's read_plan)."""
    lines = [f"# pi05/schedulers.py: {label(path)} — one row a sub-block of the single-layer split, in chain order"]
    lines += [f"# {line}" for line in note.splitlines() if line]
    return "\n".join(lines + select_body(path)) + "\n"


def select_body(path):
    """The plan file's data: the columns and one row a sub-block — what makes a plan file the plan's (the comments
    may say who chose it)."""
    return [",".join(SELECT_HEADER)] + [",".join(map(str, row)) for row in select_rows(path)]


def same_plan(text, path):
    """Whether a plan file's text holds this plan's rows, whatever its comment lines say."""
    return [line for line in text.splitlines() if not line.startswith("#")] == select_body(path)


def takes(path):
    """--plan: the sub-blocks each period takes (the first takes siglip besides its layers)."""
    return [e.layers + (1 if t == 0 else 0) for t, e in enumerate(path)]


def lead_in(k):
    """--lead-in: at least LEAD_IN periods and a multiple of k (the replayer indexes the plan by (counted period −
    lead-in) mod k: any other lead-in starts the counted periods a phase off)."""
    return k * math.ceil(LEAD_IN / k)


def replay_args_static(path, period, select_file, out, refreshes):
    """The replayer's options for a static plan: the select path, the single-layer graphs, the plan file."""
    return ["--layout", "contract", "--steps", "10", "--num-steps", "10", "--lifecycle", "--versions", "2",
            "--co-run", "select", "--select-plan", str(select_file), "--block-layers", ",".join(["1"] * (END - 1)),
            "--plan", ",".join(map(str, takes(path))), "--arrive", str(len(path)), "--period-ms", str(float(period)),
            "--lead-in", str(lead_in(len(path))), "--refreshes", str(refreshes), "--out", str(out)]


def replay_args_adaptive(table, table_file, out, refreshes):
    """The replayer's options for the adaptive scheduler — Codex's own list (tools/pi05_full_tpc.py), that the replay
    runs what its compiler meant."""
    return full_tpc().replay_args(table, table_file, out, refreshes)


def executor():
    """pi05/replay_run.py's parse_args and read_plan, read out of its source (the module imports torch), with the
    names they read: the plan files and option lists this module writes are checked by the executor's own code
    before anything prints them."""
    def parts_of(path, keep):
        source = path.read_text()
        return source, [ast.get_source_segment(source, n) for n in ast.parse(source).body if keep(n)]
    wanted = {"parse_args", "tick_losses", "loss_sequence", "read_plan"}
    consts = {"CO_RUN", "PLAN_COLUMNS", "TPCS"}
    replay, replay_parts = parts_of(ROOT / "pi05" / "replay_run.py", lambda n: (
        isinstance(n, ast.FunctionDef) and n.name in wanted
        or isinstance(n, ast.Assign) and any(getattr(t, "id", "") in consts for t in n.targets)))
    _, layout = parts_of(ROOT / "pi05" / "layout.py", lambda n: (
        isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "LAYOUTS" for t in n.targets)))
    _, split = parts_of(ROOT / "pi05" / "blocks_run.py", lambda n: (
        isinstance(n, ast.FunctionDef) and n.name == "add_split_options"))
    policy = _module("online_policy", HERE / "online_policy.py")
    ns = {"argparse": argparse, "pathlib": pathlib, "hashlib": hashlib, "csv": csv,
          "__doc__": ast.get_docstring(ast.parse(replay)), "HERE": ROOT / "pi05",
          "POLICIES": policy.POLICIES, "APPENDABLE": policy.APPENDABLE, "PAUSES": policy.PAUSES}
    exec("\n\n".join(replay_parts + layout + split), ns)
    return ns["parse_args"], ns["read_plan"]


def _parsed(argv):
    parse, _read_plan = executor()
    saved = sys.argv
    sys.argv = ["replay_run.py", "--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", *argv]
    try:
        return parse()
    finally:
        sys.argv = saved


def check_static(argv, select_file):
    """The executor's own parser and plan reader on a static plan's option list and file -> the parsed options."""
    args = _parsed(argv)
    plan = executor()[1](select_file)
    if sum(args.plan) != len(plan) or args.arrive != len(args.plan) or len(args.block_layers.split(",")) != END - 1 \
            or args.lead_in % args.arrive or args.lead_in < LEAD_IN:
        raise AssertionError("the option list does not match the plan file")
    return args


def check_adaptive(argv, table_text):
    """The executor's own parser on the adaptive option list, and the policy's reading of the table."""
    args = _parsed(argv)
    policy = policy_class()(json.loads(table_text))
    if float(args.period_ms[0]) != policy.period or "full" not in policy.policies or not policy.best_publish_suffix:
        raise AssertionError("the option list does not match the online table")
    return args


# ---- the scan: a grid of budgets ------------------------------------------------------------------------------

def periods_of(text):
    """'lo:hi:step' -> the budgets, lo and hi included."""
    try:
        lo, hi, step = (float(x) for x in text.split(":"))
    except ValueError:
        raise ValueError(f"--scan takes lo:hi:step, not {text!r}") from None
    if not all(math.isfinite(x) for x in (lo, hi, step)) or lo <= 0 or step <= 0 or hi < lo:
        raise ValueError(f"--scan takes 0 < lo <= hi and step > 0, not {text!r}")
    return [round(lo + n * step, 6) for n in range(int(math.floor((hi - lo) / step + 1e-9)) + 1)]


def write_csv(path, rows, columns):
    """Rows as a CSV file with a fixed order of columns (a comment line first when the file is new)."""
    with pathlib.Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})


def dedup(solutions, schedulers=STATIC):
    """The measurement plan of the static schedulers: identical executable plans share one row.
    -> [{period_ms, plan_id, path, k, publish_ms, min_slack_ms, schedulers, n_schedulers, online_twin}] — a row a
    (budget, plan), the schedulers that chose it in SCHEDULERS' order; online_twin: the adaptive scheduler's initial
    plan at that budget is the same path (its window is still its own: the decision mechanism differs)."""
    rows = []
    for one in solutions:
        groups = {}
        for name in schedulers:
            path = one["plans"].get(name)
            if path is not None:
                groups.setdefault(path, []).append(name)
        for path, names in sorted(groups.items(), key=lambda item: SCHEDULERS.index(item[1][0])):
            f = facts(path, one["period"])
            rows.append({"period_ms": r5(one["period"]), "plan_id": f["plan_id"], "path": f["path"], "k": f["k"],
                         "publish_ms": r5(f["publish_ms"]), "min_slack_ms": r5(f["min_slack_ms"]),
                         "schedulers": "|".join(names), "n_schedulers": len(names),
                         "online_twin": int(one["plans"].get("adaptive") == path)})
    return rows
