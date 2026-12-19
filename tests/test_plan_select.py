#!/usr/bin/env python3
"""M3 step 5 — the plan selector, a plan's replay and its check — without torch or a board.

1. pi05/plan_selector.py on the measured grid (results/20261213-pair-grid/pair_grid.csv): the user's four schemes
   select what the user's tables of 2026-12-13 say, the predicted sums, the margin's influence; and on a synthetic
   grid the rule's edges — a sub-block every co-run of which loses, a tie between quotas, a cell not measured, a
   scheme left with nothing measured. The measured controls of the M3 batch beside the prediction.
2. The plan files through the replay tool's own reader (read_plan, read out of the source) and m3.py's, row for row;
   what read_plan refuses; the options through the replay tool's own parser.
3. SelectReplay.period, job_check and proof (read out of the source) on a fake GPU, as tests/test_replay_corun.py
   runs Replay.period: a serial period is the serial mode's and a co-run period the fixed mode's at its quota; the
   life cycle's binding; the job check under every side; the witness of every quota, with a slow host too.
4. m3.py check on plan windows (tests/plan_fixture.py): the plan's rows hold, and every fault fails its own row; the
   command line.
5. The batch's select_check.py on the same windows.

Usage: test_plan_select.py [path to the batch's select_check.py]  (default results/20261213-m3-select/select_check.py)"""
import argparse
import ast
import contextlib
import csv
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import textwrap
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "pi05"))
import m3  # noqa: E402
import plan_fixture  # noqa: E402
import plan_selector as selector  # noqa: E402

CHECK = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "20261213-m3-select" / "select_check.py"
GRID = ROOT / "results" / "20261213-pair-grid" / "pair_grid.csv"
CONTROLS = ROOT / "results" / "20261213-m3-conditions"
failures = []


def want(condition, message):
    print(("  ok   " if condition else "  FAIL ") + message)
    if not condition:
        failures.append(message)


def near(a, b, tol=0.1):
    return abs(a - b) <= tol


def table(plan):
    """a plan as the user's tables write it: {SigLIP | 3层块 | 2层块: what every sub-block of the kind takes}"""
    by_kind = {}
    for block, entry in plan.items():
        kind = selector.kind_of(block, [3, 2] * 4)
        by_kind.setdefault(kind, []).append(selector.label(entry))
    return {kind: v[0] if len(set(v)) == 1 else "/".join(v) for kind, v in by_kind.items()}


USER = {"SigLIP": "serial", "3层块": "serial", "2层块": "serial"}   # the user's tables of 2026-12-13
print("1. the selector on the measured grid")
want(GRID.exists(), f"the grid is in the tree: {GRID}")
cells = selector.read_grid(GRID)
blocks = selector.order_of(cells)
want(blocks == ["siglip"] + [f"pg{i}" for i in range(7)] and len(cells) == 64, f"the grid: 8 sub-blocks x (serial + 7 co-runs) = {len(cells)} cells")
plans = {name: selector.select(cells, blocks, selector.SCHEMES[name][1], 1.0) for name in selector.SCHEMES}
want(table(plans["S"]) == USER, f"S: every sub-block serial — {table(plans['S'])}")
want(all(entry == "co-run:2" for entry in plans["F"].values()), "F: every sub-block the co-run at 2/6")
want(table(plans["SEL-1"]) == {"SigLIP": "2/6", "3层块": "2/6", "2层块": "serial"},
     f"SEL-1 as the user's table (SigLIP and the 3-layer blocks 2/6, the 2-layer blocks serial): {table(plans['SEL-1'])}")
want(table(plans["SEL-2"]) == {"SigLIP": "2/6", "3层块": "2/6", "2层块": "1/7"},
     f"SEL-2 as the user's table (SigLIP and the 3-layer blocks 2/6, the 2-layer blocks 1/7): {table(plans['SEL-2'])}")
stats = {name: selector.figures(plan, cells) for name, plan in plans.items()}
for name, expected in (("S", 1318.6), ("F", 1282.1), ("SEL-1", 1282.1), ("SEL-2", 1267.1)):
    want(near(stats[name]["sum_ms"], expected), f"{name}: the predicted sum of the joint medians {stats[name]['sum_ms']:.1f} ms (about {expected})")
want(near(stats["F"]["sum_ms"] - stats["S"]["sum_ms"], -36.5) and near(stats["SEL-1"]["sum_ms"] - stats["F"]["sum_ms"], 0.0)
     and near(stats["SEL-2"]["sum_ms"] - stats["F"]["sum_ms"], -15.0),
     "the predicted differences: F − S −36.5, SEL-1 − F 0.0, SEL-2 − F −15.0 ms")
want(near(stats["S"]["max_ms"], 177.7) and near(stats["F"]["max_ms"], 166.5), "the tightest period: S 177.7 (SigLIP's), F 166.5")
at_zero = selector.select(cells, blocks, selector.SCHEMES["SEL-1"][1], 0.0)
want(at_zero["pg1"] == "serial" and at_zero["pg3"] == "co-run:2" and at_zero["pg5"] == "co-run:2",
     "SEL-1 with no margin: pg3 (+0.03) and pg5 (+0.38) turn co-run, pg1 (−0.39) stays serial")
at_five = selector.select(cells, blocks, selector.SCHEMES["SEL-2"][1], 5.0)
want(at_five["pg1"] == "serial" and at_five["pg3"] == "co-run:1" and at_five["pg5"] == "co-run:1",
     "SEL-2 with a 5 ms margin: pg1 (+4.55) falls back to serial, pg3 (+5.07) and pg5 (+5.37) keep 1/7")

print("2. the rule's edges on a synthetic grid")
def cell(joint, expert=150.0, p99=None):
    return {"block_id": "x", "mode": "fixed", "vlm_tpcs": "0", "expert_tpcs": "0", "n": 30, "joint_done_ms": joint,
            "joint_done_ms_p99": joint if p99 is None else p99, "expert_done_ms": expert, "vlm_done_ms": joint, "net_gain_ms": 0.0}
synth = {}
for block in ("siglip", "pg0", "pg1"):
    synth[block, "serial"] = cell(160.0)
for q in range(1, 8):
    synth["siglip", f"co-run:{q}"] = cell(160.0 + q)          # every co-run loses, the more the smaller the Expert's share
    synth["pg0", f"co-run:{q}"] = cell(150.0)                  # a tie over every quota: the smallest VLM quota wins
synth["pg1", "co-run:2"] = cell(150.0)
synth["pg1", "co-run:1"] = cell(149.0)                         # only 1 and 2 are measured
order = selector.order_of(synth)
edge = selector.select(synth, order, selector.SCHEMES["SEL-2"][1], 1.0)
want(edge == {"siglip": "serial", "pg0": "co-run:1", "pg1": "co-run:1"},
     f"a sub-block that always loses stays serial; a tie goes to the smaller VLM quota; a cell not measured is no candidate: {edge}")
edge = selector.select(synth, order, selector.SCHEMES["SEL-1"][1], 1.0)
want(edge == {"siglip": "serial", "pg0": "co-run:2", "pg1": "co-run:2"}, f"SEL-1 among serial and 2/6 only: {edge}")
edge = selector.select(synth, order, selector.SCHEMES["F"][1], 1.0)
want(edge == {"siglip": "co-run:2", "pg0": "co-run:2", "pg1": "co-run:2"}, "F takes 2/6 whatever its gain")
for block, candidates, message in (("pg1", ["co-run:7"], "no cell measured for the scheme's candidate"),
                                    ("pg9", ["serial", "co-run:3"], "a sub-block the grid does not hold")):
    try:
        selector.select(synth, [block], candidates, 1.0)
        want(False, f"{message}: refused")
    except SystemExit as e:
        want(block in str(e), f"{message}: refused — {e}")

if (CONTROLS / "m3-serial-P180" / "summary_replay.json").exists():
    got = {name: selector.measured(CONTROLS / f"m3-{mode}-P180", 180, blocks) for name, mode in (("S", "serial"), ("F", "fixed"))}
    sums = {name: sum(v["median"] for v in w["block"].values()) for name, w in got.items()}
    want(near(sums["S"], 1325.2) and near(sums["F"], 1287.4), f"the M3 controls beside the prediction: measured {sums['S']:.1f} / {sums['F']:.1f} against "
         f"predicted {stats['S']['sum_ms']:.1f} / {stats['F']['sum_ms']:.1f}")
    apart = (sums["F"] - sums["S"]) - (stats["F"]["sum_ms"] - stats["S"]["sum_ms"])
    want(near(sums["F"] - sums["S"], -37.7) and abs(apart) <= 1.5,
         f"F − S measured {sums['F'] - sums['S']:+.1f} against predicted {stats['F']['sum_ms'] - stats['S']['sum_ms']:+.1f}: {apart:+.1f} ms apart")
    offsets = [w["block"][b]["median"] - cells[b, plans[n][b]]["joint_done_ms"] for n, w in got.items() for b in blocks]
    want(0.3 <= min(offsets) and max(offsets) <= 1.2, f"what the replay adds to a cell's joint, per period: {min(offsets):+.2f} to {max(offsets):+.2f} ms")
else:
    print(f"  (the M3 controls are not in this tree: {CONTROLS})")

print("3. the plan files, read by the replay tool and by m3.py")
source = (ROOT / "pi05" / "replay_run.py").read_text()
tree = ast.parse(source)


def parts_of(keep):
    return [ast.get_source_segment(source, n) for n in ast.parse(source).body if keep(n)]


def parts_of_file(path, keep):
    text = path.read_text()
    return [ast.get_source_segment(text, n) for n in ast.parse(text).body if keep(n)]


ns = {"argparse": argparse, "csv": csv, "pathlib": pathlib, "PLAN_COLUMNS": ["block", "execution", "vlm_tpcs", "expert_tpcs"],
      "TPCS": 8, "CO_RUN": ("serial", "dual", "fixed", "return", "select"), "HERE": ROOT / "pi05",
      "__doc__": ast.get_docstring(tree)}   # the constants and the name parse_args reads, as the real module has them
exec("\n\n".join(parts_of(lambda n: isinstance(n, ast.FunctionDef) and n.name in ("parse_args", "read_plan")
                           or isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "CO_RUN" for t in n.targets))
                 + parts_of_file(ROOT / "pi05" / "layout.py", lambda n: isinstance(n, ast.Assign)
                                 and any(getattr(t, "id", "") == "LAYOUTS" for t in n.targets))
                 + parts_of_file(ROOT / "pi05" / "blocks_run.py", lambda n: isinstance(n, ast.FunctionDef)
                                 and n.name == "add_split_options")), ns)
parse, read_plan = ns["parse_args"], ns["read_plan"]
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    text = selector.plan_text("SEL-2 选择性配额", plans["SEL-2"], 1.0, GRID)
    (scratch / "plan_SEL-2.csv").write_text(text)
    by_tool = read_plan(scratch / "plan_SEL-2.csv")
    by_m3 = m3.plan_of(scratch / "plan_SEL-2.csv")
    want([(e["block"], e["execution"], e["vlm_tpcs"], e["expert_tpcs"]) for e in by_m3] == by_tool
         == [(b, "co-run", 2, 6) if b not in ("pg1", "pg3", "pg5") else (b, "co-run", 1, 7) for b in blocks],
         "the replay tool's reader and m3.py's read the same eight rows: SEL-2 as selected")
    want(by_tool[0] == ("siglip", "co-run", 2, 6) and by_tool[2] == ("pg1", "co-run", 1, 7) and len(by_tool) == 8,
         f"SEL-2's rows in chain order: {by_tool[:3]} …")
    for name, bad, message in (
            ("columns", "siglip,co-run,2,6\npg0,co-run,2,6\n", "no column line"),
            ("figures", "block,execution,vlm_tpcs,expert_tpcs\nsiglip,serial,8,6\n", "serial with other figures"),
            ("figures", "block,execution,vlm_tpcs,expert_tpcs\nsiglip,co-run,2,5\n", "a co-run whose sides do not add up"),
            ("figures", "block,execution,vlm_tpcs,expert_tpcs\nsiglip,parallel,2,6\n", "an execution that is neither"),
            ("figures", "block,execution,vlm_tpcs,expert_tpcs\nsiglip,co-run,0,8\n", "a VLM without a TPC"),
            ("twice", "block,execution,vlm_tpcs,expert_tpcs\nsiglip,serial,8,8\nsiglip,serial,8,8\n", "a sub-block named twice"),
            ("empty", "# only a comment\n", "no rows")):
        (scratch / f"bad_{name}.csv").write_text(bad)
        try:
            read_plan(scratch / f"bad_{name}.csv")
            want(False, f"read_plan refuses {message}")
        except SystemExit:
            want(True, f"read_plan refuses {message}")
    sys.argv = ["replay_run.py", "--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + m3.arguments(
        "select", plan=scratch / "plan_SEL-2.csv")
    args = parse()
    want(args.co_run == "select" and args.select_plan == scratch / "plan_SEL-2.csv" and args.lifecycle and args.period_ms == [180.0]
         and args.expect_clocks == [2201600, 1300500000, 3199000000] and not args.plan,
         "m3.py arguments select, through the replay tool's own parser: --co-run select with the plan, the fixed conditions")
    for extra, message in ((["--co-run", "select"], "select without a plan"), (["--select-plan", str(scratch / "plan_SEL-2.csv")], "a plan without select"),
                           (["--co-run", "select", "--select-plan", str(scratch / "plan_SEL-2.csv"), "--mark-steps"], "select with --mark-steps")):
        sys.argv = ["replay_run.py", "--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + extra
        try:
            parse()
            want(False, f"the parser refuses {message}")
        except SystemExit:
            want(True, f"the parser refuses {message}")
    for mode, message in (("fixed", "a plan for the fixed mode"), ("select", "select without a plan")):
        try:
            m3.arguments(mode, plan=scratch / "plan_SEL-2.csv" if mode == "fixed" else None)
            want(False, f"m3.py refuses {message}")
        except SystemExit:
            want(True, f"m3.py refuses {message}")

print("4. SelectReplay on a fake GPU: period, job_check, proof")
now = [0]
streams = []


class Stream:
    def __init__(self):
        self.free_at = 0
        streams.append(self)

    def wait_stream(self, other):
        self.free_at = max(self.free_at, other.free_at)

    def synchronize(self):
        now[0] = max(now[0], self.free_at)


current = [None]


class InStream:
    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        current[0] = self.stream

    def __exit__(self, *exc):
        current[0] = None


class Event:
    def __init__(self, enable_timing=False):
        self.at = self.stream = None

    def record(self, stream=None):
        self.stream = stream or current[0]
        self.at = self.stream.free_at

    def query(self):
        return self.at is not None and self.at <= now[0]

    def synchronize(self):
        now[0] = max(now[0], self.at)

    def elapsed_time(self, other):
        return (other.at - self.at) / 1e6


class Seen:
    def __init__(self):
        self.sms = set()

    def zero_(self):
        self.sms.clear()


class Value:
    """a buffer the graphs write: the noise, the steps' result or a job graph's"""

    def __init__(self, value="noise"):
        self.value = value

    def copy_(self, other):
        self.value = other.value if isinstance(other, Value) else other

    def clone(self):
        return Value(self.value)


class Graph:
    def __init__(self, ms, sms=(), seen=None, target=None, result=None):
        self.ms, self.sms, self.seen, self.target, self.result = ms, sorted(sms), seen, target, result
        self.runs = 0

    def replay(self):
        stream = current[0] or DEFAULT   # outside a stream context (the job check's replays): the default stream
        stream.free_at = max(stream.free_at, now[0]) + int(self.ms * 1e6)
        if self.seen is not None:
            self.seen.sms = set(self.sms)
        if self.target is not None:
            self.target.value = self.result
        self.runs += 1


class Witness:
    def buffer(self):
        return Seen()

    def seen_sms(self, seen):
        return sorted(seen.sms)


DEFAULT = types.SimpleNamespace(free_at=0)   # the stream a graph outside any stream context runs on

BLOCK = {"siglip": 39.8, "pg0": 29.0, "pg1": 19.3, "pg2": 28.9, "pg3": 19.3, "pg4": 29.2, "pg5": 19.6, "pg6": 29.4}
JOB = {8: 137.8, 6: 160.8, 5: 169.0, 7: 152.5}   # the Expert job's ms by its own TPCs (the grid's cells)


class Blocks:
    """the graphs of one Blocks object: {None: unmasked}, {(block, q): on the VLM's lowest q TPCs}, {("expert", q):
    the Expert's step graph on the rest}; every set has an "expert" step graph, as the real capture gives"""

    def __init__(self, quotas=(), host_ms=0.0):
        self.host_ms = host_ms
        self.x_t, self.timestep, self.times = Value(), Value(1.0), list(range(10))
        self.calls = []
        self.sets = {None: {name: self._one(name, range(16), 1.0) for name in BLOCK}}
        for q in quotas:
            self.sets.update({(name, q): {name: self._one(name, range(2 * q), 5.76 / q)} for name in BLOCK})
        for key in list(self.sets) + [("expert", q) for q in quotas]:
            sms = range(2 * key[1], 16) if key else range(16)   # a set's step graph on the Expert's SMs of that quota
            seen = Seen()
            self.sets.setdefault(key, {})["expert"] = {"graph": Graph(13.8, sms, seen, self.x_t, "steps"), "seen": seen}

    def _one(self, name, sms, factor):
        seen = Seen()
        return {"graph": Graph(BLOCK[name] * factor, sms, seen), "seen": seen}

    def replay_block(self, name, key=None):
        self.calls.append((name, key))
        now[0] += int(self.host_ms * 1e6)
        self.sets[key][name]["graph"].replay()


def job(ms, sms, target, result="steps"):
    seen = Seen()
    return {"graph": Graph(ms, sms, seen, target, result), "seen": seen}


torch = types.SimpleNamespace(cuda=types.SimpleNamespace(stream=InStream, Event=Event,
                                                         synchronize=lambda: now.__setitem__(0, max([now[0]] + [s.free_at for s in streams]))),
                              no_grad=contextlib.nullcontext, equal=lambda a, b: a.value == b.value)
ns = {"torch": torch, "timed": Event, "time": types.SimpleNamespace(perf_counter_ns=lambda: now[0]), "TPCS": 8}
replay_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Replay")
select_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SelectReplay")
replay_methods = {n.name: n for n in replay_class.body if isinstance(n, ast.FunctionDef)}
select_methods = {n.name: n for n in select_class.body if isinstance(n, ast.FunctionDef)}
want(set(select_methods) == {"__init__", "_under", "_restore", "period", "job_check", "proof"}, f"SelectReplay's methods: {sorted(select_methods)}")
exec(textwrap.dedent("class Replay:\n"
                     + textwrap.indent("\n\n".join(ast.get_source_segment(source, replay_methods[m]) for m in ("period", "_co_run", "job_check")), "    "))
     + "\n\n" + ast.get_source_segment(source, select_class), ns)
Replay, SelectReplay = ns["Replay"], ns["SelectReplay"]
# what __init__ builds is what the tests put in place by hand: the tuples' order is read off the source
init = ast.get_source_segment(source, select_methods["__init__"])
want('self.sides = {"serial": ("serial", None, None, self.job, self.jobs, [], [])}' in init
     and 'self.sides[str(quota)] = ("fixed", quota, ("expert", quota), jobs[0],' in init
     and "self.mode, self.quota, self.expert_key, self.job, self.jobs, self.vlm_sms, self.expert_sms = self.sides[label]" in
     ast.get_source_segment(source, select_methods["_under"]),
     "__init__ fills self.sides and _under reads it in the same order: mode, quota, expert key, job, jobs, the two sides' SMs")

ALL, TWO, ONE = ("serial", 8, 8), ("co-run", 2, 6), ("co-run", 1, 7)
PLANS = {"S": {b: ALL for b in BLOCK},
         "F": {b: TWO for b in BLOCK},
         "SEL-1": {b: ALL if b in ("pg1", "pg3", "pg5") else TWO for b in BLOCK},
         "SEL-2": {b: ONE if b in ("pg1", "pg3", "pg5") else TWO for b in BLOCK}}


def make(plan, lifecycle=False, host_ms=0.0, bad=None):
    """a SelectReplay of the real class under `plan`, its attributes as __init__ leaves them. bad: a side's label
    ("serial", "2", "1") whose job graph leaves another x_t than the step graphs."""
    now[0] = 0
    streams.clear()
    r = SelectReplay.__new__(SelectReplay)
    r.mode, r.mark_steps, r.steps, r.noise, r.witness = "select", False, 10, "noise", Witness()
    r.blocks, r.layers = list(BLOCK), {name: 3 for name in BLOCK}
    r.stream, r.expert_stream, r.vlm_stream, r.join_stream = (Stream() for _ in range(4))
    quotas = sorted({e[1] for e in plan.values() if e[0] == "co-run"})
    if lifecycle:
        r.versions = [Blocks(quotas, host_ms), Blocks(quotas, host_ms)]
        r.expert, r.vlm = r.versions
        r.lifecycle = {"published": 0, "building": 1, "free": [], "inputs": False, "version_input": {0: "A", 1: "A"},
                       "references": {"A": Value("steps")}, "observations": {}, "reader_done": {}}
    else:
        r.expert, r.vlm = Blocks(quotas, host_ms), Blocks(quotas, host_ms)
        r.versions = r.lifecycle = None
    targets = [v.x_t for v in r.versions] if lifecycle else [r.expert.x_t]
    r.job = job(JOB[8], range(16), targets[0], "job" if bad == "serial" else "steps")
    r.jobs = [job(JOB[8], range(16), t, "job" if bad == "serial" else "steps") for t in targets] if lifecycle else None
    r.sides = {"serial": ("serial", None, None, r.job, r.jobs, [], [])}
    r.partition = {}
    for q in quotas:
        jobs = [job(JOB[8 - q], range(2 * q, 16), t, "job" if bad == str(q) else "steps") for t in targets]
        vlm_sms, expert_sms = list(range(2 * q)), list(range(2 * q, 16))
        r.partition[q] = {"names": [n for n, e in plan.items() if e == ("co-run", q, 8 - q)], "vlm_sms": vlm_sms, "expert_sms": expert_sms}
        r.sides[str(q)] = ("fixed", q, ("expert", q), jobs[0], jobs if lifecycle else None, vlm_sms, expert_sms)
    r.of = dict(plan)
    r.side_of = {n: "serial" if e[0] == "serial" else str(e[1]) for n, e in plan.items()}
    r.as_run = ("select", None, None, r.job, r.jobs, [], [])
    r.mode, r.quota, r.expert_key, r.job, r.jobs, r.vlm_sms, r.expert_sms = r.as_run
    return r


r = make(PLANS["SEL-2"])
for block, entry in zip(BLOCK, PLANS["SEL-2"].values()):
    side = r.sides[r.side_of[block]]
    q = entry[1]
    ran = side[3]["graph"].runs
    r.vlm.calls.clear()
    m = r.period([block])
    job_runs = side[3]["graph"].runs - ran   # this period ran its side's job graph once
    if entry[0] == "co-run":
        want(m["plan_entry"] == entry and m["restricted"] == "1" and r.vlm.calls == [(block, (block, q))]
             and job_runs == 1 and m["vlm_done"] is not None and m["expert_done"].stream is r.expert_stream
             and m["marks"][0][1].stream is r.vlm_stream and m["returns"] == 0,
             f"SEL-2, a period of {block}: the job of its side ({side[1]}) on the Expert stream, the sub-block's graph of quota {q} on the VLM stream, restricted 1")
    else:
        want(m["plan_entry"] == entry and m["restricted"] == "0" and r.vlm.calls == [(block, None)] and m["vlm_done"] is None
             and m["marks"][0][1].stream is r.stream, f"a period of {block}: serial, on one stream")
    want(r.mode == "select" and r.job is r.sides["serial"][3] and r.quota is None and r.expert_key is None and r.vlm_sms == [],
         f"after the period of {block} the run is itself again (mode select, the job of all TPCs, no quota)")
r = make(PLANS["SEL-1"])
m = r.period(["pg1"])
times = [m["start"].at, m["expert_done"].at] + [e.at for _, began, done in m["marks"] for e in (began, done)] + [m["end"].at]
want(m["expert_done"].at - m["start"].at == 137_800_000 and times == sorted(times) and r.vlm.calls == [("pg1", None)] and m["restricted"] == "0"
     and m["plan_entry"] == ALL, "SEL-1, a period of pg1: the serial mode's period — the job of 137.8 ms as one graph, then the sub-block unmasked")
r = make(PLANS["SEL-1"])
m = r.period(["pg0"])
want(m["expert_done"].at - m["start"].at == 160_800_000 and r.vlm.calls == [("pg0", ("pg0", 2))] and m["restricted"] == "1",
     "SEL-1, a period of pg0: the fixed mode's at 2/6 — the job of 160.8 ms beside the sub-block's 2-TPC graph")
try:
    make(PLANS["SEL-1"]).period(["pg1", "pg2"])
    want(False, "a period of a serial sub-block and a co-run one is refused")
except SystemExit as e:
    want("different plan entries" in str(e), f"a period of a serial sub-block and a co-run one is refused — {e}")
m = make(PLANS["F"]).period(["pg1", "pg2"])
want(m["restricted"] == "11" and m["plan_entry"] == TWO, "a period of two co-run sub-blocks of one quota: both under the partition")
m = make(PLANS["SEL-2"]).period([])
want(m["plan_entry"] == ALL and m["expert_done"].at - m["start"].at == 137_800_000 and m["restricted"] == "" and m["vlm_done"] is None,
     "a period without sub-blocks: the Expert job alone on all TPCs")
r = make(PLANS["SEL-2"], lifecycle=True)
r.versions[1].calls.clear()
m = r.period(["siglip"])
want(m["reader_version"] == 0 and m["build_version"] == 1 and m["xt_ok"] is True and m["restricted"] == "1"
     and r.versions[1].calls == [("siglip", ("siglip", 2))] and r.versions[0].calls == [] and m["publish_ns"] is not None
     and r.sides["2"][4][0]["graph"].runs == 1 and r.sides["2"][4][1]["graph"].runs == 0,
     "lifecycle: the published version's job graph of the side beside the building version's quota graphs; the publish stamped")
want(make(PLANS["SEL-2"]).job_check() and make(PLANS["SEL-2"], lifecycle=True).job_check() and make(PLANS["S"]).job_check(),
     "job_check: every side's job graph leaves what its step graphs do")
for name in ("SEL-1", "SEL-2"):
    for side in ("serial", "2", "1"):
        there = side in make(PLANS[name]).sides   # SEL-1: serial and 2; SEL-2: 2 and 1
        got = make(PLANS[name], lifecycle=True, bad=side).job_check()
        want(got == (not there), f"job_check, {name} with a wrong job graph on the {side} side ({'a side of the plan' if there else 'not one'}): {got}")
want(make(PLANS["SEL-2"]).mode == "select" and make(PLANS["SEL-2"]).as_run[0] == "select", "the run's own attributes are back after the checks")

for host, name_of in ((0.0, "a fast host"), (60.0, "the host 60 ms between two launches, the job long over")):
    r = make(PLANS["SEL-2"], host_ms=host)
    proof = r.proof()
    want(set(proof["sides"]) == {"2", "1"} and not proof["wrong"]
         and proof["sides"]["2"]["names"] == ["siglip", "pg0", "pg2", "pg4", "pg6"] and proof["sides"]["1"]["names"] == ["pg1", "pg3", "pg5"]
         and all(proof["sides"][s]["sms"]["expert"] == list(range(2 * int(s), 16)) for s in ("1", "2"))
         and all(proof["sides"][s]["sms"][b] == list(range(2 * int(s))) for s in ("1", "2") for b in proof["sides"][s]["names"]),
         f"SEL-2's witness, {name_of}: a period per quota with that quota's sub-blocks, every graph on its side's SMs, nothing wrong")
    limited = [key for block, key in r.vlm.calls]
    want(all(key == (block, key[1]) for block, key in r.vlm.calls), f"SEL-2's witness, {name_of}: every sub-block replayed as its quota's graph")
r = make(PLANS["SEL-1"])
proof = r.proof()
want(set(proof["sides"]) == {"serial", "2"} and proof["sides"]["serial"]["names"] == ["pg1", "pg3", "pg5"]
     and proof["sides"]["serial"]["wrong"] == {} and proof["sides"]["serial"]["sms"]["pg1"] == list(range(16)),
     "SEL-1's witness: the serial sub-blocks in one serial period, their graphs on all 16 SMs, listed and not judged")
r = make(PLANS["S"])
want(set(r.proof()["sides"]) == {"serial"} and r.proof()["wrong"] == {}, "S's witness: the serial side only")
r = make(PLANS["SEL-2"], lifecycle=True)
proof = r.proof()
want(all("versions" in one and set(one["versions"]) == {1} and not one["versions"][1]["wrong"] for one in proof["sides"].values())
     and r.lifecycle["published"] == 0 and r.lifecycle["building"] == 1,
     "lifecycle: each side witnessed once per version as the builder, and the pool's state is back")
r = make(PLANS["SEL-2"])
r.vlm.sets[("pg2", 2)]["pg2"]["graph"].sms = [0, 1, 2, 3, 9]   # a graph that runs outside its quota
proof = r.proof()
want(proof["wrong"] == {"2:pg2": [0, 1, 2, 3, 9]}, f"a masked graph outside its side's SMs is named with its side: {proof['wrong']}")

print("5. m3.py check and the batch's select_check.py on plan windows")
PLANS_DIR = ROOT / "results" / "20261213-m3-select" / "plans"
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    for name in ("S", "F", "SEL-1", "SEL-2"):
        plan_file = PLANS_DIR / f"plan_{name}.csv"
        folder = plan_fixture.write_select(scratch / f"{name}-P180", plan_file, GRID, periods=64)
        rows, failed = m3.check(folder, "select", plan=plan_file)
        got = [tuple(e[key] for key in m3.PLAN_COLUMNS) for e in json.load(open(folder / "summary_replay.json"))["environment"]["co_run"]["plan"]]
        want(not failed and len(rows) == 27 and got == [tuple(e.values()) for e in m3.plan_of(plan_file)]
             and [r[1] for r in rows if r[1].startswith("查:")][-2:] == ["查: 各周期按计划执行", "查: 分区的见证"],
             f"{name}: a plan window passes the fixed conditions with the plan's three rows ({len(rows)} rows)"
             + ("" if not failed else " — failed: " + ", ".join(f"{r[1]}: {r[3]}" for r in failed)))
        run = subprocess.run([sys.executable, str(CHECK), str(folder), str(plan_file), str(GRID)], capture_output=True, text=True)
        want(run.returncode == 0 and "select check passed" in run.stdout, f"{name}: the batch's select_check.py accepts the window"
             + ("" if run.returncode == 0 else " — " + run.stdout.strip()[-300:] + run.stderr.strip()[-300:]))
    folder = plan_fixture.write_select(scratch / "sel1-P180", PLANS_DIR / "plan_SEL-1.csv", GRID, periods=64)
    run = subprocess.run([sys.executable, str(ROOT / "pi05" / "m3.py"), "check", str(folder), "select", "--plan", str(PLANS_DIR / "plan_SEL-1.csv")],
                         capture_output=True, text=True)
    want(run.returncode == 0 and "the plan plan_SEL-1.csv): PASS" in run.stdout, "the command line: check … select --plan … — exit 0, PASS")
    run = subprocess.run([sys.executable, str(ROOT / "pi05" / "m3.py"), "check", str(folder), "select"], capture_output=True, text=True)
    want(run.returncode != 0 and "--plan FILE" in (run.stderr + run.stdout), "the command line: a select window without its plan is refused")
    run = subprocess.run([sys.executable, str(CHECK), str(folder), str(PLANS_DIR / "plan_SEL-2.csv"), str(GRID)], capture_output=True, text=True)
    want(run.returncode == 1 and "计划" in run.stdout and "各周期按计划执行" in run.stdout and "FAIL" in run.stdout.splitlines()[0],
         "SEL-1's window read as SEL-2: the plan row and the periods' row fail, the check exits 1")
    for fault, row, name in (("execution", "查: 各周期按计划执行", "SEL-2"), ("quota", "查: 各周期按计划执行", "SEL-2"),
                             ("restricted", "查: 各周期按计划执行", "SEL-1"), ("few", "查: 各周期按计划执行", "SEL-1"),
                             ("witness", "查: 分区的见证", "SEL-2"), ("nowitness", "查: 分区的见证", "SEL-2"), ("record", "计划", "SEL-1")):
        folder = plan_fixture.write_select(scratch / f"fault-{fault}", PLANS_DIR / f"plan_{name}.csv", GRID, periods=64, fault=fault)
        rows, failed = m3.check(folder, "select", plan=PLANS_DIR / f"plan_{name}.csv")
        want([r[1] for r in failed] == [row], f"the fault {fault!r} fails its own row {row!r} and no other"
             + ("" if [r[1] for r in failed] == [row] else f" — failed: {[r[1] for r in failed]}"))
    folder = plan_fixture.write_select(scratch / "untimed", PLANS_DIR / "plan_SEL-2.csv", GRID, periods=16, lead_in=8, locked=False)
    rows, failed = m3.check(folder, "select", untimed=True, plan=PLANS_DIR / "plan_SEL-2.csv")
    want(not failed, "a smoke (unlocked): the frequencies are shown and not judged, the plan's rows judged")
    run = subprocess.run([sys.executable, str(CHECK), str(folder), str(PLANS_DIR / "plan_SEL-2.csv"), str(GRID), "--untimed"], capture_output=True, text=True)
    want(run.returncode == 0, "the batch's select_check.py --untimed accepts a smoke")
    # the selector's comparison on the four windows
    command = [sys.executable, str(ROOT / "pi05" / "plan_selector.py"), "--grid", str(GRID)] + [
        piece for name in ("S", "F", "SEL-1", "SEL-2") for piece in ("--windows", f"{name}={scratch / f'{name}-P180'}")]
    run = subprocess.run(command, capture_output=True, text=True)
    want(run.returncode == 0 and "实测 F − S -36.5" in run.stdout and "SEL-2 − F -15.0" in run.stdout,
         "the selector prints the four windows beside the prediction (the fixture's figures are the grid's plus the notice)"
         + ("" if run.returncode == 0 else " — " + run.stderr.strip()[-300:]))
    for mode in m3.MODES:
        rows, failed = m3.check(plan_fixture.m3_fixture.write(scratch / f"old-{mode}", mode, periods=64), mode)
        want(not failed and len(rows) == 25, f"the {mode} mode's window: still 25 rows, none failed")

print("6. the batch's select_table.py over a batch's windows")
spec = importlib.util.spec_from_file_location("select_table", CHECK.with_name("select_table.py"))
select_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(select_table)
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    batch = scratch / "results" / "batch"   # under a results/, where the table looks for the single-execution windows
    (batch / "plans").mkdir(parents=True)
    cells = plan_fixture.cells_of(GRID)
    plans = {name: {e["block"]: e for e in m3.plan_of(PLANS_DIR / f"plan_{name}.csv")} for name in ("S", "F", "SEL-1", "SEL-2")}
    for name in plans:
        (batch / "plans" / f"plan_{name}.csv").write_text((PLANS_DIR / f"plan_{name}.csv").read_text())
        for round_ in (1, 2):
            folder = plan_fixture.write_select(batch / f"plan-{name}-P180-r{round_}", PLANS_DIR / f"plan_{name}.csv", GRID, periods=64)
            (batch / f"plan-{name}-P180-r{round_}.passed").touch()
    plan_fixture.write_select(batch / "plan-SEL-2-P180-r1.attempt1", PLANS_DIR / "plan_SEL-2.csv", GRID, periods=64)   # a failed attempt: not read
    for side, path in select_table.REFERENCES.items():
        plan_fixture.m3_fixture.write(scratch / path, "serial" if side == "serial" else "fixed", 180, 64, 8,
                                      vlm_tpcs=1 if side == "1/7" else 2)

    def table():
        run = subprocess.run([sys.executable, str(CHECK.with_name("select_table.py")), str(batch), "--grid", str(GRID)],
                             capture_output=True, text=True)
        return run, run.stdout.splitlines()

    def section(first, following):
        """the lines of one section: from its header up to the next section's"""
        a = next(i for i, x in enumerate(lines) if x.startswith(first))
        return lines[a:next((i for i, x in enumerate(lines) if x.startswith(following) and i > a), len(lines))]

    def numbers(line):
        return [float(t) for t in re.findall(r"[+-]\d+\.\d+", line)]

    run, lines = table()
    kv = round(cells["pg6", "co-run:2"]["vlm_done_ms"] - cells["pg6", "serial"]["joint_done_ms"], 1)   # F's KV goes out when its VLM is done
    last = plan_fixture.m3_fixture.BLOCKS[-1]   # pg6: serial in S, 2/6 in the others — so the ready readings differ only in F − S
    ready = round(cells[last, "co-run:2"]["joint_done_ms"] - cells[last, "serial"]["joint_done_ms"], 1)
    figures = ("Σ子块 p50", "每次刷新累计 p50", "KV 发布 p50", "周期末就绪 p50")
    expected = {   # every figure: round 1, round 2, the median, the range's two ends. S's refresh sums read 0.3 lower than
        # its blocks' medians in the median refresh: the fixture's serial rows are 0.3 longer every 7th period
        "F − S": {"Σ子块 p50": [-36.5] * 5, "每次刷新累计 p50": [-36.8] * 5, "KV 发布 p50": [kv] * 5, "周期末就绪 p50": [ready] * 5},
        "SEL-1 − F": {what: [0.0] * 5 for what in figures},
        "SEL-2 − F": {"Σ子块 p50": [-15.0] * 5, "每次刷新累计 p50": [-15.0] * 5, "KV 发布 p50": [0.0] * 5, "周期末就绪 p50": [0.0] * 5}}
    got, predicted = {}, {}
    for head in [x for x in lines if re.match(r"   (F − S|SEL-1 − F|SEL-2 − F)（", x)]:
        block = lines[lines.index(head) + 1:]
        block = block[:next((i for i, x in enumerate(block) if not x.startswith("      ")), len(block))]
        name = head.strip()
        name = name[:name.index("（")]
        predicted[name] = float(re.search(r"([+-]\d+\.\d+)$", head).group(1))
        got[name] = {x.split("第1轮")[0].strip(): numbers(x) for x in block if "第1轮" in x}
    want(run.returncode == 0 and "8 windows" in lines[0] and "S 2, F 2, SEL-1 2, SEL-2 2" in lines[0] and "attempt" not in run.stdout,
         "select_table.py: eight passed windows (a failed attempt is not read)" + ("" if run.returncode == 0 else " — " + run.stderr.strip()[-300:]))
    want(got == expected, "select_table.py: the three comparisons, every figure per round with its median and range"
         + ("" if got == expected else f" (got {got})"))
    want(predicted == {"F − S": -36.5, "SEL-1 − F": 0.0, "SEL-2 − F": -15.0}, "select_table.py: the predictions are the grid's")
    totals = {name: round(sum(cells[b, plan_fixture.entry_name(e)]["joint_done_ms"] for b, e in plans[name].items()) + m3.K * plan_fixture.NOTICE, 2)
              for name in plans}
    sums = next(x for x in lines if x.startswith("Σ"))
    want(all(f"{totals[name]:.2f}" in sums for name in plans),
         f"section 1: each scheme's Σ of the per-block p50s is its cells' joints plus the notice a period ({totals})")
    section3 = section("3. ", "4. ")
    publish = {name: (m3.K - 1) * 180 + (cells[plan_fixture.m3_fixture.BLOCKS[-1], plan_fixture.entry_name(plans[name][plan_fixture.m3_fixture.BLOCKS[-1]])]["joint_done_ms"]
                                         if plans[name][plan_fixture.m3_fixture.BLOCKS[-1]]["execution"] == "serial"
                                         else cells[plan_fixture.m3_fixture.BLOCKS[-1], plan_fixture.entry_name(plans[name][plan_fixture.m3_fixture.BLOCKS[-1]])]["vlm_done_ms"]) + 0.5
               for name in plans}
    want(all(any(x.startswith(f"{name:8s}") and f"{publish[name]:.2f} /" in x for x in section3) for name in plans),
         f"section 3: the KV is published when the last sub-block is, every scheme ({publish})")
    section4 = section("4. ", "5. ")
    want(any(re.match(r"\s+SEL-2\s+1/7\s+48\s", x) for x in section4) and any(re.match(r"\s+SEL-2\s+2/6\s+80\s", x) for x in section4),
         "section 4a: the periods by execution, pooled over the windows (SEL-2: 48 at 1/7, 80 at 2/6)")
    want(any(re.match(r"\s+m3-serial-P180\s+serial\s+64\s", x) for x in section4) and any(re.match(r"\s+q1-fixed-P180\s+1/7\s+64\s", x) for x in section4),
         "section 4a: the single-execution windows beside them")
    want(any("(未运行)" in x for x in section4) and any(re.match(r"\s+SEL-2\s+pg1（对单执行窗口）\s+1/7\s", x) for x in section4)
         and sum(re.match(r"\s+(S|F|SEL-1|SEL-2)\s+(pg\d|siglip)（", x) is not None for x in section4) == 32,
         "section 4b/4c: no micro-benchmark yet; the 32 rows of mixed against single-execution (SEL-2's 2-layer blocks against the fixed 1/7 window)")
    (batch / "lookup_cost.txt").write_text("  S       a period:    400 ns, of which the plan's lookup and switch    380 ns\n  a second line\n")
    run, lines = table()
    want(run.returncode == 0 and "      a second line" in lines and "(未运行)" not in run.stdout, "section 4b: the micro-benchmark's lines are read in when they are there")
    last6 = section("6. ", "\0")
    rows = [x for x in last6 if x.lstrip().startswith("plan-")]
    want(len(rows) == 8 and all(x.rstrip().endswith("0") for x in rows), "section 6: the eight windows, each without a violation or a reader mismatch")

print("all checks passed" if not failures else f"{len(failures)} FAILED:\n  " + "\n  ".join(failures))
sys.exit(1 if failures else 0)
