#!/usr/bin/env python3
"""A logic test of pi05/replay_run.py without torch or a board: the replay loop, the summary, the CSV files and the
printed report run on a virtual clock and a fake GPU — the serial baseline, a plan of several sub-blocks a period,
and the co-run modes (what the marks, the returns and the restricted pattern must say).
Usage: test_replay_run.py <path to replay_run.py>"""
import ast
import csv
import json
import pathlib
import statistics
import sys
import tempfile
import types
from collections import Counter

source = open(sys.argv[1]).read()
tree = ast.parse(source)
KEEP = {"distribution", "slack", "timed_replay", "summarize", "replay_budget", "report", "chain_order"}
CONSTANTS = ("PERIOD_MARKS", "REFRESH_MARKS", "MAIN_MARK", "CO_RUN", "LC_PERIOD_KEYS", "LC_REFRESH_MARKS",
             "LC_REFRESH_KEYS")
parts = [ast.get_source_segment(source, n) for n in tree.body
         if (isinstance(n, ast.FunctionDef) and n.name in KEEP)
         or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in CONSTANTS for t in n.targets))]


class FakeTensor:
    def __init__(self, values, dtype=None):
        self.v = sorted(float(x) for x in values)


def quantile(data, q):
    v = data.v
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


torch = types.SimpleNamespace(tensor=FakeTensor, quantile=quantile, float64="f64")
now, sleeps = [0], [0]


def sleep(seconds):  # the first sleep of the clock wakes 15 ms late, the others 80 us
    sleeps[0] += 1
    now[0] += int(seconds * 1e9) + (15_000_000 if sleeps[0] == 1 else 80_000)


clock = types.SimpleNamespace(perf_counter_ns=lambda: now[0], perf_counter=lambda: now[0] / 1e9, sleep=sleep)
ns = {"time": clock, "Counter": Counter, "torch": torch, "csv": csv, "json": json, "statistics": statistics}
exec("\n\n".join(parts), ns)
MAIN = ns["MAIN_MARK"]

main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
assigned = {t.id for n in ast.walk(main) for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)}
called = {n.func.id for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
assert not called & assigned, f"main() calls a name it assigns later: {sorted(called & assigned)}"
replay_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Replay")
methods = [n.name for n in replay_class.body if isinstance(n, ast.FunctionDef)]
assert "period" in methods and "_co_run" in methods and "def period(self, names, force_fixed=False):" in source, \
    "Replay.period(self, names, force_fixed=False) and its _co_run"


class Event:
    def __init__(self, t):
        self.t = t

    def elapsed_time(self, other):
        return (other.t - self.t) / 1e6


BLOCK = {"siglip": 39.8, "pg0": 29.0, "pg1": 19.3, "pg2": 28.9, "pg3": 19.3, "pg4": 29.2, "pg5": 19.6, "pg6": 29.4}
LAYERS = {"siglip": 0, "pg0": 3, "pg1": 2, "pg2": 3, "pg3": 2, "pg4": 3, "pg5": 2, "pg6": 3}


class FakeReplay:
    """Replay.period on a virtual GPU. serial: the sub-blocks follow the Expert job. Otherwise the Expert job and
    the sub-blocks run side by side from the period's start, the first sub-block `skew_ms` after it; `factor`
    slows a sub-block, as a partition does. return: a sub-block launched after the Expert's completion is not
    limited, and is one return. With a `lifecycle` dict the replay is a versioned one: the period's job belongs to
    the published version and the sub-blocks to the building one; the host observes the build's last event ~3 us
    after it, before the join; the reader's x_t always matches its version's reference (`gate_waits`: what each
    acquire_build_version reports as its wait)."""

    def __init__(self, expert_ms=137.8, notify_ms=0.05, mode="serial", factor=1.0, skew_ms=0.2,
                 lifecycle=None, gate_waits=()):
        self.blocks, self.expert_ms, self.notify_ms = list(BLOCK), expert_ms, notify_ms
        self.mode, self.factor, self.skew_ms = mode, factor, skew_ms
        self.layers = dict(LAYERS)
        self.steps = 10  # denoise steps of the Expert job a period: the refresh rows' denoise_steps
        self.lifecycle = lifecycle
        self.gate_waits = list(gate_waits)
        if lifecycle is not None:
            lifecycle.setdefault("published", 0)
            lifecycle.setdefault("building", None)
            lifecycle.setdefault("free", [1])
            lifecycle.setdefault("inputs", False)
            lifecycle.setdefault("version_input", {0: "A", 1: "A"})
            lifecycle.setdefault("observations", {"A": "obsA", "B": "obsB"})
            lifecycle.setdefault("reader_done", {})

    def acquire_build_version(self):
        lc = self.lifecycle
        for version in lc["free"]:
            lc["free"].remove(version)
            lc["building"] = version
            return version, self.gate_waits.pop(0) if self.gate_waits else 0.0
        raise AssertionError("the version pool ran dry")

    def set_version_input(self, version, observation, name):
        self.lifecycle["version_input"][version] = name

    def publish(self, version):
        lc = self.lifecycle
        previous = lc["published"]
        lc["published"], lc["building"] = version, None
        lc["free"].append(previous)

    def discard_build(self):
        lc = self.lifecycle
        if lc["building"] is not None:
            lc["free"].append(lc["building"])
            lc["building"] = None

    def period(self, names, force_fixed=False):
        launch = now[0]
        start = Event(launch + 30_000)
        expert_done = Event(start.t + int(self.expert_ms * 1e6))
        marks, returns, restricted = [], 0, ""
        previous = expert_done if self.mode == "serial" else Event(start.t + int(self.skew_ms * 1e6))
        for name in names:
            began = Event(previous.t)
            done = Event(began.t + int(BLOCK[name] * self.factor * 1e6))
            marks.append((name, began, done))
            if self.mode != "serial":
                limit = self.mode in ("fixed", "return") and (self.mode == "fixed" or began.t < expert_done.t)
                restricted += "1" if limit else "0"
                returns += self.mode == "return" and not force_fixed and not limit
            previous = done
        vlm_done = None if self.mode == "serial" else Event(previous.t)
        end = Event(max(expert_done.t, previous.t))
        now[0] = end.t + int(self.notify_ms * 1e6)  # the synchronize returns later: the host's completion notification
        out = {"launch": launch, "done": now[0], "start": start, "expert_done": expert_done, "end": end, "marks": marks,
               "step_ends": [], "vlm_done": vlm_done, "returns": returns, "restricted": restricted,
               "layers": sum(self.layers[n] for n in names)}
        if self.lifecycle is not None:
            out.update(reader_version=self.lifecycle["published"], build_version=self.lifecycle["building"],
                       publish_ns=marks[-1][2].t + 3_000 if marks else None, xt_ok=True)
        return out


def args(**over):
    base = dict(refreshes=3, lead_in=8, warmup=1, blocks_per_period=1, expect_expert_ms=None, out=pathlib.Path(folder),
                lifecycle=False, versions=2, alternating_inputs=False, refresh_restart=False)
    return types.SimpleNamespace(**{**base, **over})


def check(condition, message):
    print(("  ok   " if condition else "  FAIL ") + message)
    if not condition:
        sys.exit(1)


with tempfile.TemporaryDirectory() as folder:
    # ---- the serial baseline, one sub-block a period: what the 2026-12-10 evening windows ran
    summary = {"P=180": ns["replay_budget"](FakeReplay(), args(), 180, 8, [1])}
    entry = summary["P=180"]
    check(entry["periods"] == 24 and entry["refreshes"] == 3, "24 counted periods, 3 refreshes")
    check([r["layers"] for r in entry["refresh_rows"]] == [18, 18, 18]
          and [r["expert_jobs"] for r in entry["refresh_rows"]] == [8, 8, 8]
          and [r["denoise_steps"] for r in entry["refresh_rows"]] == [80, 80, 80]
          and entry["work_per_refresh"]["layers"]["median"] == 18.0 and entry["work_per_refresh"]["discarded_layers"] == 0,
          "each refresh's record carries the work it ran: 18 layers, 8 Expert jobs, 80 denoise steps")
    check(entry["lead_in_periods"] == 8 and entry["lead_in_figures"]["wake_late_ms"]["max"] > 14, "the first sleep's lateness lies in the lead-in")
    check(entry["period_violations"] == 0 and entry["k_histogram"] == {8: 3}, "no violation in the counted periods, k = 8")
    check(abs(entry["ready_ms"]["median"] - (7 * 180 + 137.8 + 29.4 + 0.08)) < 0.01, f"ready = 7P + the last cycle: {entry['ready_ms']['median']:.2f}")
    check(abs(entry["no_violation_bound"]["violations_above_per_period_95"] - 3 / 24) < 1e-12, "the zero-violation bound is 3 / n")
    check(entry["main_mark"] == "period_response_wall_ms" and entry["event_violations"] == 0, "the main mark is the host-clock one; no violation by events either")
    high = entry["period_response_wall_ms"]
    check(abs(entry["slack_p99_ms"] - (180 - high["p99"])) < 1e-9 and entry["slack_min_ms"] == 180 - high["max"]
          and entry["notification_after_events_ms"]["median"] > 0.04, "the slack is P less the main mark; the notification follows the events")
    check(len(entry["by_block"]) == 8 and all(b["n"] == 3 and b["violations"] == 0 for b in entry["by_block"].values())
          and entry["by_block"]["siglip"]["period_response_wall_ms"]["median"] > entry["by_block"]["pg1"]["period_response_wall_ms"]["median"],
          "the main mark per period composition: SigLIP's periods the longest")
    # by events the refresh is ready at the cycle's end; by the host's clock 30 us of launch and the notification come on top
    check(abs(entry["ready_wall_ms"]["median"] - (entry["ready_ms"]["median"] + 0.08)) < 0.006, "refresh ready by the host's clock = by events + the launch and the notification")
    check(entry["returns"] == 0 and entry["vlm_start_ms"] is None and entry["vlm_span_ms"] is None
          and entry["layers_completed"] == 54 and entry["layers_per_period_histogram"] == {"0": 3, "2": 9, "3": 12},
          "serial: no returns, no VLM-side marks, the layers completed per period counted (3 refreshes x 18 layers)")
    with open(pathlib.Path(folder) / "periods_P180.csv") as f:
        periods = list(csv.DictReader(f))
    check([float(r["release_ms"]) for r in periods] == [j * 180 for j in range(len(periods))]
          and all(float(r["wake_late_ms"]) >= 0 for r in periods) and periods[0]["on_time"] == "True"
          and periods[0]["expert_step_end_ms"] == "" and "on_time_events" in periods[0],
          "release_ms = index * P exactly and no launch before it; the flags and the (here empty) step marks are written")
    check(all(r["blocks"] == r["block"] and r["returns"] == "0" and r["restricted"] == "" and r["vlm_start_ms"] == "" for r in periods)
          and periods[0]["layers"] == "0" and periods[1]["layers"] == "3",
          "the new columns in the serial rows: blocks = block, layers, no returns, nothing restricted, no VLM-side marks")
    with open(pathlib.Path(folder) / "leadin_P180.csv") as f:
        leadin = list(csv.DictReader(f))
    check([float(r["release_ms"]) for r in leadin] == [j * 180 for j in range(8)], "the lead-in's release points advance by P from their own first")
    ns["report"](pathlib.Path(folder), {"host": "fake"}, list(BLOCK), summary)
    written = {p.name: sum(1 for _ in csv.DictReader(open(p))) for p in pathlib.Path(folder).glob("*.csv")}
    check(written == {"periods_P180.csv": 24, "leadin_P180.csv": 8, "refreshes_P180.csv": 3}, f"the CSV files: {written}")
    saved = json.load(open(pathlib.Path(folder) / "summary_replay.json"))
    check(saved["runs"]["P=180"]["periods"] == 24 and "period_rows" not in saved["runs"]["P=180"] and saved["blocks"] == list(BLOCK),
          "summary_replay.json has the figures without the rows")

    # ---- two sub-blocks a period at 180 ms: too much for the budget
    tight = ns["replay_budget"](FakeReplay(), args(refreshes=2, lead_in=3, blocks_per_period=2), 180, 4, [2])
    check(tight["period_violations"] == 8 and tight["longest_consecutive_violations"] == 8 and "no_violation_bound" not in tight
          and tight["periods_with_two_or_more_blocks"] == 8,
          "two blocks a period at 180 ms: every counted period late, no bound; the multi-block periods counted")

    # ---- a late completion notification is a violation of the main mark
    notified = ns["replay_budget"](FakeReplay(expert_ms=120, notify_ms=70), args(refreshes=2, lead_in=0), 180, 8, [1])
    # the first period: 120 + 39.8 = 159.8 ms by events, inside P; the host hears of it 70 ms later: 229.8 > P.
    # The periods after it start late and are late by both marks. (No lead-in here: it would absorb the first period.)
    first = notified["period_rows"][0]
    check(first["on_time_events"] and not first["on_time"] and notified["period_violations"] == notified["periods"] == 16
          and notified["event_violations"] == 15, "a late completion notification is a violation of the main mark; the periods after it are late by both marks")

    # ---- a plan: SigLIP+pg0, then one sub-block a period -> k = 7, the first period two sub-blocks
    planned = ns["replay_budget"](FakeReplay(expert_ms=100), args(), 180, 7, [2, 1, 1, 1, 1, 1, 1])
    rows = planned["period_rows"]
    check(planned["k_histogram"] == {7: 3} and planned["periods"] == 21 and [r["blocks"] for r in rows[:3]] == ["siglip+pg0", "pg1", "pg2"]
          and rows[0]["layers"] == 3 and rows[0]["n_blocks"] == 2 and rows[0]["block"] == "pg0",
          "the plan's periods in chain order: the first takes SigLIP and the 3-layer block, k = 7")
    check(planned["period_violations"] == 0 and len(planned["by_block"]) == 7 and "siglip+pg0" in planned["by_block"]
          and list(planned["by_block"]) == ["siglip+pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6"],
          "the summary per composition, in chain order")

    # ---- co-run, fixed partition: the Expert job at 175 ms beside the period's sub-block, the period ends with the later one
    fixed = ns["replay_budget"](FakeReplay(expert_ms=175.2, mode="fixed", factor=2.88), args(), 180, 8, [1])
    row = fixed["period_rows"][0]
    check(abs(row["period_response_wall_ms"] - (0.08 + 0.03 + 175.2 + 0.05)) < 1e-6 and row["on_time"]
          and abs(row["vlm_start_ms"] - 0.2) < 1e-9 and abs(row["vlm_span_ms"] - 0.2 - 39.8 * 2.88) < 1e-6,
          f"fixed 2 / 6: the period ends with the Expert job ({row['period_response_wall_ms']:.2f} ms); vlm_start and vlm_span by events")
    check(all(r["restricted"] == "1" and r["returns"] == 0 for r in fixed["period_rows"]) and fixed["returns"] == 0
          and fixed["restricted_histogram"] == {"1": 24} and fixed["periods_with_a_return"] == 0,
          "fixed: every sub-block restricted, no return")
    check(fixed["period_violations"] == 0 and abs(fixed["ready_wall_ms"]["median"] - (7 * 180 + 0.08 + 0.03 + 175.2 + 0.05)) < 1e-6,
          "fixed: refresh ready = 7 P + the Expert job's period (wake, launch, job, notification)")

    # ---- co-run, dual: the sub-block on all TPCs
    dual = ns["replay_budget"](FakeReplay(expert_ms=150.0, mode="dual"), args(), 180, 8, [1])
    check(all(r["restricted"] == "0" for r in dual["period_rows"]) and dual["restricted_histogram"] == {"0": 24}
          and dual["period_violations"] == 0, "dual: nothing restricted (no pattern is counted), no violation")

    # ---- co-run, return: a sub-block launched after the Expert completed runs on all TPCs and is a return
    returned = ns["replay_budget"](FakeReplay(expert_ms=50, mode="return", factor=1.0), args(), 180, 6, [3, 1, 1, 1, 1, 1])
    # period 1: SigLIP 0.2-40.0 (the Expert still running: limited), pg0 40.0-69.0 (limited), pg1 69.0-88.3 (after 50: all TPCs)
    first = returned["period_rows"][0]
    check(first["restricted"] == "110" and first["returns"] == 1 and returned["returns"] == 3 and returned["periods_with_a_return"] == 3
          and returned["restricted_histogram"] == {"110": 3, "1": 15},
          "return: the sub-block after the Expert's completion runs on all TPCs; one return a refresh, counted")
    ns["report"](pathlib.Path(folder), {"co_run": {"mode": "return"}}, list(BLOCK), {"P=180": returned, "P=185": fixed})
    check(ns["chain_order"]("pg0") < ns["chain_order"]("pg1") < ns["chain_order"]("pg10") < ns["chain_order"]("siglip+pg0")
          or ns["chain_order"]("siglip+pg0") < ns["chain_order"]("pg1"), "chain_order sorts by block number")
    # ---- the state of the board before the clock starts: the warm-up's Expert job, and the range it must lie in
    quiet = ns["replay_budget"](FakeReplay(), args(), 180, 8, [1])
    check(quiet["warm_up"] == {"expert_ms": {"median": 137.8, "max": 137.8}}, "the warm-up's Expert job is in the entry")
    inside = ns["replay_budget"](FakeReplay(), args(expect_expert_ms=[130, 145]), 180, 8, [1])
    outside = None
    try:
        ns["replay_budget"](FakeReplay(), args(expect_expert_ms=[160, 185]), 180, 8, [1])
    except SystemExit as stopped:
        outside = str(stopped)
    check(inside["periods"] == 24 and outside and "nothing was timed" in outside and not list(pathlib.Path(folder).glob("periods_P*.csv"))[-1].name.endswith("x"),
          "a replay whose Expert job is outside the expected range stops before the clock starts")
    # ---- the life cycle (--lifecycle): versions that publish and swap, the §7.2 ready decomposition, the gate,
    # the alternating inputs and the restart; everything above keeps running without the flag, byte for byte
    life = {"inputs": False}
    versioned = ns["replay_budget"](FakeReplay(lifecycle=life), args(lifecycle=True), 180, 8, [1])
    check(versioned["periods"] == 24 and versioned["refreshes"] == 3 and versioned["period_violations"] == 0
          and versioned["k_histogram"] == {8: 3},
          "lifecycle, clean: the schedule is untouched — same periods, refreshes, k, no violation")
    check([r["build_version"] for r in versioned["refresh_rows"]] == [1, 0, 1]
          and [r["reader_version"] for r in versioned["period_rows"][:8]] == [0] * 8
          and [r["reader_version"] for r in versioned["period_rows"][8:16]] == [1] * 8,
          "the readers bind to the published version and the builds ping-pong 1, 0, 1")
    first = versioned["refresh_rows"][0]
    check(first["gate_wait_ms"] == 0.0 and first["restarted"] == 0 and first["timeout"] is False
          and first["input"] == "A" and first["t_consume_ms"] != "" and versioned["refresh_rows"][2]["t_consume_ms"] == "",
          "the first refresh's record: no gate wait, no restart, no timeout, input A; t_consume filled except the last "
          "refresh's (the replay ends before a reader consumes it)")
    check(first["t_publish_ms"] < first["ready_wall_ms"]
          and abs(first["t_publish_ms"] - first["t_vlm_done_ms"] - first["publish_obs_ms"]) < 1e-9
          and first["publish_obs_ms"] > 0 and first["t_consume_ms"] > 0,
          "t_publish is stamped before the join's notification (§7.2's ready is t_publish - t_release; the record "
          "carries t_vlm_done, the observation delay and t_consume beside it)")
    with open(pathlib.Path(folder) / "refreshes_P180.csv") as f:
        refresh_csv = csv.DictReader(f)
        columns = refresh_csv.fieldnames
    check(all(name in columns for name in ("build_version", "input", "t_vlm_done_ms", "t_publish_ms", "publish_obs_ms",
                                           "t_consume_ms", "gate_wait_ms", "timeout", "restarted")),
          "the refreshes' CSV carries the §7.2 decomposition and the life cycle's counters")
    with open(pathlib.Path(folder) / "periods_P180.csv") as f:
        period_csv = csv.DictReader(f)
        check(all(name in period_csv.fieldnames for name in ("reader_version", "build_version", "xt_ok"))
              and all(r["xt_ok"] == "True" for r in period_csv),
              "the periods' CSV carries the version binding and the bitwise reader check")
    life_summary = versioned["lifecycle"]
    check(life_summary["publishes"] == 3 and life_summary["version_mismatches"] == 0
          and life_summary["readers_checked"] == 24 and life_summary["refresh_timeouts"] == 0
          and life_summary["refresh_restarts"] == 0 and life_summary["refresh_gate_wait_ms"]["max"] == 0.0
          and life_summary["no_mismatch_bound"]["readers"] == 24,
          "the summary's lifecycle block: three publishes, no mismatch (with its zero bound), no timeouts or waits")

    # a reader still holding the retired version at the refresh's start: the gate waits for its GPU event
    # (the warm-up's and the lead-in's scratch acquires come first, so their waits are 0)
    gated = ns["replay_budget"](FakeReplay(lifecycle={"inputs": False}, gate_waits=[0.0, 0.0, 0.5, 0.25]),
                                args(lifecycle=True), 180, 8, [1])
    check([r["gate_wait_ms"] for r in gated["refresh_rows"]] == [0.5, 0.25, 0.0]
          and gated["lifecycle"]["refresh_gate_wait_ms"]["max"] == 0.5,
          "the gate's wait lands in the refresh's record (§5.1: a version is reused only behind its readers' events)")

    # alternating inputs: the refreshes take A, B, A, each build behind its own snapshot
    alternating = ns["replay_budget"](FakeReplay(lifecycle={"inputs": True}), args(lifecycle=True), 180, 8, [1])
    check([r["input"] for r in alternating["refresh_rows"]] == ["A", "B", "A"]
          and alternating["lifecycle"]["input_histogram"] == {"A": 2, "B": 1},
          "--alternating-inputs: the refreshes alternate A, B, A and the summary counts the inputs")

    # a refresh over its wall deadline: with --refresh-restart the late build is discarded once and rebuilt
    # (the readers keep the published version); without it the same refresh publishes late, counted as a timeout
    overdue = FakeReplay(factor=3.0, lifecycle={"inputs": False})
    restarted = ns["replay_budget"](overdue, args(lifecycle=True, refresh_restart=True), 180, 8, [1])
    check(restarted["refresh_rows"][0]["restarted"] == 1 and restarted["refresh_rows"][0]["timeout"]
          and restarted["refresh_rows"][0]["k"] == 16,
          "--refresh-restart: the refresh past release + k*P is discarded once and rebuilt (k doubles)")
    check(all(r["restarted"] == 1 for r in restarted["refresh_rows"]) and restarted["lifecycle"]["refresh_restarts"] == 3
          and restarted["lifecycle"]["publishes"] == 3 and restarted["period_violations"] > 0,
          "under a sustained overload every refresh restarts once and then publishes late: no livelock, the "
          "lateness stays counted (§7.2)")
    first_restart = restarted["refresh_rows"][0]
    check(first_restart["layers"] == 18 and first_restart["discarded_layers"] == 18 and first_restart["expert_jobs"] == 16
          and first_restart["denoise_steps"] == 160 and restarted["lifecycle"]["version_mismatches"] == 0,
          "a restarted refresh's record: the pass that completed (18 layers) apart from the discarded one (18), and the "
          "jobs and steps that actually ran (16 jobs, 160 steps)")
    published_late = ns["replay_budget"](FakeReplay(factor=3.0, lifecycle={"inputs": False}), args(lifecycle=True), 180, 8, [1])
    check(all(r["restarted"] == 0 and r["timeout"] for r in published_late["refresh_rows"])
          and published_late["lifecycle"]["refresh_timeouts"] == 3,
          "the default (§7.2): the same deadline misses publish late and are counted as timeouts, nothing dropped")
print("all checks passed")
