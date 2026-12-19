#!/usr/bin/env python3
"""A k = 3 window as files, for the tests and the dry run of results/20261214-k3-feasibility: what pi05/replay_run.py
writes for --co-run select at the split 2,8,8 with --plan 2,1,1, made from a real window of the k = 8 budget sweep
(the template: results/20261214-budget-sweep/sweep-SEL-2-D168 — its summary, the headers of its CSVs, its log's
lines) with the parts that depend on the split, k and the plan rewritten. The figures are what the board measured for
a kind of period where it did (k3.REFERENCE) and the frozen model's predictions elsewhere; the per-period jitter and
the queuing of a period over the budget are invented. Not measurements.

    write(folder, plan_file, period_ms=185, refreshes=100, lead_in=8, locked=True, foreign=0, change=None, fault=None)
        -> the folder. One timed replay of `refreshes` refreshes = 3 x refreshes counted periods.
        change  {dotted key: value} in the summary (tests/m3_fixture.py's set_path)
        fault   what to break, for a check's test: "composition" (from the second refresh on the plan cycle is shifted
                 by one period: a period takes the next entry's sub-blocks), "work" (every pg1 period's cycle 10 ms
                 over its reference), "quota" (a period's vlm_tpcs column lies), "witness" (a graph of the 3-TPC side
                 ran outside its SMs), "k" (the first refresh spans 4 periods)
    k3_fixture.py <folder> <plan file> [period] [refreshes] [lead-in]     from the command line

    log      the lines the driver and the checks read in a window's log (the lock's lines come from the caller:
             tests/m3_fixture.py lock / restore)
"""
import copy
import csv
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k3  # noqa: E402
sys.path.insert(0, str(HERE if (HERE / "m3_fixture.py").exists() else HERE.parent.parent / "tests"))
import m3_fixture  # noqa: E402  (the frozen copy carries it, as the budget sweep's did; the live tree keeps it in tests/)

m3 = k3.m3
_HERE = pathlib.Path(__file__).resolve().parent
TEMPLATE = next(base / "20261214-budget-sweep" / "sweep-SEL-2-D168" for base in (_HERE.parent, _HERE.parent.parent)
                if (base / "20261214-budget-sweep" / "sweep-SEL-2-D168" / "summary_replay.json").exists())   # the batch folder's results/, or the frozen copy's (code/ -> results/)
FIGURES = {   # (a period's sub-blocks, its VLM TPCs): the Expert job, the VLM span, the cycle by events — ms
    ("siglip+pg0", 2): (172.67, 169.76, 172.68),     # lv-fixed-P185, n = 500
    ("siglip+pg0", 3): (183.20, 117.70, 183.20),     # never measured: the frozen prediction of M1a-abs
    ("pg1", 3): (183.895, 156.815, 183.895),         # V6_L8_q3, n = 30
    ("pg2", 3): (184.20, 157.00, 184.20),            # never measured: a little apart from pg1 on purpose
}
WALL = 0.67      # the host's notice after the period's last event
OBS = 0.49       # t_publish - t_vlm_done
NOTICE = 0.67


def jitter(i, spread):
    """A small deterministic variation in [-spread, spread]."""
    return spread * (2.0 * ((i * 1103515245 + 12345) % 1000) / 999.0 - 1.0)


def period_rows(plan, period_ms, count, first, refresh_at, fault=None):
    """One row a period, as the replay tool writes them under a plan, for the periods whose index (the counted one for
    the counted periods, the lead-in's own for the lead-in) runs from `first`: as the tool, the plan is indexed by the
    period's counted index, so the first counted period is a refresh's first. The queuing is modelled: a period over
    the budget delays the next one's launch by what it overran."""
    quota = {e["block"]: e["vlm_tpcs"] for e in plan}
    rows, late = [], 0.0
    for i in range(count):
        index = first + i
        names = k3.CYCLE[(index + (1 if fault == "composition" and refresh_at(index) != "" and index >= 3 else 0)) % 3]
        kind = "+".join(names)                 # fault "composition": from the second refresh on the plan cycle is shifted by one period
        q = quota[names[0]]
        expert, vlm_span, cycle = FIGURES[kind, q]
        if fault == "work" and kind == "pg1":
            cycle += 10.0
        expert += jitter(i, 0.25)
        vlm_span += jitter(i + 7, 0.3)
        cycle = max(cycle + jitter(i + 3, 0.2), expert, 0.0)
        wake = late
        response, wall = wake + cycle, wake + cycle + WALL + jitter(i + 11, 0.05)
        late = max(0.0, response + NOTICE - period_ms)
        q_text = 2 if (fault == "quota" and refresh_at(index) != "" and index == 2 and q == 3) else q
        rows.append({"period": index, "release_ms": index * period_ms,
                     "wake_late_ms": wake, "expert_ms": expert, "expert_response_ms": wake + expert,
                     "vlm_start_ms": 0.3 + jitter(i + 5, 0.2), "vlm_ms": vlm_span - 0.7, "vlm_span_ms": vlm_span,
                     "period_response_ms": response, "period_response_wall_ms": wall,
                     "on_time": wall <= period_ms, "on_time_events": response <= period_ms, "expert_on_time": wake + expert <= period_ms,
                     "expert_step_end_ms": "", "blocks": kind, "layers": sum(k3.LAYERS[b] for b in names), "block": names[-1],
                     "n_blocks": len(names), "returns": 0, "restricted": "1" * len(names), "refresh": refresh_at(index),
                     "reader_version": 1 - (index // 3) % 2 if refresh_at(index) != "" else 0,
                     "build_version": (index // 3) % 2 if refresh_at(index) != "" else 1, "xt_ok": True,
                     "execution": "co-run", "vlm_tpcs": q_text, "expert_tpcs": 8 - q_text})
    return rows


def refresh_rows(periods, period_ms, fault=None):
    out = []
    for r in sorted({int(p["refresh"]) for p in periods if p["refresh"] != ""}):
        mine = [p for p in periods if p["refresh"] == r]
        first, last = mine[0], mine[-1]
        t_vlm_done = (last["release_ms"] - first["release_ms"]) + last["wake_late_ms"] + last["vlm_span_ms"]
        k = 4 if fault == "k" and r == 0 else 3
        out.append({"refresh": r, "release_period": r * 3, "ready_period": r * 3 + 2, "k": k,
                    "ready_wall_ms": (last["release_ms"] - first["release_ms"]) + last["period_response_wall_ms"],
                    "ready_ms": (last["release_ms"] - first["release_ms"]) + last["period_response_ms"],
                    "busy_ms": sum(p["period_response_ms"] - p["wake_late_ms"] for p in mine),
                    "periods_late": sum(not p["on_time"] for p in mine), "layers": 18, "discarded_layers": 0,
                    "expert_jobs": 3, "denoise_steps": 30, "build_version": last["build_version"], "input": "A",
                    "t_vlm_done_ms": t_vlm_done, "t_publish_ms": t_vlm_done + OBS, "publish_obs_ms": OBS,
                    "t_consume_ms": max(period_ms - last["vlm_span_ms"] - OBS, 0.0), "gate_wait_ms": 0.01,
                    "timeout": (last["release_ms"] - first["release_ms"]) + last["period_response_wall_ms"] > 3 * period_ms,
                    "restarted": 0})
    return out


def write_csv(path, rows, header):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def side(names, q, fault=None):
    """A quota's witness as the tool records it: the SMs each graph ran on."""
    vlm_sms, expert_sms = list(range(2 * q)), list(range(2 * q, 2 * m3.BOARD["tpcs"]))
    sms = {"expert": expert_sms, **{b: list(vlm_sms) for b in names}}
    wrong = {}
    if fault == "witness":
        wrong[names[-1]] = "ran on SM " + str(expert_sms[0])        # a masked graph outside its side
        sms[names[-1]] = vlm_sms + [expert_sms[0]]
    one = {"names": names, "sms": sms, "vlm_sms": vlm_sms, "expert_sms": expert_sms, "wrong": wrong,
           "expert_done_ms": 176.0 + 2.0 * q,                      # the proof period's marks: invented, not read by a check
           "vlm_block_end_ms": [round(70.0 * (i + 1) / q, 1) for i in range(len(names))]}
    return {**one, "versions": {"1": {**one, "wrong": dict(wrong)}}}


def log_lines(plan_file, period_ms, periods, lead_in, refreshes, plan, sides):
    quota = {e["block"]: e["vlm_tpcs"] for e in plan}
    text = ["loaded; token layout contract: 561 positions computed, 561 live; prompt 49 tokens",
            "lifecycle: 2 versions, inputs A only, restart False; the init proof, versions and graphs bitwise: input A ok",
            "graphs captured; sub-blocks " + str(k3.BLOCKS) + "; Expert job 10 step(s); prefix 561 positions in the VLM's graphs, "
            "561 in the Expert's; a refresh released every 3 period(s)",
            "co-run select, the plan " + str(plan_file) + ": " + "; ".join(
                f"{b} co-run {quota[b]}/{8 - quota[b]}" for b in k3.BLOCKS) + "; the Expert job as one graph of 10 steps under each side of the plan"]
    for q, one in sides.items():
        text.append(f"  witness of the {q} side ({'+'.join(one['names'])}), by events: Expert job {one['expert_done_ms']:.1f} ms, "
                    f"sub-blocks ended {[round(x, 1) for x in one['vlm_block_end_ms']]}; expert SMs {one['expert_sms']}, "
                    + ", ".join(f"{b} SMs {one['sms'][b]}" for b in one["names"]))
    text.append(f"  P = {period_ms:g} ms: {periods} periods after a lead-in of {lead_in}, {refreshes} refreshes, 60 s")
    return text


def write(folder, plan_file, period_ms=185, refreshes=100, lead_in=8, locked=True, foreign=0, change=None, fault=None,
          template=TEMPLATE, log=True):
    folder, plan_file = pathlib.Path(folder), pathlib.Path(plan_file)
    folder.mkdir(parents=True, exist_ok=True)
    plan = m3.plan_of(plan_file)
    quota = {e["block"]: e["vlm_tpcs"] for e in plan}
    doc = json.load(open(template / "summary_replay.json"))
    headers = {name: next(csv.reader(open(template / f"{name}_P168.csv"))) for name in ("periods", "leadin", "refreshes")}
    counted = refreshes * 3

    def refresh_at(i):                      # the refresh a counted period (counted index i) builds
        return i // 3
    lead = period_rows(plan, period_ms, lead_in, -lead_in, lambda i: "", fault)
    rows = period_rows(plan, period_ms, counted, 0, refresh_at, fault)
    refresh = refresh_rows(rows, period_ms, fault)

    env = doc["environment"]
    env.update({"plan": k3.PERIODS, "k": 3, "arrive_periods": 3, "periods_per_refresh": 3, "block_layers": k3.SPLIT,
                "refreshes": refreshes, "lead_in_periods": lead_in, "layers_in_split": 18, "blocks_per_period": 0})
    sides = {str(q): side([b for b in k3.BLOCKS if quota[b] == q], q, fault) for q in sorted(set(quota.values()))}
    env["co_run"].update({"plan": plan, "quotas": sorted(set(quota.values())), "plan_file": str(plan_file),
                          "proof": {"sides": sides, "wrong": {b: w for s in sides.values() for b, w in s["wrong"].items()}}})
    doc["blocks"] = list(k3.BLOCKS)
    doc["fixture"] = f"k3_fixture.py from {template.name}: not a measurement"
    runs = {}
    for key, old in doc["runs"].items():
        run = copy.deepcopy(old)
        def dist(v):
            return {"n": refreshes, "min": float(v), "median": float(v), "p99": float(v), "p999": float(v), "max": float(v)}
        histogram = {}
        for x in refresh:
            histogram[str(x["k"])] = histogram.get(str(x["k"]), 0) + 1
        run.update({"period_ms": float(period_ms), "periods": counted, "refreshes": refreshes, "k": dist(3),
                    "k_histogram": histogram,
                    "layers_completed": 18 * refreshes,
                    "work_per_refresh": {"layers": dist(18), "expert_jobs": dist(3), "denoise_steps": dist(30), "discarded_layers": 0},
                    "blocks_per_period_histogram": {"2": refreshes, "1": 2 * refreshes},
                    "layers_per_period_histogram": {"2": refreshes, "8": 2 * refreshes},
                    "restricted_histogram": {"11": refreshes, "1": 2 * refreshes},
                    "lifecycle": {**run["lifecycle"], "readers_checked": counted, "publishes": refreshes,
                                  "build_version_histogram": {"0": (refreshes + 1) // 2, "1": refreshes // 2}}})
        run.pop("by_block", None)
        runs[f"P={period_ms:g}"] = run          # the tool's key
    doc["runs"] = runs
    for dotted, value in (change or {}).items():
        m3_fixture.set_path(doc, dotted, value)
    (folder / "summary_replay.json").write_text(json.dumps(doc, indent=1) + "\n")
    write_csv(folder / f"periods_P{period_ms:g}.csv", rows, headers["periods"])
    write_csv(folder / f"leadin_P{period_ms:g}.csv", lead, headers["leadin"])
    write_csv(folder / f"refreshes_P{period_ms:g}.csv", refresh, headers["refreshes"])
    lines = log_lines(plan_file, period_ms, counted, lead_in, refreshes, plan, sides)
    if log:
        text = "\n".join((m3_fixture.lock_lines(locked) if locked else []) + lines + (m3_fixture.restore_lines() if locked else []))
        folder.with_name(folder.name + ".log").write_text("# command: (the fixture's)\n" + text + "\n")
        samples = "".join(f"21:00:{30 * i % 60:02d} 1300500000 cpu 55000 gpu 48000 tj 54000 cpukhz=2201600/2201600/2201600 emc=3199000000\n"
                          for i in range(1 + int(counted * period_ms / 30000))) if locked else ""
        folder.with_name(folder.name + ".clock").write_text(samples)
        folder.with_name(folder.name + ".foreign").write_text("".join("21:00:00 someone 40 % something\n" for _ in range(foreign)))
    return lines


if __name__ == "__main__":
    a = sys.argv[1:]
    lines = write(a[0], a[1], float(a[2]) if len(a) > 2 else 185, int(a[3]) if len(a) > 3 else 100, int(a[4]) if len(a) > 4 else 8,
                  log=False)
    print("\n".join(lines))
