#!/usr/bin/env python3
"""The deliverable table of the 20261212-lifecycle batch: every window's §7.2 ready decomposition, the gate, the
timeouts and restarts, the bitwise reader checks — read from the windows' summary_replay.json and refreshes CSVs.
Exits 1 (still writing what it can) when a window is missing or a check the batch requires did not pass, so a
caller can tell an incomplete batch from a complete one.

Usage: lifecycle_table.py <batch folder> <out file>"""
import csv
import json
import pathlib
import statistics
import sys

batch = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
WINDOWS = [
    ("lv-serial-P180",      "serial baseline, k = 8, clean",          180, None,      (1418, 1438), False, False),
    ("lv-serial-P185",      "serial baseline, k = 8, clean",          185, None,      (1452, 1474), False, False),
    ("lv-fixed-P180",       "fixed 2/6 TPC, plan 2,1,1,1, k = 4, clean", 180, None,    (699, 709),   False, False),
    ("lv-fixed-P185",       "fixed 2/6 TPC, plan 2,1,1,1, k = 4, clean", 185, None,    (714, 725),   False, False),
    ("lv-alt-P185",         "serial, inputs A/B alternating, clean",  185, None,      None,         True,  False),
    ("lv-fixed-mem-P180",   "fixed 2/6, under the mem load",          180, "mem",     None,         False, False),
    ("lv-restart-s2-P180",  "serial re-split k=6, mem2 (x2) load, restart", 180, "mem2",    None,         False, True),
]
problems, rows, parts = [], [], []
for name, what, period, load, ready_range, alt, restart in WINDOWS:
    folder = batch / name
    summary_file = folder / "summary_replay.json"
    if not summary_file.exists() or not (batch / f"{name}.passed").exists():
        problems.append(f"{name}: no passed window (looked for {summary_file.name} and {name}.passed)")
        continue
    summary = json.load(open(summary_file))
    run = summary["runs"].get(f"P={period:g}")
    if run is None:
        problems.append(f"{name}: the summary has no P={period:g} run")
        continue
    life = run.get("lifecycle")
    if life is None:
        problems.append(f"{name}: the run has no lifecycle figures")
        continue
    if life["version_mismatches"]:
        problems.append(f"{name}: {life['version_mismatches']} bitwise reader-check mismatch(es)")
    if life["publishes"] != run["refreshes"]:
        problems.append(f"{name}: {life['publishes']} publishes for {run['refreshes']} refreshes")
    if not alt and "B" in life["input_histogram"]:
        problems.append(f"{name}: input B in a window that should not alternate ({life['input_histogram']})")
    if alt and "B" not in life["input_histogram"]:
        problems.append(f"{name}: the inputs did not alternate ({life['input_histogram']})")
    if ready_range:
        ready_median = run["ready_wall_ms"]["median"]
        if not ready_range[0] <= ready_median <= ready_range[1]:
            problems.append(f"{name}: ready median {ready_median:.2f} outside {list(ready_range)}")
    csv_file = folder / f"refreshes_P{period:g}.csv"
    if not csv_file.exists():
        problems.append(f"{name}: no {csv_file.name}")
        refresh_rows = []
    else:
        refresh_rows = list(csv.DictReader(open(csv_file)))
    timeouts = life["refresh_timeouts"]
    restarts = life["refresh_restarts"]
    if restart and (not load or restarts < 1):
        problems.append(f"{name}: the restart did not fire under the load (restarts {restarts}, load {load})")
    if not restart and restarts:
        problems.append(f"{name}: {restarts} restart(s) without --refresh-restart")
    versions = {r["build_version"] for r in refresh_rows}
    inputs = "".join(sorted({r["input"] for r in refresh_rows}))
    rows.append((name, what, run, life, versions, inputs))

head = (f"the life cycle validation of §5.1 — {batch.name}, seven windows of 2000 counted periods each\n"
        "ready = §7.2's t_publish - t_release (release -> the host's observation of the build's last sub-block "
        "event); k the periods one refresh spans; gate = the wait behind the readers' GPU events; mismatches = "
        "bitwise reader checks that failed (must be 0)\n")
table = (f"{'window':22s} {'what':40s} {'P':>4s} {'viol.':>5s} {'ready':>8s} {'t_pub':>8s} {'t_vlm':>8s} {'obs':>6s} "
         f"{'consume':>8s} {'gate max':>8s} {'k':>4s} {'ver':>5s} {'in':>3s} {'to':>3s} {'re':>3s} {'mm':>3s}\n")
for name, what, run, life, versions, inputs in rows:
    ready = run["ready_wall_ms"]["median"]
    publish = life["refresh_t_publish_ms"]["median"]
    t_vlm = life["refresh_t_vlm_done_ms"]["median"]
    obs = life["refresh_publish_obs_ms"]["median"]
    consume = life["refresh_t_consume_ms"]["median"]
    gate = life["refresh_gate_wait_ms"]["max"]
    k = ",".join(f"{key}: {count}" for key, count in sorted(life.get("k_histogram", {}).items())) or run["k_histogram"] and \
        ",".join(f"{key}: {count}" for key, count in sorted(run["k_histogram"].items()))
    table += (f"{name:22s} {what:40s} {run['period_ms']:>4.0f} {run['period_violations']:>5d} {ready:>8.2f} "
              f"{publish:>8.2f} {t_vlm:>8.2f} {obs:>6.3f} {consume:>8.3f} {gate:>8.3f} {k:>4s} "
              f"{'+'.join(sorted(versions)):>5s} {inputs:>3s} {life['refresh_timeouts']:>3d} "
              f"{life['refresh_restarts']:>3d} {life['version_mismatches']:>3d}\n")
equivalence = ("equivalence against the batches before the life cycle (results/20261210-replay-2budget, -corun): "
               "serial 1427.8 / 1462.9 ms, fixed 704.4 / 719.6 ms — the four clean windows' ready medians must sit "
               "in +-0.5 % or so of those (the ranges the driver's replay_check enforced)\n")
notes = ("notes: a reader binds at its launch and keeps its version for the whole 10-step job; the built version is "
         "published when its last sub-block's GPU event is observed (before the period's join, so the Expert job "
         "cannot hold the publish back); a version is rebuilt only behind the gate of its readers' events; "
         "lv-restart-s2-P180 runs under mem2, twice the interference batch's mem level, because the batch level "
         "crosses the k=6 wall deadline by only ~3 ms — too close to the board's variance to fire on demand; the "
         "restart policy's measured edge: one discard-and-rebuild per refresh doubles the refresh's period and the "
         "release backlog grows without bound (the later refreshes' ready times climb linearly) — the restart is a "
         "mechanism for transient overloads, a sustained overload belongs to the default publish-late policy "
         "(counted, published when done)\n")
text = head + "\n" + table + "\n" + equivalence + notes
if problems:
    text += "PROBLEMS:\n  " + "\n  ".join(problems) + "\n"
print(text, end="")
out.write_text(text)
if problems:
    sys.exit(1)
