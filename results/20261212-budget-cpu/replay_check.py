#!/usr/bin/env python3
"""What a replay of the 20261210-replay-corun and 20261211-replay-interf batches computed, checked from its own files:
the smoke of every configuration before the first window, and every window after it. Prints the key figures and
exits 1 when something is not what the batch measures.

Usage: replay_check.py <run folder> <refreshes> <steps marked: yes|no> <mode> <plan> [clean|interference [lo,hi] [latest VLM start]]
                          (plan e.g. 1 or 2,1,1,1; the kind of window and, under an interference, the Expert job's range)
The batch of 2026-12-12 (results/20261212-budget-cpu) added the eighth argument: the latest, in ms, the VLM side may
start after the period's start (p99) — 2.0 in a clean window and 5.0 under a load as before; a window whose CPU
clusters run slower names a wider one, since the launches are the host's work. The measured value is always printed.
Checked: the token layout and the prefix the graphs froze (561 in both), the Expert job of 10 steps, the split, the
plan and k, the co-run's quota and its witness (every masked graph on its quota's SMs in one co-run period), the
release points and the launch times, the plan in the periods' sub-blocks, what ran restricted, and the times of the
pieces against loose bounds (a block of the 968 layout takes 1.6 times its 561 time; a mask that does not take
effect would halve the Expert job's).
A window under a fixed interference (the sixth argument) names it in its summary, and its times are read against
the range the load gives (the seventh; the sub-blocks may take half as long again, the VLM side may start 5 ms
late): the load moves the Expert job and the periods on purpose, so a period near the range's top is no sign of a
foreign job there. What the load itself did is interf_check.py's, from its own folder."""
import csv
import json
import pathlib
import statistics
import sys

folder = pathlib.Path(sys.argv[1])
refreshes, marked, mode = int(sys.argv[2]), sys.argv[3] == "yes", sys.argv[4]
plan = [int(x) for x in sys.argv[5].split(",")]
kind = sys.argv[6] if len(sys.argv) > 6 else "clean"
loaded = kind == "interference"
summary = json.load(open(folder / "summary_replay.json"))
env = summary["environment"]
blocks = summary["blocks"]
# the sub-blocks of each period of one refresh, as the plan gives them (one entry a period until the split is used up)
cycle, at = [], 0
while at < len(blocks):
    take = plan[len(cycle) % len(plan)]
    cycle.append("+".join(blocks[at:at + take]))
    at += take
k = len(cycle)
expected = refreshes * k
problems, parts = [], []
# a sub-block's time alone (median), an upper bound per mode: serial on all TPCs; beside the Expert job on 2 TPCs
# (fixed, return: the pairing batch's numbers, a third on top); beside the Expert job on all TPCs (dual: loose)
UPPER = {"serial": {0: 50, 2: 25, 3: 38, 4: 50, 6: 72},
         "fixed": {0: 135, 2: 70, 3: 105, 4: 135, 6: 200}, "return": {0: 135, 2: 70, 3: 105, 4: 135, 6: 200},
         "dual": {0: 110, 2: 60, 3: 90, 4: 115, 6: 170}}
EXPERT = {"serial": (125, 150), "fixed": (155, 195), "return": (155, 195), "dual": (120, 200)}
LATE_START = float(sys.argv[8]) if len(sys.argv) > 8 else (5.0 if loaded else 2.0)
if loaded:   # under a load: the range the batch names for it, or a fifth below and two fifths above the clean one
    if len(sys.argv) > 7:
        EXPERT = {m: tuple(float(x) for x in sys.argv[7].split(",")) for m in EXPERT}
    else:
        EXPERT = {m: (0.8 * lo, 1.4 * hi) for m, (lo, hi) in EXPERT.items()}
    UPPER = {m: {layers: 1.5 * top for layers, top in bounds.items()} for m, bounds in UPPER.items()}


def want(condition, message):
    if not condition:
        problems.append(message)


for key in ("token_layout", "positions_computed", "positions_live", "prefix_positions", "expert_steps", "schedule_steps",
            "block_layers", "main_mark", "refreshes", "plan", "k", "co_run"):
    if key not in env:  # a summary of an older replay_run.py
        problems.append(f"the summary has no '{key}'")
if problems:
    print("  REPLAY CHECK FAILED: " + "; ".join(problems))
    sys.exit(1)
want(env["token_layout"] == "contract", f"token layout {env['token_layout']}")
want(env["positions_computed"] == 561 == env["positions_live"],
     f"{env['positions_computed']} positions computed, {env['positions_live']} live")
want(env["prefix_positions"] == {"expert": 561, "vlm": 561}, f"prefix {env['prefix_positions']}")
want(env["expert_steps"] == 10 == env["schedule_steps"], f"Expert job {env['expert_steps']} of {env['schedule_steps']} steps")
want(len(blocks) == len(env["block_layers"]) + 1, f"{len(blocks)} sub-blocks for the split {env['block_layers']}")
want(env["plan"] == plan and env["k"] == k, f"plan {env['plan']}, k {env['k']}: the batch's plan is {plan}, k {k}")
want(env["refreshes"] == refreshes, f"{env['refreshes']} refreshes, {refreshes} expected")
want(env["main_mark"] == "period_response_wall_ms", f"main mark {env['main_mark']}")
want(bool(env.get("interference")) == loaded, f"the summary names the interference {env.get('interference')!r}: the "
     f"window is read as {'a window under a load' if loaded else 'a clean window'}")
co = env["co_run"]
want((co["mode"] if co else "serial") == mode, f"co-run {co and co['mode']}: the batch's is {mode}")
proof_text = ""
if mode in ("fixed", "return"):
    proof = co["proof"]
    want(co["vlm_tpcs"] == 2 and co["expert_tpcs"] == 6, f"VLM {co['vlm_tpcs']} / Expert {co['expert_tpcs']} TPCs")
    want(not proof["wrong"], f"graphs outside their quota's SMs in the witness period: {proof['wrong']}")
    want(proof["sms"]["expert"] == list(range(4, 16)), f"the Expert's graph ran on SMs {proof['sms']['expert']}, not 4-15")
    outside = [name for name in blocks if proof["sms"][name] != [0, 1, 2, 3]]
    want(not outside, f"VLM graphs outside SMs 0-3: {[(name, proof['sms'][name]) for name in outside]}")
    proof_text = (f"; the witness period by events: Expert job {proof['expert_done_ms']:.1f} ms, the sub-blocks ended "
                  f"{[round(x) for x in proof['vlm_block_end_ms']]}")
want(len(blocks) == len(env["block_layers"]) + 1, f"{len(blocks)} sub-blocks for the split {env['block_layers']}")


def bound(composition):
    return sum(UPPER[mode][0 if name == "siglip" else env["block_layers"][int(name[2:])]] for name in composition.split("+"))


for path in sorted(folder.glob("periods_P*.csv")):
    period = float(path.stem.split("_P")[1])
    rows = list(csv.DictReader(open(path)))
    run = summary["runs"][f"P={period:g}"]
    want(len(rows) == expected == run["periods"], f"{path.name}: {len(rows)} counted periods, {expected} expected")
    want(abs(max(abs(float(r["release_ms"]) - i * period) for i, r in enumerate(rows))) < 1e-6,
         f"{path.name}: a release point is not at index * P")
    early = sum(float(r["wake_late_ms"]) < 0 for r in rows)
    want(early == 0, f"{path.name}: {early} launches before the planned release")
    steps = ""
    if marked:
        counts = {len(r["expert_step_end_ms"].split()) for r in rows}
        want(counts == {10}, f"{path.name}: Expert step marks per period {sorted(counts)}")
        if counts == {10}:
            steps = f"; the 10 steps' last mark at {statistics.median(float(r['expert_step_end_ms'].split()[-1]) for r in rows):.1f} ms"
    else:
        want(all(not r["expert_step_end_ms"] for r in rows), f"{path.name}: step marks in a timed replay")
    got = [r["blocks"] for r in rows]
    off = sum(g != cycle[i % k] for i, g in enumerate(got))
    want(off == 0, f"{path.name}: {off} of {len(rows)} periods do not follow the plan {plan} (first {got[:3]})")
    if mode == "fixed":
        want(all(set(r["restricted"]) == {"1"} for r in rows if r["blocks"]), f"{path.name}: a sub-block not restricted under the fixed partition")
    if mode == "dual":
        want(all(set(r["restricted"]) == {"0"} for r in rows if r["blocks"]), f"{path.name}: a sub-block restricted without a partition")
    start_text = ""
    if mode != "serial":
        starts = sorted(float(r["vlm_start_ms"]) for r in rows if r["blocks"])
        late_start = starts[int(0.99 * (len(starts) - 1))]
        start_text = f"; the VLM side started {statistics.median(starts):.2f} ms after the period's start at the median, {late_start:.2f} at p99"
        want(late_start < LATE_START,
             f"{path.name}: the VLM side started {late_start:.2f} ms after the period's start (p99)")
    jobs = sorted(float(r["expert_ms"]) for r in rows)
    expert = statistics.median(jobs)
    want(EXPERT[mode][0] < expert < EXPERT[mode][1], f"{path.name}: Expert job {expert:.1f} ms, outside {EXPERT[mode]}")
    # a foreign job on the GPU shows as periods with a far longer Expert job even when the median stays put: no clean
    # period comes near the range's upper end (the most seen untimed: 140 serial, 176 fixed, 177 dual)
    if not loaded:   # (under a load the periods move on purpose: a foreign job is looked for by the driver, in ps)
        top = EXPERT[mode][1] - 5
        want(jobs[-1] < top, f"{path.name}: {sum(job >= top for job in jobs)} period(s) with the Expert job at or above "
             f"{top} ms, the largest {jobs[-1]:.1f}: another job's load in the window")
    lead = list(csv.DictReader(open(path.with_name(path.name.replace("periods_", "leadin_")))))
    cold = max(float(r["expert_ms"]) for r in lead) if lead else float("nan")
    want(cold < EXPERT[mode][1] + (40 if loaded else 10),
         f"{path.name}: the Expert job took {cold:.1f} ms in the lead-in: the board was not the batch's while the window ran")
    alone, together = {}, {}
    for r in rows:
        if not r["blocks"]:
            continue
        together.setdefault(r["blocks"], []).append(float(r["vlm_ms"]))
        if "+" not in r["blocks"]:
            alone[0 if r["blocks"] == "siglip" else env["block_layers"][int(r["blocks"][2:])]] = statistics.median(
                [float(x["vlm_ms"]) for x in rows if x["blocks"] == r["blocks"]])
    slow = [name for name, values in together.items() if statistics.median(values) > bound(name)]
    want(not slow, f"{path.name}: sub-blocks slower than the layout allows: {[(n, round(statistics.median(together[n]))) for n in slow]}")
    times = " ".join(f"{layers}-layer {alone[layers]:.1f}" if layers else f"SigLIP {alone[layers]:.1f}"
                     for layers in sorted(alone))
    response = run["period_response_wall_ms"]
    worst = max(run["by_block"], key=lambda name: run["by_block"][name]["period_response_wall_ms"]["max"])
    returns = sum(int(r["returns"]) for r in rows)
    parts.append(f"P = {period:g} ms: {len(rows)} counted periods after a lead-in of {run['lead_in_periods']}; Expert job "
                 f"{expert:.1f} ms (max {jobs[-1]:.1f}){steps}; the VLM side of one sub-block {times}; violations {run['period_violations']}; "
                 f"period response median {response['median']:.2f} p99 {response['p99']:.2f} max {response['max']:.2f}{start_text} (the "
                 f"largest in the periods of {worst}, slack {period - response['max']:.2f}); k {run['k_histogram']}; "
                 f"refresh ready median {run['ready_wall_ms']['median']:.1f} ms"
                 + (f"; under: {env['interference']}" if loaded else "")
                 + (f"; returns {returns}" if mode == "return" else ""))
if problems:
    print("  REPLAY CHECK FAILED: " + "; ".join(problems))
    sys.exit(1)
print(f"  replay check passed: {env['positions_computed']} positions computed, prefix {env['prefix_positions']['vlm']} in the "
      f"VLM's graphs and {env['prefix_positions']['expert']} in the Expert's, {env['expert_steps']} Expert steps a period; "
      f"co-run {mode}" + proof_text + " | " + " | ".join(parts))
