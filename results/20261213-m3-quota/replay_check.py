#!/usr/bin/env python3
"""What a replay of the 20261212-lifecycle batch computed, checked from its own files: the smoke of every
configuration before the first window, and every window after it. Prints the key figures and exits 1 when something
is not what the batch measures.

Usage: replay_check.py <run folder> <refreshes> <steps marked: yes|no> <mode> <plan> [clean|interference
                          [lo,hi [readylo,readyhi [flags [vlm_tpcs]]]]]]
                          (plan e.g. 1 or 2,1,1,1; the kind of window and the Expert job's range — under an
                          interference, and in a clean window whenever the batch names one; readylo,readyhi: where
                          the refresh ready's median must lie — the equivalence windows' gate against the batches
                          before the life cycle; flags: comma list with `alt` (the refreshes must have alternated
                          inputs A/B), `restart` (under a load, the restart must have fired at least once) and
                          `late` (a quota the period does not admit: refresh timeouts are expected, not a fault);
                          vlm_tpcs: the VLM's TPCs the window is read as under its partition — 2, the M3 set's
                          initial quota, unless the batch names another)
The quota sweep of 2026-12-13 (results/20261213-m3-quota) is why the last argument exists: a fixed window with
one sub-block a period at VLM 1 and 3-7 TPCs is read against the quota the batch names — the summary's quota and
the SMs the witness saw — with the Expert job's range and the sub-blocks' bounds of that quota (the sub-blocks':
from their time alone under it, results/20261210-pair-k8-locked/a-quota-blocks).
Checked: everything the earlier batches' check reads — the token layout and the prefix the graphs froze (561 in
both), the Expert job of 10 steps, the split, the plan and k, the co-run's quota and its witness, the release
points, the plan in the periods' sub-blocks, what ran restricted, the times of the pieces against loose bounds —
and, this batch's own (§5.1): the life cycle's init proof bitwise, the two versions, a bitwise reader check with
no mismatch, a publish per refresh with the §7.2 decomposition in the refreshes' CSV, no gate wait and no timeout
in a clean window, the inputs A/B alternating when `alt` says so, and the restart fired when `restart` says so
under a load. A clean window's ready median must sit in readylo,readyhi when the batch names a range: the same
schedule as the batches before the life cycle, within the board's noise (1427.8 / 1462.9 serial, 704.4 / 719.6
fixed, results/20261210-replay-2budget and -corun)."""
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
ready_range = [float(x) for x in sys.argv[8].split(",")] if len(sys.argv) > 8 and sys.argv[8] else None
flags = set(sys.argv[9].split(",")) if len(sys.argv) > 9 and sys.argv[9] else set()
quota = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] else 2   # the VLM's TPCs the window is read as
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
# a sub-block's time alone under the VLM's quota (the quota window of 2026-12-10 under the SM mask, ms: the profile
# tables of M3 step 2); beside the Expert job a sub-block is read against 1.9x that (SigLIP) or 1.75x (the rest),
# where the bounds above — 2 TPCs — do not apply
SOLO = {0: [147.35, 76.90, 55.58, 47.73, 43.79, 40.36, 40.34],      # SigLIP
        2: [84.22, 43.01, 31.28, 25.51, 22.47, 20.70, 19.50],       # a 2-layer block
        3: [126.64, 64.58, 46.99, 38.25, 33.69, 31.20, 29.13]}      # a 3-layer block
if mode in ("fixed", "return") and quota != 2:
    UPPER[mode] = {layers: solo[quota - 1] * (1.9 if layers == 0 else 1.75) for layers, solo in SOLO.items()}
if loaded:   # under a load: the range the batch names for it, or a fifth below and two fifths above the clean one
    if len(sys.argv) > 7 and sys.argv[7]:
        EXPERT = {m: tuple(float(x) for x in sys.argv[7].split(",")) for m in EXPERT}
    else:
        EXPERT = {m: (0.8 * lo, 1.4 * hi) for m, (lo, hi) in EXPERT.items()}
    UPPER = {m: {layers: 1.5 * top for layers, top in bounds.items()} for m, bounds in UPPER.items()}
elif len(sys.argv) > 7 and sys.argv[7]:   # a clean window at another quota: the range the batch names for it
    EXPERT = {m: tuple(float(x) for x in sys.argv[7].split(",")) for m in EXPERT}


def want(condition, message):
    if not condition:
        problems.append(message)


for key in ("token_layout", "positions_computed", "positions_live", "prefix_positions", "expert_steps", "schedule_steps",
            "block_layers", "main_mark", "refreshes", "plan", "k", "co_run", "lifecycle"):
    if key not in env:  # a summary of an older replay_run.py
        problems.append(f"the summary has no '{key}'")
if problems:
    print("  REPLAY CHECK FAILED: " + "; ".join(problems))
    sys.exit(1)
life_env = env["lifecycle"]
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
want(life_env["versions"] == 2, f"{life_env['versions']} versions in the pool, the batch's is 2")
want(bool(life_env["alternating_inputs"]) == ("alt" in flags), f"alternating inputs {life_env['alternating_inputs']}: "
     f"the window is read as {'an alternating one' if 'alt' in flags else 'a single-input one'}")
want(bool(life_env["refresh_restart"]) == ("restart" in flags), f"refresh restart {life_env['refresh_restart']}: the "
     f"window is read as {'a restart one' if 'restart' in flags else 'a publish-late one'}")
bad_proof = {name: proof for name, proof in life_env["init_proof"].items()
             if not (proof["versions_bitwise_equal"] and proof["graphs_bitwise_equal"])}
want(not bad_proof, f"the life cycle's init proof failed: {bad_proof}")
life_text = (f"; the init proof, versions and graphs bitwise on input(s) {', '.join(life_env['init_proof'])}, "
             f"{life_env['versions']} versions")
proof_text = ""
if mode in ("fixed", "return"):
    proof = co["proof"]
    vlm_sms, expert_sms = list(range(2 * quota)), list(range(2 * quota, 16))   # the SMs of the quota: TPC i = {2i, 2i+1}
    want(co["vlm_tpcs"] == quota and co["expert_tpcs"] == 8 - quota,
         f"VLM {co['vlm_tpcs']} / Expert {co['expert_tpcs']} TPCs: the window is read as VLM {quota} / Expert {8 - quota}")
    want(not proof["wrong"], f"graphs outside their quota's SMs in the witness period: {proof['wrong']}")
    want(proof["sms"]["expert"] == expert_sms,
         f"the Expert's graph ran on SMs {proof['sms']['expert']}, not {2 * quota}-15")
    outside = [name for name in blocks if proof["sms"][name] != vlm_sms]
    want(not outside, f"VLM graphs outside SMs 0-{2 * quota - 1}: {[(name, proof['sms'][name]) for name in outside]}")
    for index, one in proof.get("versions", {}).items():  # the second version's graphs, witnessed as builders
        want(not one["wrong"], f"version {index}'s graphs outside their quota's SMs: {one['wrong']}")
        want(one["sms"]["expert"] == expert_sms,
             f"version {index}'s Expert graph ran on SMs {one['sms']['expert']}, not {2 * quota}-15")
    proof_text = (f"; the witness period by events: Expert job {proof['expert_done_ms']:.1f} ms, the sub-blocks ended "
                  f"{[round(x) for x in proof['vlm_block_end_ms']]}, both versions' graphs on their quotas")


def bound(composition):
    return sum(UPPER[mode][0 if name == "siglip" else env["block_layers"][int(name[2:])]] for name in composition.split("+"))


for path in sorted(folder.glob("periods_P*.csv")):
    period = float(path.stem.split("_P")[1])
    rows = list(csv.DictReader(open(path)))
    run = summary["runs"][f"P={period:g}"]
    life = run.get("lifecycle")
    if "restart" in flags and life:
        # every deadline miss discards one cycle and rebuilds it: k periods more, per restart
        extra = life["refresh_restarts"] * k
        want(len(rows) == expected + extra, f"{path.name}: {len(rows)} counted periods, {expected} scheduled plus "
             f"{extra} for the {life['refresh_restarts']} restart(s) at k = {k}")
    else:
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
    # a completion-time restart re-enters the cycle exactly where a new refresh would (next = 0 with the cycle
    # just finished), so the period sequence cannot tell a restart from a wrap — the restart's evidence is in the
    # refreshes' k and the summary's counters, and the sequence follows the plan all the same
    off = sum(g != cycle[i % k] for i, g in enumerate(got))
    want(off == 0, f"{path.name}: {off} of {len(rows)} periods do not follow the plan {plan} (first {got[:3]})")
    if mode == "fixed":
        want(all(set(r["restricted"]) == {"1"} for r in rows if r["blocks"]), f"{path.name}: a sub-block not restricted under the fixed partition")
    if mode == "dual":
        want(all(set(r["restricted"]) == {"0"} for r in rows if r["blocks"]), f"{path.name}: a sub-block restricted without a partition")
    if mode != "serial":
        starts = sorted(float(r["vlm_start_ms"]) for r in rows if r["blocks"])
        late_start = starts[int(0.99 * (len(starts) - 1))]
        want(late_start < (5.0 if loaded else 2.0),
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
    # ---- this batch's own: the life cycle of §5.1 ----
    want(life is not None, f"{path.name}: the run has no lifecycle figures")
    life_text_run = ""
    if life:
        want(life["version_mismatches"] == 0, f"{path.name}: {life['version_mismatches']} bitwise reader-check "
             f"mismatch(es) of {life['readers_checked']} — a reader saw a KV version that was not its input's")
        want(life["publishes"] == refreshes, f"{path.name}: {life['publishes']} publishes for {refreshes} refreshes")
        refresh_rows = list(csv.DictReader(open(path.with_name(path.name.replace("periods_", "refreshes_")))))
        for column in ("build_version", "input", "t_vlm_done_ms", "t_publish_ms", "publish_obs_ms", "t_consume_ms",
                       "gate_wait_ms", "timeout", "restarted"):
            want(column in (refresh_rows[0] if refresh_rows else {"": ""}),
                 f"{path.name}: the refreshes' CSV has no '{column}' column")
        if "restart" not in flags:
            want(life["refresh_restarts"] == 0, f"{path.name}: {life['refresh_restarts']} restart(s) in a window the "
                 f"batch reads as publish-late")
        if not loaded and "late" not in flags:   # `late`: a quota the period does not admit — timeouts are the finding
            want(life["refresh_timeouts"] == 0, f"{path.name}: {life['refresh_timeouts']} refresh timeout(s) in a clean window")
            want(life["refresh_gate_wait_ms"]["max"] < 0.5, f"{path.name}: the gate waited "
                 f"{life['refresh_gate_wait_ms']['max']:.3f} ms in a clean window: a reader was still holding a "
                 "version at its rebuild — not what the clean schedule does (the query of one event costs "
                 "~0.02-0.05 ms, the measurement's own floor)")
        else:
            want(life["refresh_gate_wait_ms"]["max"] < 200.0, f"{path.name}: the gate waited "
                 f"{life['refresh_gate_wait_ms']['max']:.1f} ms at most: more than one period, the pool is stuck")
        if "alt" in flags:
            want("B" in life["input_histogram"], f"{path.name}: the inputs did not alternate ({life['input_histogram']})")
        if "restart" in flags and loaded:
            want(life["refresh_restarts"] >= 1, f"{path.name}: the restart never fired under the load "
                 f"(timeouts {life['refresh_timeouts']}): the mechanism this window exists for did not run")
        ready = run["ready_wall_ms"]
        if ready_range:
            want(ready_range[0] <= ready["median"] <= ready_range[1],
                 f"{path.name}: refresh ready median {ready['median']:.2f} ms, outside {ready_range}: the life "
                 f"cycle's schedule is not the batches' within the board's noise")
        publish = life["refresh_t_publish_ms"]
        life_text_run = (f"; lifecycle: {life['publishes']} publishes, {life['version_mismatches']} mismatches in "
                         f"{life['readers_checked']} reader checks, timeouts {life['refresh_timeouts']}, restarts "
                         f"{life['refresh_restarts']}, gate max {life['refresh_gate_wait_ms']['max']:.3f} ms; "
                         f"t_publish median {publish['median']:.2f} (t_vlm_done {life['refresh_t_vlm_done_ms']['median']:.2f}, "
                         f"observed {life['refresh_publish_obs_ms']['median']:.3f} ms later; first reader "
                         f"{life['refresh_t_consume_ms']['median']:.3f} ms after), ready median {ready['median']:.2f} ms")
    parts.append(f"P = {period:g} ms: {len(rows)} counted periods after a lead-in of {run['lead_in_periods']}; Expert job "
                 f"{expert:.1f} ms (max {jobs[-1]:.1f}){steps}; the VLM side of one sub-block {times}; violations {run['period_violations']}; "
                 f"period response median {response['median']:.2f} p99 {response['p99']:.2f} max {response['max']:.2f} (the "
                 f"largest in the periods of {worst}, slack {period - response['max']:.2f}); k {run['k_histogram']}; "
                 f"refresh ready median {run['ready_wall_ms']['median']:.1f} ms"
                 + (f"; under: {env['interference']}" if loaded else "")
                 + (f"; returns {returns}" if mode == "return" else "")
                 + life_text_run)
if problems:
    print("  REPLAY CHECK FAILED: " + "; ".join(problems))
    sys.exit(1)
print(f"  replay check passed: {env['positions_computed']} positions computed, prefix {env['prefix_positions']['vlm']} in the "
      f"VLM's graphs and {env['prefix_positions']['expert']} in the Expert's, {env['expert_steps']} Expert steps a period; "
      f"co-run {mode}" + (f", VLM {quota} / Expert {8 - quota} TPCs" if mode in ("fixed", "return") else "")
      + proof_text + life_text + " | " + " | ".join(parts))
