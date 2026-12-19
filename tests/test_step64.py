#!/usr/bin/env python3
"""Step 6.4 — the two policies on the batch's decision table and --tick-loss in the loop as written (pi05/replay_run.py's
online_replay and online_figures, without torch or a board, on tests/online_fake.py's virtual clock), under the real
policy (pi05/online_policy.py on results/20261217-step64-quota/table_P180.json).

What is checked:
  - the table file is what on_tables.py compiles from the frozen copies of Codex's scheduler (both tables recompiled
    here and compared row by row), and the copies are the bytes CODEX.sha256 names; B's edge set is a subset of Full's,
    the difference being exactly the quota-1 edges;
  - the user's pre-screening, recomputed from the timing table with Codex's own planner: by extra loss, the most
    PaliGemma layers a pure-PG period advances under B and under Full (19-25 ms is where they differ: 1 against 2);
  - the policies on a grid of (prefix, d): the admitted original edge is kept; every launch is feasible at its delay and
    leaves a complete path; B never launches quota 1, Full launches it only inside the interval the table says; a pause
    only where its status is right; errors on what is not a policy of this table;
  - the loop with the later periods' losses, for every (experiment, policy): the periods of the last refresh as
    on.simulate predicts them (statuses, edges, k, KV ready, first action); each loss once per refresh in its period and
    nowhere else, its recorded amount X, that period's d carrying it; the release clock never moved (every period's
    release on its multiple of P, the wake-up at it); the refresh's own count; the figures;
  - a pause brings no second loss of the same period; a loss the policy is not told of before its period: E1 and E2 run
    the same periods until the second loss falls due;
  - E2 on the frozen times: Full's refresh five periods against B's six, the first action on the new KV one period
    earlier; E1 and E3: five periods each, the same first action;
  - --tick-loss's reading (tick_losses, read out of the source).
Usage: test_step64.py <path to replay_run.py> [the batch folder]"""
import argparse
import ast
import hashlib
import json
import pathlib
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
REPLAY = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / "pi05" / "replay_run.py"
BATCH = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE.parent / "results" / "20261217-step64-quota"
sys.path.insert(0, str(BATCH))
sys.path.insert(0, str(BATCH / "codex"))
sys.path.insert(0, str(HERE))
import online_fake as of                   # noqa: E402  (the virtual clock and the fake replay: tests/online_fake.py)
import on                                   # noqa: E402  (the batch's: its windows, its simulation)
import schedule                             # noqa: E402  (Codex's, frozen)
import on_tables                            # noqa: E402

op = of.op
world = of.World(REPLAY)              # the loop as written, exec'd from the source
checks = 0
TABLE = BATCH / "table_P180.json"


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL after {checks} checks: {what}")


def raises(fn, what):
    try:
        fn()
    except (ValueError, SystemExit):
        ok(True, what)
        return
    ok(False, what + " — not refused")


# ---- the table is the compiled one ---------------------------------------------------------------------------

for line in (BATCH / "codex" / "CODEX.sha256").read_text().splitlines():
    want, name = line.split()
    ok(hashlib.sha256((BATCH / "codex" / name).read_bytes()).hexdigest() == want, f"codex/{name} is the frozen bytes")
table = json.loads(TABLE.read_text())
policy = op.Policy(table)
ok(policy.period == 180 and policy.margin == 3 and policy.deadline == 180 and policy.expert_margin == 0, "P, δ, D, m_E")
ok(len(policy.edges) == 1520 and sum(e.known for e in policy.edges.values()) == 105, "1,520 edges, 105 known")
edges = schedule.load("guard")
ok({e.id for e in edges} == set(policy.edges) and all(
    abs(policy.edges[e.id].joint - e.joint) < 1e-9 and abs(policy.edges[e.id].expert - e.expert) < 1e-9 for e in edges),
   "the file's edges are timing.csv's, with its maxima")
allowed = {name: set(table["allowed"][name]) for name in ("fixedq", "dynq")}
ok(allowed["fixedq"] == {e.id for e in edges if e.q in (2, 8)} and allowed["dynq"] == {e.id for e in edges if e.q in (1, 2, 8)}
   and allowed["dynq"] - allowed["fixedq"] == {e.id for e in edges if e.q == 1},
   "B's edges are quota 2 and serial; Full adds exactly the quota-1 edges")
ok(table["tables"].keys() == {"fixedq", "dynq"} and policy.policies == ("fixed", "fixedq", "dynq"), "two tables in the file; fixed, fixedq and dynq run on it")
recompiled = {name: on_tables.decisions.compile_table(180, "guard", 3, None, 0, allowed[name]) for name in allowed}
for name, compiled in recompiled.items():
    rows = table["tables"][name]
    ok(sorted(rows, key=int) == [str(i) for i in range(19)], f"the {name} table has every prefix")
    for prefix, bins in compiled.items():
        mine = rows[str(prefix)]
        ok(len(mine) == len(bins), f"{name} prefix {prefix}: {len(bins)} rows")
        for (limit, status, path), row in zip(bins, mine):
            ok(row[0] == limit and row[1] == status and row[3] == [e.id for e in path] and row[2] == (path[0].id if path else None),
               f"{name} prefix {prefix}: the row is the compiled one")
ok(policy.plan == {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"} and policy.menu == [1, 2],
   "the original plan SigLIP+2 | 6 | 6 | 4 at 2/6; the capture menu quotas 1 and 2")
ok(on_tables.build() == table, "the file is what on_tables.py builds from the frozen copies")

# ---- the user's pre-screening, with Codex's own planner ---------------------------------------------------------

def most(prefix, loss, allowed_set):      # the most PG layers one period advances, a complete on-time path remaining
    best = 0
    for e in edges:
        if e.i != prefix or e.id not in allowed_set:
            continue
        slack = min(180 - 3 - e.joint, 180 - e.expert) - loss
        if slack < -1e-9:
            continue
        rest = schedule.plan(180, "guard", e.j, margin=3, allowed=allowed_set)
        if rest is not None:
            best = max(best, e.j - e.i)
    return best

screen = {loss: (min(most(p, float(loss), allowed["fixedq"]) for p in (3, 5, 7)), min(most(p, float(loss), allowed["dynq"]) for p in (3, 5, 7)))
          for loss in (0, 8, 18, 19, 20, 21, 25, 26)}
ok(screen == {0: (6, 6), 8: (5, 5), 18: (2, 2), 19: (1, 2), 20: (1, 2), 21: (1, 2), 25: (1, 2), 26: (1, 1)},
   f"the pre-screening: by loss, the most PG layers under B and Full {screen}")
ok(on_tables.prescreening(policy) == [{"loss_ms": l, "fixedq": a, "dynq": b} for l, (a, b) in screen.items()] + [{"loss_ms": 27, "fixedq": 1, "dynq": 1}],
   "on_tables.prescreening says the same through the policy's own edge sets")

# ---- the policies on a grid -------------------------------------------------------------------------------------

grid = [0.25 * k for k in range(161)]           # 0 .. 40 ms
quota1 = {"min_d": 40.0, "max_d": 0.0, "n": 0}
tally = {n: {"plan": 0, "replan": 0, **{p: 0 for p in op.PAUSES}} for n in allowed}
for name in allowed:
    for prefix in range(19):
        for d in grid:
            dec = policy.decide(name, prefix, d)
            original = policy.plan.get(prefix)
            if original is not None and policy.admitted(policy.edges[original], d):
                ok(dec["status"] == "RUN" and dec["edge"].id == original and dec["origin"] == "plan", f"{name} {prefix} {d}: the admitted original edge is kept")
            if dec["status"] == "RUN":
                edge = dec["edge"]
                tally[name][dec["origin"]] += 1
                ok(dec["origin"] in ("plan", "replan") and policy.admitted(edge, d) and dec["expert_over"] == dec["joint_over"] == 0,
                   f"{name} {prefix} {d}: an admitted launch, feasible")
                ok(edge.id in allowed[name] and edge.i == prefix, f"{name} {prefix} {d}: the edge is one of the policy's set, from this prefix")
                ok(schedule.plan(180, "guard", edge.j, margin=3, allowed=allowed[name]) is not None, f"{name} {prefix} {d}: a complete path remains")
                if name == "fixedq":
                    ok(edge.q in (2, 8), f"fixedq {prefix} {d}: never a quota-1 edge ({edge.id})")
                if edge.q == 1:
                    quota1.update(min_d=min(quota1["min_d"], d), max_d=max(quota1["max_d"], d), n=quota1["n"] + 1)
            else:
                tally[name][dec["status"]] += 1
                after = schedule.plan(180, "guard", prefix, margin=3, allowed=allowed[name])
                if dec["status"] == "DEFER_ONE_TICK":
                    ok(d > 0 and after is not None, f"{name} {prefix} {d}: a pause leaves a path after it")
                elif dec["status"] == "NO_REFRESH_PATH":
                    ok(after is None, f"{name} {prefix} {d}: no refresh path indeed")
                else:
                    ok(dec["status"] == "EXPERT_AT_RISK", f"{name} {prefix} {d}: a known status")
ok(tally["fixedq"]["replan"] > 0 and tally["dynq"]["replan"] > 0 and tally["dynq"]["DEFER_ONE_TICK"] < tally["fixedq"]["DEFER_ONE_TICK"],
   f"both re-plan; with the quota-1 edges fewer pauses are needed: {tally}")
ok(quota1["n"] > 0 and 28.75 < quota1["max_d"] <= 29.25, f"a quota-1 edge is never launched past d = {quota1['max_d']} ms (29.175 is the table's last bin)")
# where the table takes a quota-1 edge at a small delay: off the plan's prefixes, where the faster job gives the path more slack
small = sorted((prefix, d) for prefix in range(19) for d in grid if policy.decide("dynq", prefix, d)["status"] == "RUN" and policy.decide("dynq", prefix, d)["edge"].q == 1 and d <= 5)
ok(small and all(prefix not in policy.plan for prefix, d in small), f"at a delay up to 5 ms a quota-1 edge is taken only off the plan's prefixes: {small[:6]}")
ok(all(policy.decide("dynq", 0, d)["edge"].q == 2 for d in grid if policy.decide("dynq", 0, d)["status"] == "RUN"), "at prefix 0 (SigLIP) never a quota-1 edge: SigLIP at 1 TPC does not fit")
for prefix in (3, 4, 5):
    at = lambda name, d: policy.decide(name, prefix, d)      # noqa: E731
    for d in (19.0, 20.0, 21.0, 25.0):
        ok(at("fixedq", d)["edge"].q == 8 and at("fixedq", d)["edge"].j - at("fixedq", d)["edge"].i == 1 and at("dynq", d)["edge"].q == 1
           and at("dynq", d)["edge"].j - at("dynq", d)["edge"].i == 2,
           f"prefix {prefix} at {d} ms: B advances one layer serially, Full two beside the job at 1/7")
    ok(at("dynq", 26.0)["edge"].q == 1 and at("dynq", 26.0)["edge"].j - at("dynq", 26.0)["edge"].i == 1, "Full at 26 ms: one layer at 1/7 (the interval of two ends at 25.44)")
ok(policy.decide("fixedq", 3, 11.0)["origin"] == "plan" or policy.decide("fixedq", 3, 11.0)["edge"].q == 2, "below 11.72 ms B is still at 2/6")
raises(lambda: policy.decide("full", 0, 0.0), "the full policy does not run on this table (no menu table)")
raises(lambda: policy.decide("layers", 0, 0.0), "the layers policy does not run on this table")
raises(lambda: policy.decide("fixedq", 0, -1.0), "a negative delay")
raises(lambda: policy.decide("dynq", 0, float("nan")), "a NaN delay")
ok(policy.decide("dynq", 19, 0.0)["status"] == "COMPLETE", "the end is complete")
print(f"  the table, the pre-screening and the policies on the grid: {checks} checks so far")

# ---- the loop with the later periods' losses -----------------------------------------------------------------------

P = policy.period
LATER = policy.table["overheads"]["later_tick_ms"]
EXPERIMENTS = on_tables.EXPERIMENTS


def run(name, tick_loss, policy_obj=None, **more):
    return world.run(policy_obj or policy, name, 0.0, tick_losses=tick_loss, **more)


def sim_edge_time(r):
    """The frozen time of a period's edge (J; a pause's: the job alone and the notification) less the modelled release
    overhead of a later period the fake charges."""
    edge = policy.edges[r["edge"]] if r["edge"] else None
    return (edge.joint if edge else policy.solo(int(r["prefix"])) + policy.table["overheads"]["join_ms"]) - LATER


def is_loss(r):
    return r["tick"] not in ("", 1) and r["loss_ms"] != ""


print("every (experiment, policy): the loop against the simulation; each loss once per refresh in its period; the clock unmoved")
for exp, losses in EXPERIMENTS.items():
    for name in allowed:
        fake, rows, lead_in, refreshes, incomplete, figures = run(name, losses)
        sim = on.simulate(policy, name, 0.0, tick_loss=losses)
        last = [r for r in rows if r["refresh"] == 2]
        ok([(r["status"], r["edge"] or None, r["execution"], int(r["vlm_tpcs"])) for r in last]
           == [(p["status"], p["edge"], "serial" if p["quota"] == 8 else "co-run", 8 if p["quota"] == 8 else p["quota"]) for p in sim["periods"]],
           f"{exp} {name}: statuses, edges and quotas of the last refresh {[(r['status'], r['edge']) for r in last]} against the simulation")
        ok(refreshes[-1]["k"] == sim["k"] and sim["expert_late"] == sim["joint_late"] == 0 and all(r["on_time"] is True and r["expert_on_time"] is True for r in last)
           and not incomplete and len(refreshes) == 3,
           f"{exp} {name}: k {refreshes[-1]['k']}, no violation, three complete refreshes")
        ok(abs(refreshes[-1]["t_publish_ms"] - sim["kv_ready_ms"]) < 5e-3 and abs(refreshes[1]["t_action_ms"] - sim["first_action_ms"]) < 5e-3,
           f"{exp} {name}: KV ready {refreshes[-1]['t_publish_ms']:.2f} (simulation {sim['kv_ready_ms']:.2f}), first action {refreshes[1]['t_action_ms']:.2f} (simulation {sim['first_action_ms']:.2f})")
        for index, record in enumerate(refreshes):
            mine = [r for r in rows if r["refresh"] == index]
            ok([r["tick"] for r in mine] == list(range(1, len(mine) + 1)), f"{exp} {name}, refresh {index}: ticks 1..{len(mine)}")
            for t, x in sorted(losses.items()):
                took = [r for r in mine if r["tick"] == t]
                ok(len(took) == 1 and abs(took[0]["loss_ms"] - x) < 1e-9 and abs(took[0]["d_ms"] - x) < 1e-6,
                   f"{exp} {name}, refresh {index}, period {t}: the loss taken once, {took[0]['loss_ms'] if took else None} ms, d {took[0]['d_ms'] if took else None}")
            ok([r["tick"] for r in mine if r["loss_ms"] != ""] == [1] + sorted(losses) and mine[0]["loss_ms"] == 0.0,
               f"{exp} {name}, refresh {index}: the loss column in the first period (0) and in periods {sorted(losses)}, nowhere else")
            ok(record["tick_losses"] == len(losses) and abs(record["tick_loss_ms"] - sum(losses.values())) < 1e-9, f"{exp} {name}, refresh {index}: the refresh's own count")
            ok(sum(int(r["layers"]) for r in mine) == 18 and all(r["decision_ms"] != "" and r["decision_ms"] >= 0 for r in mine), f"{exp} {name}, refresh {index}: 18 layers, every decision timed")
        # the clock: every period released on its multiple of P, the loop awake at the release (a period with a loss
        # launches after it, so its wake_late carries the loss); a period's response is its edge's time plus its loss
        ok(all(abs(float(r["release_ms"]) - r["period"] * P) < 1e-9 for r in rows), f"{exp} {name}: every period's release is period × P")
        ok(all(float(r["wake_late_ms"]) < 0.5 for r in rows + lead_in if not is_loss(r)), f"{exp} {name}: the loop is awake at every release (wake_late under 0.5 ms)")
        ok(all(abs(float(r["wake_late_ms"]) - (float(r["loss_ms"]) + LATER)) < 1e-6 for r in rows + lead_in if is_loss(r)),
           f"{exp} {name}: a period with a loss launches after it (wake_late = the loss + the release's overhead)")
        ok(all(abs(float(r["period_response_wall_ms"]) - float(r["wake_late_ms"]) - sim_edge_time(r)) < 0.25 for r in last),
           f"{exp} {name}: a period's response is its wake-up (the loss in it where one was taken) plus its edge's time")
        ok(figures["tick_losses_ms"] == {str(t): x for t, x in sorted(losses.items())} and figures["tick_loss_injections"] == 3 * len(losses)
           and all(figures["tick_loss_ms"][str(t)]["n"] == 3 and figures["tick_loss_ms"][str(t)]["min"] == x for t, x in losses.items()),
           f"{exp} {name}: the figures count the losses taken ({figures['tick_loss_injections']})")
        want = {"co-run 2/6"} | ({"serial 8/8"} if name == "fixedq" and exp != "E3" else {"co-run 1/7"} if exp != "E3" else set())
        ok(set(figures["sides"]) == want and set(figures["by_tick"]) == {str(t) for t in range(1, sim["k"] + 1)},
           f"{exp} {name}: the sides the periods ran {sorted(figures['sides'])}; a figure a period of a refresh")
        ok(figures["loss_ms"]["n"] == 3 and figures["loss_ms"]["median"] == 0.0, "the first period's loss: 0, three times")

print("a pause brings no second loss of the same period; the first period's loss is not repeated either")


class Stub:
    """The policy with one decision replaced (what it decides there is given)."""

    def __init__(self, inner, instead):
        self.inner, self.instead = inner, instead

    def decide(self, name, prefix, d):
        own = self.instead(name, prefix, d)
        return own if own is not None else self.inner.decide(name, prefix, d)

    def __getattr__(self, item):
        return getattr(self.inner, item)


E2 = EXPERIMENTS["E2"]
# a policy that defers once in the second period of a refresh (the first time it is asked with d >= 20 at prefix 3);
# the lead-in is 0 here, so the first refresh is a counted one
seen = {"deferred": False}
def defer_once(name, prefix, d):
    if prefix == 3 and d >= 20 and not seen["deferred"]:
        seen["deferred"] = True
        return {"status": "DEFER_ONE_TICK", "edge": None, "origin": "DEFER_ONE_TICK", "delay": d, "expert_over": 0.0, "joint_over": 0.0, "table_status": "DEFER_ONE_TICK"}
    return None
fake, rows, lead_in, refreshes, incomplete, figures = run("dynq", E2, Stub(policy, defer_once), lead_in=0)
first = [r for r in rows if r["refresh"] == 0]
ok([r["status"] for r in first[:2]] == ["RUN", "DEFER_ONE_TICK"] and first[1]["loss_ms"] == 20.0
   and [r["tick"] for r in first] == [1, 2, 3, 4, 5, 6] and first[2]["loss_ms"] == 20.0 and first[3]["loss_ms"] == ""
   and [r["tick"] for r in first if r["loss_ms"] != ""] == [1, 2, 3] and len(first) == 6,
   f"a pause in the second period: the loss is taken there once; the third period is the refresh's third and takes its own; no second loss of period 2 ({[(r['tick'], r['status'], r['loss_ms']) for r in first]})")
ok(refreshes[0]["tick_losses"] == 2 and refreshes[0]["tick_loss_ms"] == 40.0 and figures["tick_loss_injections"] == 6,
   "after the pause the refresh carries exactly its two losses")
# a policy that defers in the first period of a refresh once: the second period is then the refresh's second, its loss once
seen["deferred"] = False
def defer_first(name, prefix, d):
    if prefix == 0 and not seen["deferred"]:
        seen["deferred"] = True
        return {"status": "DEFER_ONE_TICK", "edge": None, "origin": "DEFER_ONE_TICK", "delay": d, "expert_over": 0.0, "joint_over": 0.0, "table_status": "DEFER_ONE_TICK"}
    return None
fake, rows, lead_in, refreshes, incomplete, figures = run("fixedq", EXPERIMENTS["E1"], Stub(policy, defer_first), lead_in=0)
first = [r for r in rows if r["refresh"] == 0]
ok(first[0]["status"] == "DEFER_ONE_TICK" and first[0]["loss_ms"] == 0.0 and first[1]["tick"] == 2 and first[1]["loss_ms"] == 20.0
   and first[2]["tick"] == 3 and first[2]["loss_ms"] == "" and len(first) == 6 and refreshes[0]["tick_losses"] == 1,
   f"a pause in the first period: the second period takes the second period's loss once, the third none ({[(r['tick'], r['status'], r['loss_ms']) for r in first]})")
# a refresh abandoned in its second period: its loss is taken, once; the next refresh starts clean
abandon = {"done": False}
def abandon_once(name, prefix, d):
    if prefix == 3 and d >= 20 and not abandon["done"]:
        abandon["done"] = True
        return {"status": "NO_REFRESH_PATH", "edge": None, "origin": "NO_REFRESH_PATH", "delay": d, "expert_over": 0.0, "joint_over": 0.0, "table_status": "NO_REFRESH_PATH"}
    return None
fake, rows, lead_in, refreshes, incomplete, figures = run("dynq", E2, Stub(policy, abandon_once), lead_in=0)
ok([r["status"] for r in rows[:3]] == ["RUN", "NO_REFRESH_PATH", "RUN"] and rows[1]["loss_ms"] == 20.0 and rows[2]["tick"] == 1
   and incomplete[0]["tick_losses"] == 1 and incomplete[0]["tick_loss_ms"] == 20.0 and figures["tick_loss_injections"] == 1 + 2 * 2,
   f"an abandoned refresh: its one loss taken once, recorded; the next refresh from its first period ({[(r['tick'], r['status'], r['loss_ms']) for r in rows[:5]]})")

print("the policy is told nothing before its period: E1 and E2 run the same periods until the second loss falls due")
_, e1, _, _, _, _ = run("fixedq", EXPERIMENTS["E1"])
_, e2, _, _, _, _ = run("fixedq", E2)
a, b = [r for r in e1 if r["refresh"] == 2], [r for r in e2 if r["refresh"] == 2]
ok([(r["status"], r["edge"]) for r in a[:2]] == [(r["status"], r["edge"]) for r in b[:2]] and abs(a[1]["d_ms"] - b[1]["d_ms"]) < 1e-9
   and abs(a[2]["d_ms"]) < 1e-6 and abs(b[2]["d_ms"] - 20.0) < 1e-6 and a[2]["edge"] != b[2]["edge"],
   f"E1 and E2 under B: the same first two periods ({a[1]['edge']}), the third decided on its own d ({a[2]['d_ms']} against {b[2]['d_ms']})")
ok(all(r["decision_ms"] >= 0 for r in e2) and all(r["d_ms"] >= 0 for r in e2), "every decision sees a delay of its own period only")

print("the comparisons on the frozen times")
cells = {w["window"]: w for w in on.windows()}
e2b, e2f = on.simulate(policy, "fixedq", 0.0, tick_loss=E2), on.simulate(policy, "dynq", 0.0, tick_loss=E2)
ok(e2f["k"] == 5 and e2b["k"] == 6 and abs(e2f["first_action_ms"] - e2b["first_action_ms"] + 180.0) < 5e-3
   and abs(e2f["kv_ready_ms"] - e2b["kv_ready_ms"] + 124.71) < 5e-3 and not e2b["within_five"] and e2f["within_five"],
   f"E2: Full five periods, B six; the first action {e2f['first_action_ms'] - e2b['first_action_ms']:+.2f} ms, the KV ready {e2f['kv_ready_ms'] - e2b['kv_ready_ms']:+.2f} ms")
ok(e2f["periods"][1]["edge"] == "3-5/2/1/Fixed" and e2f["periods"][2]["edge"] == "5-7/2/1/Fixed" and e2f["periods"][3]["edge"] == "7-13/6/2/Fixed" and e2f["periods"][4]["edge"] == "13-19/6/2/Fixed",
   f"E2 Full's path as the user's pre-screening gives it: SigLIP+2 | 2@1/7 | 2@1/7 | 6 | 6 ({[p['edge'] for p in e2f['periods']]})")
ok([p["edge"] for p in e2b["periods"]] == ["0-3/SigLIP+2/2/Fixed", "3-4/1/8/Serial", "4-5/1/8/Serial", "5-10/5/2/Fixed", "10-15/5/2/Fixed", "15-19/4/2/Fixed"],
   f"E2 B's path: SigLIP+2 | 1 serial | 1 serial | 5 | 5 | 4 ({[p['edge'] for p in e2b['periods']]})")
for exp in ("E1", "E3"):
    b, f = on.simulate(policy, "fixedq", 0.0, tick_loss=EXPERIMENTS[exp]), on.simulate(policy, "dynq", 0.0, tick_loss=EXPERIMENTS[exp])
    ok(b["k"] == f["k"] == 5 and b["first_action_ms"] == f["first_action_ms"] == 1074.49 and b["kv_ready_ms"] == f["kv_ready_ms"] == 831.18,
       f"{exp}: both five periods, the same KV ready time and first action")
    ok((b["periods"] == f["periods"]) == (exp == "E3"), f"{exp}: {'the same path' if exp == 'E3' else 'different paths, the same length'}")
for w in on.windows():
    r = on.simulate(on.policy(w["window"]), w["policy"], 0.0, tick_loss=on.tick_losses(w["window"]))
    ok(r["k"] == int(w["k_expected"]) and on.path_text(r) == w["path"] and r["kv_ready_ms"] == float(w["kv_ready_ms"]) and r["first_action_ms"] == float(w["first_action_ms"]),
       f"{w['window']}: the frozen list's expectation is the simulation's")

# ---- --tick-loss's reading ---------------------------------------------------------------------------------------

source = REPLAY.read_text()
part = [ast.get_source_segment(source, n) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "tick_losses"]
ns = {}
exec("\n\n".join(part), ns)
tick_losses = ns["tick_losses"]
ok(tick_losses("") == {} and tick_losses("  ") == {}, "no --tick-loss: no losses")
ok(tick_losses("2:20") == {2: 20.0} and tick_losses("3:8, 2:20") == {3: 8.0, 2: 20.0} and tick_losses(" 3:8 , 2:20 ") == {3: 8.0, 2: 20.0} and tick_losses("2:0") == {2: 0.0},
   "--tick-loss read: a period its loss, spaces and order free")
for bad in ("1:20", "0:20", "2:-1", "2:nan", "2:inf", "2:20,2:20", "2", "20", "two:20", "2:20,", "2:abc", "x"):
    raises(lambda bad=bad: tick_losses(bad), f"--tick-loss {bad!r} refused")
print(f"test_step64.py: {checks} checks, pass")
