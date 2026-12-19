#!/usr/bin/env python3
"""pi05/online_policy.py on the batch's frozen table — the online decision of Step 6.2.

What is checked (the user's rule of 2026-12-16: lookup and dispatch need not be identical; what must hold is
feasibility, reachability and a stated decision loss):
  - the table file is what on_tables.py compiles from the frozen copies of Codex's scheduler (recompiled here and
    compared row by row), and the copies are the bytes CODEX.sha256 names;
  - every edge an online decision admits is feasible at its delay (both gates), and a complete path remains after it;
  - a DEFER is only decided where a path exists after the pause, NO_REFRESH_PATH only where none does;
  - the sticky rule: the original plan's edge is taken by all four policies while it is admitted; `fixed` never
    changes an edge; quota and layers launch nothing unadmitted except a forced fallback, which is the edge of least
    budget relaxation (compared with a brute force over the policy's set) and carries origin "forced";
  - the decision loss against exact dispatch: never a tick more; the minimum-slack loss and the points where the
    binned table launches another edge are counted and printed; the status never differs;
  - the append rules (Step 6.3) against Codex's own bonus() on a grid, and against its two documented examples;
  - the deterministic simulation's known answers at a few (policy, X).
Usage: test_online_policy.py [the batch folder]   (default results/20261216-step62-online beside tests/)"""
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
BATCH = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results" / "20261216-step62-online"
sys.path.insert(0, str(BATCH / "codex"))
sys.path.insert(0, str(HERE.parent / "pi05"))
import schedule                                # noqa: E402
import decisions                               # noqa: E402
import online_policy as op                     # noqa: E402

checks = 0


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL after {checks} checks: {what}")


def raises(fn, what):
    try:
        fn()
    except ValueError:
        ok(True, what)
        return
    ok(False, what + " — no ValueError")


# ---- the table is the compiled one ------------------------------------------------------------------------

for line in (BATCH / "codex" / "CODEX.sha256").read_text().splitlines():
    want, name = line.split()
    ok(hashlib.sha256((BATCH / "codex" / name).read_bytes()).hexdigest() == want, f"codex/{name} is the frozen bytes")
table = json.loads((BATCH / "online_table_draft.json").read_text())
policy = op.Policy(table)
ok(policy.period == 180 and policy.margin == 3 and policy.deadline == 180 and policy.expert_margin == 0, "P, δ, D, m_E")
ok(len(policy.edges) == 1520 and sum(e.known for e in policy.edges.values()) == 105, "1,520 edges, 105 known")
edges = schedule.load("guard")
ok({e.id for e in edges} == set(policy.edges), "the file's edges are timing.csv's")
ok(all(abs(policy.edges[e.id].joint - e.joint) < 1e-9 and abs(policy.edges[e.id].expert - e.expert) < 1e-9
       and abs(policy.edges[e.id].tail - (e.tail or 0)) < 1e-9 for e in edges), "every edge's times are timing.csv's maxima")
allowed = {name: set(table["allowed"][name]) for name in ("quota", "menu")}
recompiled = {"quota": decisions.compile_table(180, "guard", 3, None, 0, allowed["quota"]),
              "menu": decisions.compile_table(180, "guard", 3, None, 0, allowed["menu"])}
for name, compiled in recompiled.items():
    rows = table["tables"][name]
    ok(sorted(rows, key=int) == [str(i) for i in range(19)], f"the {name} table has every prefix")
    for prefix, bins in compiled.items():
        mine = rows[str(prefix)]
        ok(len(mine) == len(bins), f"{name} prefix {prefix}: {len(bins)} rows")
        for (limit, status, path), row in zip(bins, mine):
            ok(row[0] == limit and row[1] == status and row[3] == [e.id for e in path]
               and row[2] == (path[0].id if path else None), f"{name} prefix {prefix}: the row is the compiled one")
ok(set(table["plan"].values()) == {"0-3/SigLIP+2/2/Fixed", "3-9/6/2/Fixed", "9-15/6/2/Fixed", "15-19/4/2/Fixed"},
   "the original plan is SigLIP+2 | 6 | 6 | 4 at 2/6")
ok(policy.menu == [1, 2], "the capture menu is quotas 1 and 2")

# ---- the decisions on a grid -------------------------------------------------------------------------------

grid = [0.25 * k for k in range(161)]           # 0 .. 40 ms
names = policy.policies                     # the policies this table file carries (Step 6.2's four)
plan_prefixes = sorted(policy.plan)
tally = {n: {"plan": 0, "plan-over": 0, "replan": 0, "forced": 0, **{p: 0 for p in op.PAUSES}, "tick_loss": [], "slack_loss": []}
         for n in names}
for name in names:
    for prefix in (plan_prefixes if name in ("fixed", "quota") else range(19)):
        for d in grid:
            dec = policy.decide(name, prefix, d)
            ok(dec["origin"] in (*op.ORIGINS, *op.PAUSES), f"{name} {prefix} {d}: a known origin")
            original = policy.plan.get(prefix)
            if original is not None and policy.admitted(policy.edges[original], d):
                # the sticky rule: the original edge, admitted, is every policy's choice
                ok(dec["status"] == "RUN" and dec["edge"].id == original and dec["origin"] == "plan",
                   f"{name} {prefix} {d}: the admitted original edge is kept")
            if dec["status"] == "RUN":
                edge = dec["edge"]
                tally[name][dec["origin"]] += 1
                if dec["origin"] in ("plan", "replan"):
                    ok(policy.admitted(edge, d) and dec["expert_over"] == 0 and dec["joint_over"] == 0,
                       f"{name} {prefix} {d}: an admitted launch is feasible")
                    rest = schedule.plan(180, "guard", edge.j, margin=3, allowed=allowed[op.TABLE_OF.get(name, "menu")])
                    ok(rest is not None, f"{name} {prefix} {d}: a complete path remains after {edge.id}")
                    exact = schedule.dispatch(180, "guard", prefix, d, 3, None, 0, allowed[op.TABLE_OF.get(name, "menu")])[1]
                    if exact is not None:
                        tally[name]["tick_loss"].append(1 + len(rest.edges) - len(exact.edges))
                        tally[name]["slack_loss"].append(exact.slack - min(policy.slack(edge, d), rest.slack))
                else:
                    ok(not policy.admitted(edge, d) and edge.i == prefix, f"{name} {prefix} {d}: {dec['origin']} runs an unadmitted edge from here")
                    if dec["origin"] == "forced":
                        # the least relaxation of the budget over the policy's whole set — brute force
                        best = min((policy.relaxation(e, d), e.layers, abs(e.q - 2), e.q)
                                   for e in policy.edges.values() if e.id in allowed[op.TABLE_OF.get(name, "menu")] and e.i == prefix)
                        mine = (policy.relaxation(edge, d), edge.layers, abs(edge.q - 2), edge.q)
                        ok(mine == best, f"{name} {prefix} {d}: the forced edge needs the least relaxation")
                        ok(dec["table_status"] != "RUN", f"{name} {prefix} {d}: a forced fallback follows a non-RUN table row")
            else:
                ok(name in op.PAUSING, f"{name} {prefix} {d}: only a pausing policy pauses")
                tally[name][dec["status"]] += 1
                after = schedule.plan(180, "guard", prefix, margin=3, allowed=allowed[op.TABLE_OF.get(name, "menu")])
                if dec["status"] == "DEFER_ONE_TICK":
                    ok(d > 0 and after is not None, f"full {prefix} {d}: a pause leaves a path after it")
                elif dec["status"] == "NO_REFRESH_PATH":
                    ok(after is None, f"full {prefix} {d}: no refresh path indeed")
                else:
                    ok(dec["status"] == "EXPERT_AT_RISK", f"full {prefix} {d}: a known status")
            if name == "fixed":
                ok(dec["status"] == "RUN" and dec["edge"].id == original, f"fixed {prefix} {d}: always the original edge")
for name in names:
    ok(all(x >= 0 for x in tally[name]["tick_loss"]), f"{name}: never a tick more than the exact optimum")
    ok(max(tally[name]["slack_loss"], default=0) <= 8.4, f"{name}: the minimum-slack loss is bounded")
print("  decisions:", {n: {k: v for k, v in t.items() if k not in ("tick_loss", "slack_loss")} for n, t in tally.items()})
print("  decision loss (ticks / min-slack ms):", {n: (max(t["tick_loss"], default=0), round(max(t["slack_loss"], default=0), 3),
                                                 round(sum(t["slack_loss"]) / len(t["slack_loss"]), 3) if t["slack_loss"] else 0)
                                             for n, t in tally.items()})
ok(tally["fixed"]["replan"] == 0 and tally["fixed"]["forced"] == 0, "fixed never re-plans")
ok(tally["quota"]["replan"] == 0, "quota: no other quota of the plan's boundaries is ever admitted at 180 ms")
ok(tally["layers"]["forced"] > 0 and tally["full"]["forced"] == 0, "layers has forced fallbacks, full has none")

# the binned table against exact dispatch: the status always agrees, the first edge sometimes differs
other = {"quota": 0, "menu": 0}
for name in ("quota", "menu"):
    for prefix in range(19):
        for d in grid:
            status, edge, _ = policy.lookup(name, prefix, d)
            exact = schedule.dispatch(180, "guard", prefix, d, 3, None, 0, allowed[name])
            ok(status == exact[0], f"the {name} table's status is dispatch's at {prefix}, {d}")
            first = exact[1].edges[0].id if exact[1] is not None and exact[1].edges else None
            other[name] += (edge.id if edge else None) != first
ok(other["quota"] == 0 and other["menu"] > 0, f"binned vs dispatch: another first edge at {other}")
print("  binned table vs exact dispatch — another first edge at:", other)

# the first period's change points, as the expectations state them
spans = {n: [] for n in names}
for name in names:
    last = None
    for k in range(0, 4001):
        d = k / 100
        dec = policy.decide(name, 0, d)
        key = (dec["status"], dec["edge"].id if dec["edge"] else None, dec["origin"])
        if key != last:
            spans[name].append((d, key))
            last = key
ok([s[0] for s in spans["layers"]] == [0, 1.83, 5.15, 8.46], f"layers changes at {[s[0] for s in spans['layers']]}")
ok([s[0] for s in spans["full"]] == [0, 1.83, 5.15, 8.46, 37.57], f"full changes at {[s[0] for s in spans['full']]}")
ok(spans["full"][-1][1][0] == "EXPERT_AT_RISK" and spans["full"][-2][1][0] == "DEFER_ONE_TICK", "full: pause, then at risk")
ok([s[0] for s in spans["quota"]] == [0, 1.83] and spans["quota"][-1][1][2] == "forced", "quota: the original edge, forced past 1.83")

# errors
raises(lambda: policy.decide("fixed", 1, 0.0), "fixed has no edge from an off-plan prefix")
raises(lambda: policy.decide("quota", 5, 0.0), "quota has no edge from an off-plan prefix")
raises(lambda: policy.decide("full", 0, -1.0), "a negative delay")
raises(lambda: policy.decide("full", 0, float("nan")), "a NaN delay")
raises(lambda: policy.decide("other", 0, 0.0), "an unknown policy")
raises(lambda: policy.decide("dynq", 0, 0.0), "a policy whose table this file does not carry")
ok(policy.decide("full", 19, 0.0)["status"] == "COMPLETE", "the end is complete")
ok(policy.solo(0) is not None and policy.solo(0) < 140, "the Expert job alone at prefix 0")

# ---- the append rules (Step 6.3) against Codex's bonus -------------------------------------------------------

captured = set(range(1, 20))
for mode in ("R2", "R3"):
    ok(set(policy.append_rules[mode]) == {str(i) for i in range(1, 19)}, f"{mode}: a rule for every prefix 1..18")
for prefix in range(1, 19):
    for h in (0.0, 0.5, 1.0, 2.0):
        for elapsed_ms in range(140, 181):
            elapsed = float(elapsed_ms)
            mine = policy.append("R3", prefix, elapsed, h)
            theirs = schedule.bonus(180, prefix, elapsed, True, True, captured, h)
            ok(mine == theirs, f"R3 at prefix {prefix}, elapsed {elapsed}, h {h}: {mine} against bonus() {theirs}")
            # R2: as many full-GPU layers as fit — brute force over the serial edges' tails
            best = 0
            for e in edges:
                if e.i == prefix and e.q == 8 and elapsed + h + e.tail + 3 <= 180 + 1e-9:
                    best = max(best, e.j - prefix)
            ok(policy.append("R2", prefix, elapsed, h) == best, f"R2 at prefix {prefix}, elapsed {elapsed}, h {h}")
# Codex's two examples (README §3): P = 180, i = 12, h = 1 ms: one layer at 166 ms, none at 167
ok(policy.append("R3", 12, 166.0, 1.0) == 1 and policy.append("R3", 12, 167.0, 1.0) == 0, "bonus: one layer at 166, none at 167")
ok(policy.append("R2", 12, 166.0, 1.0) == 1 and policy.append("R2", 12, 167.0, 1.0) == 0, "R2: one layer at 166, none at 167")
ok(policy.append("none", 12, 100.0, 1.0) == 0 and policy.append("R2", 0, 100.0, 1.0) == 0 and policy.append("R3", 19, 100.0, 1.0) == 0,
   "no append without a mode, before SigLIP, or at the end")
raises(lambda: policy.append("R9", 12, 100.0, 1.0), "an unknown append mode")

# ---- the simulation's known answers ---------------------------------------------------------------------------

sys.path.insert(0, str(BATCH))
import on_tables                                # noqa: E402

r = on_tables.simulate(policy, "fixed", 0.0)
ok(r["k"] == 4 and r["completed"] and r["expert_late"] == 0 and r["joint_late"] == 0 and r["within_plan"], "fixed at X = 0: the plan, 4 periods")
ok(abs(r["kv_ready_ms"] - 651.18) < 0.01 and abs(r["first_action_ms"] - 894.49) < 0.01, "fixed at X = 0: KV ready 651.18, first action 894.49")
for loss, late in ((2, 0), (5, 0), (10, 1), (15, 2), (20, 2)):
    r = on_tables.simulate(policy, "fixed", float(loss))
    ok(r["k"] == 4 and r["expert_late"] == late and r["periods"][0]["origin"] == ("plan" if loss < 1.83 else "plan-over"),
       f"fixed at X = {loss}: 4 periods, {late} Expert violation(s)")
    q = on_tables.simulate(policy, "quota", float(loss))
    ok(q["k"] == r["k"] and q["expert_late"] == r["expert_late"] and q["joint_late"] == r["joint_late"]
       and q["periods"][0]["edge"] == r["periods"][0]["edge"], f"quota at X = {loss}: the same launches and violations as fixed")
for loss, k, late, first_origin in ((2, 4, 0, "replan"), (5, 4, 0, "replan"), (10, 4, 0, "forced"), (15, 4, 1, "forced"), (20, 5, 1, "forced")):
    r = on_tables.simulate(policy, "layers", float(loss))
    ok(r["k"] == k and r["expert_late"] == late and r["pauses"] == 0 and r["periods"][0]["origin"] == first_origin,
       f"layers at X = {loss}: {k} periods, {late} Expert violation(s), no pause")
for loss, k in ((0, 4), (2, 4), (5, 4), (10, 5), (15, 5), (20, 5)):
    r = on_tables.simulate(policy, "full", float(loss))
    ok(r["k"] == k and r["expert_late"] == 0 and r["pauses"] == (1 if loss >= 10 else 0) and r["completed"],
       f"full at X = {loss}: {k} periods, no Expert violation, {1 if loss >= 10 else 0} pause")
print(f"test_online_policy.py: {checks} checks pass")
