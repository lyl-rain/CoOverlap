#!/usr/bin/env python3
"""Step 6.5's decision table and its checks — compiled on the Mac before anything runs on the board
(results/20261217-step65-random; the user's "四、Step 6.5：验证随机扰动下的调度性能" of 2026-12-17).

    python3 -B on_tables.py [--out table_P180.json]

1. The frozen copies of Codex's scheduler (codex/: schedule.py, decisions.py, timing.csv; their sha256 in
   CODEX.sha256 — Step 6.2's copies, byte for byte) are checked against the hashes; the tables are compiled from them
   and from nothing else. The performance model (timing.csv's guard profile: the five fits' maximum), the objective
   (Codex's), the margin δ = 3 ms, m_E = 0 and D = P are as Step 6.2 froze them: nothing of them is changed here.
2. One decision table file at P = 180 ms with three tables over the same 1,520 A3 edges and the same original plan
   (SigLIP+2 | 6 | 6 | 4 at 2/6), compiled by decisions.compile_table as Step 6.2's were:
     quota   the original plan's layer boundaries at quota 1, 2 or the serial 8 (Step 6.2's quota table)
     menu    every edge at quota 1, 2 or the serial 8 (Step 6.2's menu table = Step 6.4's dynq table)
     fixedq  every edge at quota 2 or the serial 8 (Step 6.4's fixedq table: no quota change)
   The six policies of the user's table (pi05/online_policy.py): Fixed = fixed; Quota = quota (the quota table, no
   pause: a forced edge when nothing is admitted); Layers = layers (the menu table, forced); Full-Q2 = fixedq (the
   fixedq table, pausing); Full = full (the menu table, pausing); Full+Return = full with --append R2 (the append rules
   of Step 6.2's table, R2 and R3, compiled here again).
3. The policies' checks on the tables (the user's rule of 2026-12-16: lookup and dispatch need not be identical; what
   must hold is that every admitted edge an online decision launches is feasible at its delay, that a complete path
   remains after it, and that the decision loss is stated).
"""
import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # the tree: pi05/online_policy.py lives there
sys.path.insert(0, str(HERE / "codex"))        # the frozen copies, not Codex's own folder
sys.path.insert(0, str(ROOT / "pi05"))
import schedule                                # noqa: E402  (Codex's, frozen)
import decisions                               # noqa: E402
import online_policy                           # noqa: E402

PERIOD, MARGIN, EXPERT_MARGIN = 180.0, 3.0, 0.0
PROFILE = "guard"
PLAN = {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"}
BOUNDARIES = {(0, 3), (3, 9), (9, 15), (15, 19)}
MENU = (1, 2)                # the quotas whose graphs every window captures (--online-quotas 1,2)
# the tables' edge sets: {name: (the (i, j) pairs, the VLM quotas; 8 = serial)}
SET_OF = {"quota": (BOUNDARIES, (1, 2, 8)), "menu": (None, (1, 2, 8)), "fixedq": (None, (2, 8))}
# the user's six policies over them: the policy name in replay_run.py, the table it looks up, whether it pauses, its append
POLICIES = {"Fixed": ("fixed", None, False, "none"), "Quota": ("quota", "quota", False, "none"),
            "Layers": ("layers", "menu", False, "none"), "Full-Q2": ("fixedq", "fixedq", True, "none"),
            "Full": ("full", "menu", True, "none"), "Full+Return": ("full", "menu", True, "R2")}
TYPICAL = {"first_tick_ms": 0.283283, "later_tick_ms": 0.0935835}
JOIN_MS = 0.688            # the host's notification after both streams are done (Step 5.3's overhead table)


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def verified_copies():
    """codex/ against CODEX.sha256; -> {name: sha256}."""
    out = {}
    for line in (HERE / "codex" / "CODEX.sha256").read_text().splitlines():
        want, name = line.split()
        got = sha256(HERE / "codex" / name)
        if got != want:
            raise SystemExit(f"codex/{name} is sha256 {got}, not the frozen {want}: the copies were changed — not "
                             "compiling from them")
        out[name] = want
    if set(out) != {"schedule.py", "decisions.py", "timing.csv"}:
        raise SystemExit(f"CODEX.sha256 names {sorted(out)}: schedule.py, decisions.py and timing.csv were expected")
    return out


def compile_tables():
    """The three tables over their edge sets, as Codex's compiler gives them: -> (edges, by (i, j, q), allowed by table, tables)."""
    edges = schedule.load(PROFILE)
    by_key = {(e.i, e.j, e.q): e for e in edges}
    for prefix, edge in PLAN.items():      # the original plan is in the timing table, from its prefix, at quota 2
        one = next((e for e in edges if e.id == edge), None)
        assert one is not None and one.i == prefix and one.q == 2, f"{edge} is not an edge of timing.csv at quota 2 from {prefix}"
    allowed = {}
    for name, (pairs, quotas) in SET_OF.items():
        allowed[name] = {e.id for e in edges if e.q in quotas and (pairs is None or (e.i, e.j) in pairs)}
    assert allowed["quota"] < allowed["menu"] and allowed["fixedq"] < allowed["menu"], "the quota and fixedq sets are not inside the menu's"
    tables = {name: decisions.compile_table(PERIOD, PROFILE, MARGIN, None, EXPERT_MARGIN, allowed[name]) for name in allowed}
    return edges, by_key, allowed, tables


def append_rules(by_key, menu_allowed):
    """Step 6.3's append on the single-layer granularity, as Step 6.2's on_tables.py compiles it: R2 — every count of
    full-GPU layers that can fit in a period at all, by count; R3 — per prefix the counts after which the rest of the
    refresh needs fewer periods, in Codex's bonus order."""
    def remaining(i):
        return schedule.plan(PERIOD, PROFILE, i, margin=MARGIN, allowed=menu_allowed)
    r2, r3 = {}, {}
    for i in range(1, online_policy.END):
        tails = [(n, by_key[(i, i + n, 8)].tail) for n in range(1, online_policy.END - i + 1)]
        fits = [[n, tail] for n, tail in tails if tail + MARGIN <= PERIOD]
        if fits:
            r2[str(i)] = fits
        base = remaining(i)
        if base:
            after = {n: remaining(i + n) for n, _ in tails}
            shorter = [(len(after[n].edges), tail, n) for n, tail in tails if after[n] and len(after[n].edges) < len(base.edges)]
            if shorter:
                r3[str(i)] = [[n, tail] for _, tail, n in sorted(shorter)]
    return {"R2": r2, "R3": r3}


def build():
    """The table file as the batch freezes it."""
    copies = verified_copies()
    edges, by_key, allowed, tables = compile_tables()
    rows = {name: {} for name in tables}
    for name, table in tables.items():
        for prefix, bins in table.items():
            rows[name][str(prefix)] = []
            for limit, status, path in bins:
                first = path[0].id if path else None
                if status == "RUN":
                    assert path[0].q in set(MENU) | {8}, f"the {name} table launches quota {path[0].q}: not in the capture menu"
                rows[name][str(prefix)].append([limit, status, first, [e.id for e in path]])
    return {
        "step": "6.5", "period_ms": PERIOD, "margin_ms": MARGIN, "deadline_ms": PERIOD,
        "expert_margin_ms": EXPERT_MARGIN, "profile": PROFILE,
        "plan": {str(k): v for k, v in PLAN.items()}, "plan_quotas": sorted({e.q for e in edges if e.id in PLAN.values()}),
        "menu_quotas": list(MENU),
        "overheads": {**TYPICAL, "join_ms": JOIN_MS},
        "source": {"codex": copies, "timing_rows": len(edges), "known_edges": sum(e.known for e in edges),
                   "compile": "decisions.compile_table(P, 'guard', 3, None, 0, allowed)"},
        "edges": [{"id": e.id, "i": e.i, "j": e.j, "q": e.q, "known": int(e.known), "expert": e.expert,
                   "joint": e.joint, "publish": e.publish, "tail": (e.tail or 0.0)} for e in edges],
        "allowed": {name: sorted(ids) for name, ids in allowed.items()},
        "tables": rows, "append": append_rules(by_key, allowed["menu"]),
        "note": ("Step 6.5: P = D = 180 ms, δ = 3 ms, the guard profile, m_E = 0, Codex's objective and compiler as Step 6.2's; "
                 "three tables over one edge list — quota (the plan's boundaries at 1, 2 and serial), menu (every edge at 1, 2 and "
                 "serial), fixedq (every edge at 2 and serial); the append rules R2 / R3 as Step 6.2's; the capture menu 1, 2"),
    }


# ---- 3. the policies' checks on the tables ------------------------------------------------------------------

def check(policy, step=0.25, top=40.0):
    """Over the six policies of the user's table on a grid of (prefix, d): what is launched with origin plan or replan
    is feasible at its delay and leaves a complete path (asserted); the forced and plan-over launches, the pauses and
    the quotas are counted; the binned table against exact dispatch — the status must agree (asserted)."""
    grid = [round(step * k, 6) for k in range(int(top / step) + 1)]
    allowed = {name: set(ids) for name, ids in policy.table["allowed"].items()}
    out = {}
    for label, (name, table, pausing, append) in POLICIES.items():
        launched = admitted = feasible = reachable = forced = over = 0
        quotas = set()
        pauses = {"DEFER_ONE_TICK": 0, "NO_REFRESH_PATH": 0, "EXPERT_AT_RISK": 0}
        prefixes = sorted(PLAN) if name in ("fixed", "quota") else range(online_policy.END)   # these two never leave the plan's prefixes
        for prefix in prefixes:
            for d in grid:
                dec = policy.decide(name, prefix, d)
                if dec["status"] == "RUN":
                    launched += 1
                    quotas.add(dec["edge"].q)
                    if dec["origin"] in ("plan", "replan"):
                        admitted += 1
                        feasible += policy.admitted(dec["edge"], d)
                        rest = schedule.plan(PERIOD, PROFILE, dec["edge"].j, margin=MARGIN, allowed=allowed[table] if table else allowed["menu"])
                        reachable += rest is not None
                    else:
                        forced += dec["origin"] == "forced"
                        over += dec["origin"] == "plan-over"
                else:
                    pauses[dec["status"]] = pauses.get(dec["status"], 0) + 1
        assert feasible == admitted, f"{label}: {admitted - feasible} admitted launch(es) fail a gate"
        assert reachable == admitted, f"{label}: {admitted - reachable} admitted launch(es) leave no complete path"
        assert quotas <= set(MENU) | {8}, f"{label} launches quota(s) {sorted(quotas - set(MENU) - {8})}: no captured graph"
        if pausing:
            assert pauses["DEFER_ONE_TICK"] > 0, f"{label}: a pausing policy that never defers on the grid"
        else:
            assert forced + over > 0, f"{label}: a policy that neither forces an edge nor runs the plan over"
        out[label] = {"policy": name, "table": table, "launched": launched, "admitted": admitted, "feasible": feasible,
                      "reachable": reachable, "forced": forced, "plan_over": over, "pauses": pauses, "quotas": sorted(quotas)}
    # the sticky rule: the original edge, admitted, is every policy's first choice
    for prefix in sorted(PLAN):
        for d in grid:
            if policy.admitted(policy.edges[policy.plan[prefix]], d):
                for label, (name, *_rest) in POLICIES.items():
                    dec = policy.decide(name, prefix, d)
                    assert dec["status"] == "RUN" and dec["edge"].id == policy.plan[prefix] and dec["origin"] == "plan", \
                        f"{label} {prefix} {d}: the admitted original edge is kept"
    # the binned tables against exact re-planning: the status must agree (admission is what safety rests on)
    binned = {}
    for name in SET_OF:
        same = edge_diff = status_diff = 0
        for prefix in range(online_policy.END):
            for d in grid:
                status, edge, _ = policy.lookup(name, prefix, d)
                exact_status, exact = schedule.dispatch(PERIOD, PROFILE, prefix, d, MARGIN, None, EXPERT_MARGIN, allowed[name])
                exact_edge = exact.edges[0] if exact is not None and exact.edges else None
                if status != exact_status:
                    status_diff += 1
                elif (edge.id if edge else None) != (exact_edge.id if exact_edge else None):
                    edge_diff += 1
                else:
                    same += 1
        assert status_diff == 0, f"the {name} table's status differs from exact dispatch at {status_diff} points"
        binned[name] = {"same": same, "other_edge": edge_diff, "other_status": status_diff}
    out["binned_vs_dispatch"] = binned
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="table_P180.json")
    opts = ap.parse_args()
    table = build()
    out = HERE / opts.out
    out.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote {out.name}: sha256 {sha256(out)}; {len(table['edges'])} edges; "
          + ", ".join(f"{name} table {sum(len(v) for v in rows.values())} rows" for name, rows in table["tables"].items())
          + f"; allowed { {name: len(ids) for name, ids in table['allowed'].items()} }; menu quotas {MENU}; "
          f"append rules { {m: len(d) for m, d in table['append'].items()} }", flush=True)
    policy = online_policy.Policy(table)
    checks = check(policy)
    for label, c in checks.items():
        print(f"  {label} {c}", flush=True)
    print(f"  the policies the file carries: {policy.policies}", flush=True)


if __name__ == "__main__":
    main()
