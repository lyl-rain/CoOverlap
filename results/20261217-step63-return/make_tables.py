#!/usr/bin/env python3
"""Step 6.3's decision tables (results/20261217-step63-return): Step 6.2's compiler (on_tables.py, round 1's file, on codex/'s
frozen copies of Codex's scheduler) with the period replaced — the guard profile (the five fits' maximum), δ = 3 ms, D = P,
m_E = 0, as in Step 6.2; nothing of the performance model, the objective or the margin is changed (the user's rule of
2026-12-16). The capture menu is 1, 2, 3: Step 6.2's 1, 2 and the 3 of the static three-period plan.

    table_P190.json       P = 190 ms, the original plan SigLIP+2 | 6 | 6 | 4 at 2/6 — the windows R0 / R2 / R3 at 190 ms
    table_P200.json       P = 200 ms, the same plan — R0 / R2 at 200 ms
    table_P200_k3D.json   P = 200 ms, the same edges, times and append rules, the plan replaced by the static three-period
                          one of Step 6.1 (k3_D): SigLIP+2 | 8 | 8 at 2/3/3 — the same-budget optimised static control

    python3 -B make_tables.py          (in the batch folder, on the Mac; prints each table's sha256 and what its plan admits)
The tables' "step" field says 6.3; their "source" is what on_tables.build writes.
"""
import copy
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "pi05"))
import on_tables                               # noqa: E402
import online_policy                           # noqa: E402

MENU = (1, 2, 3)
PLAN_A = {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"}
PLAN_K3D = {0: "0-3/SigLIP+2/2/Fixed", 3: "3-11/8/3/Fixed", 11: "11-19/8/3/Fixed"}
FILES = (("table_P190.json", 190, PLAN_A), ("table_P200.json", 200, PLAN_A), ("table_P200_k3D.json", 200, PLAN_K3D))


def table_at(period, menu=MENU):
    """Step 6.2's compiler with PERIOD replaced -> the table as on_tables.build returns it."""
    saved = on_tables.PERIOD
    on_tables.PERIOD = float(period)
    try:
        return on_tables.build(menu)[0]
    finally:
        on_tables.PERIOD = saved


def tables():
    """The three tables as the batch freezes them."""
    out = {}
    for name, period, plan in FILES:
        table = table_at(period)
        if plan is PLAN_K3D:
            edges = {e["id"] for e in table["edges"]}
            missing = [e for e in plan.values() if e not in edges]
            assert not missing, f"timing.csv has no edges {missing}"
            table = copy.deepcopy(table)
            table["plan"] = {str(k): v for k, v in plan.items()}
            table["plan_quotas"] = sorted({int(e.split("/")[2]) for e in plan.values()})
        else:
            assert table["plan"] == {str(k): v for k, v in plan.items()}, "the compiler's plan is not this batch's"
        table["step"] = "6.3"
        table["note"] = (f"Step 6.3: Step 6.2's compiler with P = D = {period} ms, the capture menu {list(MENU)}; the plan "
                         + ("is the original one" if plan is PLAN_A else "is the static three-period one (k3_D, Step 6.1)"))
        out[name] = table
    return out


def text(table):
    return json.dumps(table, indent=1) + "\n"


if __name__ == "__main__":
    for name, table in tables().items():
        path = HERE / name
        path.write_text(text(table))
        one = online_policy.Policy(table)
        plan = [one.edges[one.plan[p]] for p in sorted(one.plan)]
        print(f"{name}: sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:16]}; P = {one.period:g}, δ = {one.margin:g} ms; "
              f"{len(one.edges)} edges; menu {one.menu}; plan quotas {one.plan_quotas}; append rules R2 {len(table['append']['R2'])} prefixes, "
              f"R3 {len(table['append']['R3'])} prefixes")
        for e in plan:
            dec = one.decide("fixed", e.i, 0.0)
            print(f"    {e.label} @{e.q}/{8 - e.q}: E {e.expert:.2f} J {e.joint:.2f} -> {dec['status']} ({dec['origin']})")
