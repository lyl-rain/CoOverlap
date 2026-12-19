#!/usr/bin/env python3
"""on_windows_frozen.csv of Step 6.4 (results/20261217-step64-quota): the user's first batch of 2026-12-17 ("第一批建议
只做六个窗口。E1 第二拍 20 ms；E2 第二、三拍各 20 ms；E3 第二、三拍各 8 ms。每组两种策略，每个窗口先做 50 次刷新。")
on Step 6.2's fixed conditions (P = D = 180 ms, lead-in 8, Expert gate 150-160 ms, single-layer sub-blocks, the SM
mask, the graphs of quotas 1 and 2 captured for both policies), each with its deterministic expectation on the frozen
table (on.simulate: the steady-state refresh). The two strategies (the user's "两种策略只改变是否允许选择 1/7 配额"):
    B      fixedq  the original edge while admitted, else fewer layers at 2/6, a serial period or a pause
    Full   dynq    the same with the quota-1 edges (1/7) added
Written on the Mac before the batch starts and hashed (on_frozen.sha256); the driver reads the file, never this script.

    order  window           exp  policy  tick-loss      what it is
      1    s64-E1-B-r1      E1   fixedq  2:20           one perturbed period: the control
      2    s64-E1-F-r1      E1   dynq    2:20
      3    s64-E2-B-r1      E2   fixedq  2:20,3:20      two perturbed periods: the core comparison
      4    s64-E2-F-r1      E2   dynq    2:20,3:20
      5    s64-E3-B-r1      E3   fixedq  2:8,3:8        the light perturbation: the control
      6    s64-E3-F-r1      E3   dynq    2:8,3:8
"""
import csv
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "pi05"))
import online_policy                           # noqa: E402
import on                                       # noqa: E402
import on_tables                                # noqa: E402

GROUP = "r1"
POLICY_OF = {"B": "fixedq", "F": "dynq"}
WINDOWS = (("E1", "B"), ("E1", "F"), ("E2", "B"), ("E2", "F"), ("E3", "B"), ("E3", "F"))
SMOKES = {"s64-E2-B-r1": 3, "s64-E2-F-r1": 3}     # the smoke stage: each policy's E2 path, three refreshes


def windows():
    out = []
    for order, (exp, side) in enumerate(WINDOWS, 1):
        policy_name = POLICY_OF[side]
        losses = on_tables.EXPERIMENTS[exp]
        table = json.loads((HERE / on.DEFAULT_TABLE).read_text())
        one = online_policy.Policy(table)
        assert one.period == one.deadline == 180.0 and policy_name in one.policies, "the table is not this batch's"
        r = on.simulate(one, policy_name, 0.0, tick_loss=losses)
        p0 = r["periods"][0]
        quotas_run = sorted({p["quota"] for p in r["periods"] if p["edge"]})
        out.append({"window": f"s64-{exp}-{side}-{GROUP}", "order": order, "group": GROUP, "exp": exp, "policy": policy_name,
                    "tick_loss": ",".join(f"{t}:{x:g}" for t, x in sorted(losses.items())), "loss_ms": "0", "budget_ms": "180",
                    "table": on.DEFAULT_TABLE, "append": "none", "overhead": 1.0,
                    "refreshes": on.REFRESHES, "lead_in": on.LEAD_IN, "release": "after",
                    "expert_lo": on.EXPERT_GATE[0], "expert_hi": on.EXPERT_GATE[1],
                    # the expectation on the frozen times (the steady-state refresh): what the window is read beside
                    "path": on.path_text(r), "k_expected": r["k"], "within_five": "是" if r["within_five"] else "否",
                    "first_decision": (p0["edge"].split("/")[1] + " " + p0["origin"][:2]) if p0["edge"] else p0["status"],
                    "quotas_run": ",".join(f"{q}/{8 - q}" if q != 8 else "串行" for q in quotas_run),
                    "pg_layers_by_tick": " | ".join(str(one.edges[p["edge"]].layers) if p["edge"] else p["status"] for p in r["periods"]),
                    "kv_ready_ms": r["kv_ready_ms"], "first_action_ms": r["first_action_ms"],
                    "first_tick_expert_late": int(p0["expert_late"]), "first_tick_joint_late": int(p0["joint_late"]),
                    "expert_late_per_refresh": r["expert_late"], "joint_late_per_refresh": r["joint_late"], "pauses": r["pauses"]})
    return out


if __name__ == "__main__":
    rows = windows()
    path = HERE / "on_windows_frozen.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.name}: {len(rows)} windows, sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:16]}")
    for r in rows:
        print(f"  {r['order']} {r['window']:14s} {r['exp']} {r['policy']:6s} --tick-loss {r['tick_loss']:9s} {r['path']:48s} k {r['k_expected']}  按时五拍 {r['within_five']}  "
              f"KV ready {r['kv_ready_ms']}  first action {r['first_action_ms']}  quotas {r['quotas_run']}")
