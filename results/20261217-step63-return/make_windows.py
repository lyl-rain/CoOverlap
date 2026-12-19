#!/usr/bin/env python3
"""on_windows_frozen.csv of Step 6.3 (results/20261217-step63-return): the six windows of the user's configuration of
2026-12-16 ("正式配置建议共6窗：190 ms，X=0，R0/R2/R3。200 ms，X=0，R0/R2/静态三拍k3_D。静态三拍为SigLIP+2|8|8，配额2/3/3。
统一执行粒度，使用同预算优化静态方案做对照。") on Step 6.2's fixed conditions (P a window's, 250 refreshes, lead-in 8,
Expert gate 150-160 ms, single-layer sub-blocks, the SM mask), each with its deterministic expectation on its frozen
table (on.simulate: the steady-state refresh). Written on the Mac before the batch starts and hashed
(on_frozen.sha256); the driver reads the file, never this script.

    order  window                 P      policy  append  what it is
      1    s63-R0-P190-r1        190    full    none    no return: the plan's four periods
      2    s63-R2-P190-r1        190    full    R2      after both sides are done, as many full-GPU layers as fit
      3    s63-R3-P190-r1        190    full    R3      the same, only when it shortens the rest of the refresh
      4    s63-R0-P200-r1        200    full    none
      5    s63-R2-P200-r1        200    full    R2
      6    s63-k3D-P200-r1       200    fixed   none    the static three-period plan SigLIP+2 | 8 | 8 at 2/3/3 (table_P200_k3D.json)
The append's own overhead h in the decisions is the window's `overhead` (the executor's --append-overhead): 1.0 ms,
the value the screening and the executor's default use, until the board's smoke measures it (the user's rule: the smoke
and the measurement before the formal run). R1 (a planned return) is not implemented and not in the configuration.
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

GROUP = "r1"
H = 1.0          # the append's own overhead in the decisions, ms (the executor's --append-overhead default)
WINDOWS = (("R0", 190, "full", "none", "table_P190.json"), ("R2", 190, "full", "R2", "table_P190.json"),
           ("R3", 190, "full", "R3", "table_P190.json"), ("R0", 200, "full", "none", "table_P200.json"),
           ("R2", 200, "full", "R2", "table_P200.json"), ("k3D", 200, "fixed", "none", "table_P200_k3D.json"))


def windows():
    out = []
    for order, (mode, period, policy, append, table_file) in enumerate(WINDOWS, 1):
        one = online_policy.Policy(json.loads((HERE / table_file).read_text()))
        assert one.period == one.deadline == float(period), f"{table_file} is not compiled for P = D = {period}"
        r = on.simulate(one, policy, 0.0, append=append, overhead=H)
        p0 = r["periods"][0]
        path_edges = " | ".join((p["edge"].split("/")[1] if p["edge"] else p["status"]) + (f"[+{p['appended']}]" if p["appended"] else "")
                               for p in r["periods"])
        out.append({"window": f"s63-{mode}-P{period}-{GROUP}", "order": order, "group": GROUP, "mode": mode, "policy": policy,
                    "loss_ms": "0", "budget_ms": f"{period}", "table": table_file, "append": append, "overhead": H,
                    "refreshes": on.REFRESHES, "lead_in": on.LEAD_IN, "release": "after",
                    "expert_lo": on.EXPERT_GATE[0], "expert_hi": on.EXPERT_GATE[1],
                    # the expectation on the frozen times (the steady-state refresh): what the window is read beside
                    "path": path_edges, "k_expected": r["k"], "first_decision": (p0["edge"].split("/")[1] + " " + p0["origin"][:2]) if p0["edge"] else p0["status"],
                    "appended_per_refresh": sum(p["appended"] for p in r["periods"]),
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
        print(f"  {r['order']} {r['window']:18s} P {r['budget_ms']} {r['policy']:5s} {r['append']:4s}  {r['path']:40s} k {r['k_expected']}  KV ready {r['kv_ready_ms']}  "
              f"first action {r['first_action_ms']}  late E/J {r['expert_late_per_refresh']}/{r['joint_late_per_refresh']}  appended/refresh {r['appended_per_refresh']}")
