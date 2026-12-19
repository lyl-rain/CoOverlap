#!/usr/bin/env python3
"""on_windows_frozen.csv of Step 6.2 (results/20261216-step62-online): the windows of a round from the batch's fixed
conditions (on.py: P = 180 ms, 250 refreshes, lead-in 8, Expert gate 155-176 ms) and each cell's deterministic
expectation on the frozen table (on_tables.simulate: the steady-state refresh). Written on the Mac before the round
starts and hashed (on_frozen.sha256); the driver reads the file, never this script.
    make_windows.py r1            round 1: 0 / 2 / 5 / 10 / 15 / 20 ms x fixed / quota / layers / full, 24 windows, the
                                  policies rotated from one X to the next so that whatever drifts over the batch meets
                                  each policy in turn
    make_windows.py r2            round 2 (written after round 1 is read): 6 / 7 / 8 ms, one window a cell"""
import csv
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "pi05"))
import on_tables                               # noqa: E402
import online_policy                           # noqa: E402

import on                                       # noqa: E402

POLICIES = online_policy.POLICIES
ROUNDS = {"r1": on_tables.LOSSES}


def windows(group):
    policy = online_policy.Policy(json.loads((HERE / "online_table.json").read_text()))
    out = []
    for n, loss in enumerate(ROUNDS[group]):
        order = POLICIES[n % len(POLICIES):] + POLICIES[:n % len(POLICIES)]
        for name in order:
            r = on_tables.simulate(policy, name, float(loss))
            p0 = r["periods"][0]
            out.append({"window": f"s62-{name}-x{loss:g}-{group}", "group": group, "policy": name, "loss_ms": f"{loss:g}",
                        "budget_ms": f"{on.PERIOD:g}", "refreshes": on.REFRESHES, "lead_in": on.LEAD_IN, "release": "after",
                        "append": "none", "expert_lo": on.EXPERT_GATE[0], "expert_hi": on.EXPERT_GATE[1],
                        # the expectation on the frozen times (the steady-state refresh): what the window is read beside
                        "k_expected": r["k"], "first_decision": (p0["edge"].split("/")[1] + " " + p0["origin"][:2]) if p0["edge"] else p0["status"],
                        "kv_ready_ms": r["kv_ready_ms"], "first_action_ms": r["first_action_ms"],
                        "first_tick_expert_late": int(p0["expert_late"]), "first_tick_joint_late": int(p0["joint_late"]),
                        "expert_late_per_refresh": r["expert_late"], "joint_late_per_refresh": r["joint_late"], "pauses": r["pauses"]})
    return out


if __name__ == "__main__":
    group = sys.argv[1] if len(sys.argv) > 1 else "r1"
    rows = windows(group)
    path = HERE / ("on_windows_frozen.csv" if group == "r1" else f"on_windows_{group}.csv")
    old = [r for r in csv.DictReader(open(path))] if path.exists() and group != "r1" else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(old + rows)
    print(f"wrote {path.name}: {len(old) + len(rows)} windows")
    for r in rows:
        print(f"  {r['window']:22s} {r['policy']:7s} X {r['loss_ms']:>2s}  {r['first_decision']:14s} k {r['k_expected']}  KV ready {r['kv_ready_ms']}  "
              f"first action {r['first_action_ms']}  first tick late E/J {r['first_tick_expert_late']}/{r['first_tick_joint_late']}  "
              f"per refresh late E/J {r['expert_late_per_refresh']}/{r['joint_late_per_refresh']}  pauses {r['pauses']}")
