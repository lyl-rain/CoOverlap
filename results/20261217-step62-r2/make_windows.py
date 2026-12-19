#!/usr/bin/env python3
"""on_windows_frozen.csv of Step 6.2's second round (results/20261217-step62-r2): the 36 windows of the review's
proposal (round2-proposal.csv: Codex's copy of 2026-12-16 23:42, sha256 c7475257…), in its order — the policies
alternating — on the fixed conditions of round 1 (on.py, byte for byte round 1's: P = 180 ms, 250 refreshes,
lead-in 8, Expert gate 150-160 ms) and the decision table of round 1 (online_table.json, byte for byte round 1's
frozen table, sha256 38af452e…), each with its deterministic expectation on that table (on_tables.simulate: the
steady-state refresh). Written on the Mac before the round starts and hashed (on_frozen.sha256); the driver reads
the file, never this script.

    the proposal's row                   the window's name
    policy, loss_ms, repeat              s62-<policy>-x<X>-r2p<repeat>
    repeat 1                             a cell round 1 did not measure (X = 6 / 7 / 8 / 9 / 11): its first window
    repeat 2, 3                          a cell round 1 measured once: round 1's window s62-<policy>-x<X>-r1 is its
                                         replicate 1 (the column round1 names it)

Every row's nominal first decision at d = X (the proposal's last two columns) is checked against what the frozen
table's policy decides there; a row that does not agree stops the script — the table is the authority, the
proposal is a proposal.
"""
import csv
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "pi05"))
import on_tables                               # noqa: E402
import online_policy                           # noqa: E402

import on                                       # noqa: E402

GROUP = "r2"
PROPOSAL = HERE / "round2-proposal.csv"
PROPOSAL_SHA256 = "c747525747bd4a59cfcc1fc67812b3a1506e9639b1cfe29950f27fe153dc0314"
TABLE_SHA256 = "38af452e262ef527842207fdc94b3a8ef4cc191290855a968f8d72a380cb2136"
ROUND1 = HERE.parent / "20261216-step62-online" / "on_windows_frozen.csv"   # round 1's frozen list, read


def windows():
    """The proposal's windows in its order, each with its expectation on the frozen table."""
    got = hashlib.sha256((HERE / "online_table.json").read_bytes()).hexdigest()
    if got != TABLE_SHA256:
        raise SystemExit(f"online_table.json is sha256 {got}, not round 1's frozen table {TABLE_SHA256}")
    got = hashlib.sha256(PROPOSAL.read_bytes()).hexdigest()
    if got != PROPOSAL_SHA256:
        raise SystemExit(f"round2-proposal.csv is sha256 {got}, not the proposal this batch was built from")
    policy = online_policy.Policy(json.loads((HERE / "online_table.json").read_text()))
    first = {}
    if ROUND1.exists():
        for w in csv.DictReader(open(ROUND1)):
            first[(w["policy"], w["loss_ms"])] = w["window"]
    out = []
    for row in csv.DictReader(open(PROPOSAL)):
        loss, name, repeat = float(row["loss_ms"]), row["policy"], int(row["repeat"])
        if (row["period_ms"], row["refreshes"], row["release"], row["append"]) != ("180", "250", "after", "none"):
            raise SystemExit(f"the proposal's row {row['order']} is not this batch's fixed condition: {row}")
        if name not in online_policy.POLICIES:
            raise SystemExit(f"the proposal's row {row['order']} names the policy {name}")
        dec = policy.decide(name, 0, loss)          # the nominal first decision at d = X exactly
        nominal = dec["edge"].id if dec["edge"] else dec["status"]
        if (nominal, dec["origin"]) != (row["nominal_first_at_d_eq_X"], row["origin"]):
            raise SystemExit(f"the proposal's row {row['order']} ({name} at X = {loss:g}) says the first decision is "
                             f"{row['nominal_first_at_d_eq_X']} ({row['origin']}); the frozen table gives {nominal} ({dec['origin']})")
        r = on_tables.simulate(policy, name, loss)
        p0 = r["periods"][0]
        seen = first.get((name, f"{loss:g}"), "")
        if bool(seen) != (repeat > 1):
            raise SystemExit(f"the proposal's row {row['order']} is repeat {repeat} of {name} at X = {loss:g}, but round 1 "
                             f"{'measured' if seen else 'did not measure'} that cell")
        out.append({"window": f"s62-{name}-x{loss:g}-{GROUP}p{repeat}", "order": row["order"], "group": GROUP, "repeat": repeat,
                    "round1": seen, "policy": name, "loss_ms": f"{loss:g}",
                    "budget_ms": f"{on.PERIOD:g}", "refreshes": on.REFRESHES, "lead_in": on.LEAD_IN, "release": "after",
                    "append": "none", "expert_lo": on.EXPERT_GATE[0], "expert_hi": on.EXPERT_GATE[1], "nominal": nominal,
                    # the expectation on the frozen times (the steady-state refresh): what the window is read beside
                    "k_expected": r["k"], "first_decision": (p0["edge"].split("/")[1] + " " + p0["origin"][:2]) if p0["edge"] else p0["status"],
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
        print(f"  {r['order']:>2s} {r['window']:22s} {r['policy']:7s} X {r['loss_ms']:>2s}  {r['first_decision']:14s} k {r['k_expected']}  KV ready {r['kv_ready_ms']}  "
              f"first action {r['first_action_ms']}  first tick late E/J {r['first_tick_expert_late']}/{r['first_tick_joint_late']}  "
              f"per refresh late E/J {r['expert_late_per_refresh']}/{r['joint_late_per_refresh']}  pauses {r['pauses']}")
