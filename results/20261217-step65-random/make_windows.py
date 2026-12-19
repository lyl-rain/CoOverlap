#!/usr/bin/env python3
"""Step 6.5's windows (results/20261217-step65-random): the user's four environments × the six policies of their table,
every window 250 refreshes over the same 8 lead-in periods, each environment one sequence file that its six windows
read — and, for each, what the sequence gives on the frozen times (on.expect: the loop as written on a virtual clock,
a fake replay whose period times are the table's).

    python3 -B make_windows.py            (in the batch folder, on the Mac) -> on_windows_frozen.csv

The order is the driver's: L0, L1, L2, L3; within an environment Fixed, Quota, Layers, Full-Q2, Full, Full+Return (the
user's table's order). The expectation columns are figures for the tables afterwards, not what the check holds a window
to: with a random sequence the measured paths are the table's at the measured delays, whatever they are.
"""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402

COLUMNS = ["window", "order", "group", "env", "label", "policy", "append", "overhead", "sequence", "loss_ms", "tick_loss", "budget_ms",
           "table", "release", "refreshes", "lead_in", "expert_lo", "expert_hi",
           "k_median", "k_hist", "within_four", "within_five", "first_expert_late", "expert_late", "joint_late", "pauses",
           "appended_layers", "completed", "unfinished", "kv_p50", "kv_p99", "action_p50", "action_p99"]


def windows():
    out = []
    order = 0
    for env in on.ENVIRONMENTS:
        for text, (policy, append) in on.POLICIES.items():
            order += 1
            out.append({"window": f"s65-{env}-{on.TAGS[text]}-r1", "order": order, "group": "r1", "env": env, "label": text,
                        "policy": policy, "append": append, "overhead": "1.0", "sequence": f"seq_{env}.txt", "loss_ms": "0",
                        "tick_loss": "", "budget_ms": "180", "table": on.DEFAULT_TABLE, "release": "after",
                        "refreshes": str(on.REFRESHES), "lead_in": str(on.LEAD_IN),
                        "expert_lo": str(on.EXPERT_GATE[0]), "expert_hi": str(on.EXPERT_GATE[1])})
    return out


def rows():
    out = windows()
    # the window list is read before the expectations are there: an empty file of the names lets on.window() find them
    target = HERE / "on_windows_frozen.csv"
    target.write_text(",".join(COLUMNS) + "\n" + "".join(",".join(str(w[c]) if c in w else "" for c in COLUMNS) + "\n" for w in out))
    for w in out:
        w.update(expectation_of(on.expect(w["window"])))
    return out


def expectation_of(e):
    """A window's figures from on.expect as the list's expectation columns (on_freeze.py checks the list against them)."""
    return {"k_median": f"{e['k_median']:.1f}", "k_hist": " ".join(f"{k}×{n}" for k, n in e["k"].items()),
            "within_four": f"{e['within_four_rate']:.1f}", "within_five": f"{e['within_five_rate']:.1f}",
            "first_expert_late": f"{e['first_tick']['expert_rate']:.1f}", "expert_late": f"{e['periods']['expert_rate']:.1f}",
            "joint_late": f"{e['periods']['joint_rate']:.1f}", "pauses": str(sum(e["pauses"].values())),
            "appended_layers": str(e["appended_layers"]), "completed": f"{e['completion_rate']:.1f}",
            "unfinished": str(e["refreshes_started"] - e["refreshes_completed"]),
            "kv_p50": f"{e['kv_ready_ms']['median']:.2f}" if e["kv_ready_ms"] else "",
            "kv_p99": f"{e['kv_ready_ms']['p99']:.2f}" if e["kv_ready_ms"] else "",
            "action_p50": f"{e['t_action_ms']['median']:.2f}" if e["t_action_ms"] else "",
            "action_p99": f"{e['t_action_ms']['p99']:.2f}" if e["t_action_ms"] else ""}


def main():
    out = rows()
    with open(HERE / "on_windows_frozen.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for w in out:
            writer.writerow({c: w.get(c, "") for c in COLUMNS})
    print(f"wrote on_windows_frozen.csv: {len(out)} windows")
    for w in out:
        print(f"  {w['window']:18s} {w['label']:11s} k 中位 {w['k_median']} [{w['k_hist']}]  按时四拍 {w['within_four']} %  按时五拍 {w['within_five']} %  "
              f"超期 {w['joint_late']} %  暂停 {w['pauses']}  追加 {w['appended_layers']}  KV {w['kv_p50']}  动作 {w['action_p50']}")


if __name__ == "__main__":
    main()
