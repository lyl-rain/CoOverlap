#!/usr/bin/env python3
"""Step 6.5.2's windows (results/20261218-step652-l3): the user's repeat validation of the dynamic quota's own value
under L3 (their table of 2026-12-18: "轮次 扰动序列 策略 每窗刷新 — R2 原始序列 Full-Q2、Full 250；R3 新种子1 …；R4 新种子2 …；
R5 新种子3 …；共 8 个窗口 … 所有参数保持不变，两个策略交替运行"), every window 250 refreshes over the same 8 lead-in
periods, each round one sequence file that its two windows read — and, for each, what the sequence gives on the frozen
times (on.expect: the loop as written on a virtual clock, a fake replay whose period times are the table's).

    python3 -B make_windows.py            (in the batch folder, on the Mac) -> on_windows_frozen.csv

The order is the driver's: round by round, the two policies alternating — and the pair's order mirrored from one round
to the next (R2 Full-Q2 then Full — Step 6.5's own order on the same sequence; R3 Full then Full-Q2; R4 as R2; R5 as R3),
so that a board drifting steadily through the batch does not put its whole drift into one policy's side of every
difference. Everything else is Step 6.5's: P = D = 180 ms, X = 0, lead-in 8, the same table, the same captured quotas.
The three test windows (group "test") never run on the board: their stubs are what the check's row of every refresh's
work is tried against (a refresh given up after some layers, after an append, with nothing advanced).

The expectation columns are figures for the tables afterwards, not what the check holds a window to: with a random
sequence the measured paths are the table's at the measured delays, whatever they are.
"""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402

COLUMNS = ["window", "order", "group", "round", "env", "label", "policy", "append", "overhead", "sequence", "loss_ms", "tick_loss", "budget_ms",
           "table", "release", "refreshes", "lead_in", "expert_lo", "expert_hi",
           "k_median", "k_hist", "within_four", "within_five", "within_five_started", "first_expert_late", "expert_late", "joint_late", "pauses",
           "appended_layers", "completed", "unfinished", "kv_p50", "kv_p99", "action_p50", "action_p99",
           "kv_gap_median", "kv_gap_max", "span_s", "effective_per_s"]
# the board's windows: (the round, the policy's label) in the driver's order
ORDER = (("R2", "Full-Q2"), ("R2", "Full"), ("R3", "Full"), ("R3", "Full-Q2"), ("R4", "Full-Q2"), ("R4", "Full"), ("R5", "Full"), ("R5", "Full-Q2"))
SEQUENCE_OF = {"R2": "seq_L3.txt", "R3": "seq_R3.txt", "R4": "seq_R4.txt", "R5": "seq_R5.txt"}
# the test windows: (the window, the round's name, the policy, the append, the sequence)
TESTS = (("t652-abandon", "T1", "full", "none", "seq_T1.txt"), ("t652-abandon-append", "T2", "full", "R2", "seq_T2.txt"),
         ("t652-abandon-none", "T3", "full", "none", "seq_T3.txt"))


def windows():
    out, order = [], 0
    for round_, text in ORDER:
        policy, append = on.POLICIES[text]
        order += 1
        out.append({"window": f"s652-{round_}-{on.TAGS[text]}", "order": order, "group": on.FORMAL, "round": round_, "env": "L3", "label": text,
                    "policy": policy, "append": append, "overhead": "1.0", "sequence": SEQUENCE_OF[round_], "loss_ms": "0",
                    "tick_loss": "", "budget_ms": "180", "table": on.DEFAULT_TABLE, "release": "after",
                    "refreshes": str(on.REFRESHES), "lead_in": str(on.LEAD_IN),
                    "expert_lo": str(on.EXPERT_GATE[0]), "expert_hi": str(on.EXPERT_GATE[1])})
    for name, test, policy, append, sequence in TESTS:
        order += 100 if order < 100 else 1
        out.append({"window": name, "order": order, "group": on.TEST, "round": test, "env": "test", "label": on.POLICIES_INV[(policy, append)],
                    "policy": policy, "append": append, "overhead": "1.0", "sequence": sequence, "loss_ms": "0",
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
            "within_five_started": f"{e['within_five_of_started']:.1f}",
            "first_expert_late": f"{e['first_tick']['expert_rate']:.1f}", "expert_late": f"{e['periods']['expert_rate']:.1f}",
            "joint_late": f"{e['periods']['joint_rate']:.1f}", "pauses": str(sum(e["pauses"].values())),
            "appended_layers": str(e["appended_layers"]), "completed": f"{e['completion_rate']:.1f}",
            "unfinished": str(e["refreshes_started"] - e["refreshes_completed"]),
            "kv_p50": f"{e['kv_ready_ms']['median']:.2f}" if e["kv_ready_ms"] else "",
            "kv_p99": f"{e['kv_ready_ms']['p99']:.2f}" if e["kv_ready_ms"] else "",
            "action_p50": f"{e['t_action_ms']['median']:.2f}" if e["t_action_ms"] else "",
            "action_p99": f"{e['t_action_ms']['p99']:.2f}" if e["t_action_ms"] else "",
            "kv_gap_median": f"{e['kv_gap_ms']['median']:.2f}" if e["kv_gap_ms"] else "",
            "kv_gap_max": f"{e['kv_gap_ms']['max']:.2f}" if e["kv_gap_ms"] else "",
            "span_s": f"{e['window_span_s']:.2f}" if e["window_span_s"] else "",
            "effective_per_s": f"{e['effective_per_s']:.3f}" if e["effective_per_s"] else ""}


def main():
    out = rows()
    with open(HERE / "on_windows_frozen.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for w in out:
            writer.writerow({c: w.get(c, "") for c in COLUMNS})
    print(f"wrote on_windows_frozen.csv: {len(out)} windows")
    for w in out:
        print(f"  {w['window']:22s} {w['group']:4s} {w['round']:2s} {w['label']:11s} k 中位 {w['k_median']} [{w['k_hist']}]  按时五拍 {w['within_five']} %（启动口径 {w['within_five_started']}）"
              f"  超期 {w['joint_late']} %  暂停 {w['pauses']}  未完成 {w['unfinished']}  KV {w['kv_p50']}  动作 {w['action_p50']}  KV 间隔 {w['kv_gap_median']}/{w['kv_gap_max']}  {w['span_s']} s  {w['effective_per_s']} /s")


if __name__ == "__main__":
    main()
