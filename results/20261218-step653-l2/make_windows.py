#!/usr/bin/env python3
"""Step 6.5.3's windows (results/20261218-step653-l2): the user's L2 validation of 2026-12-18 — "扰动类型 每拍独立均匀随机
0–20 ms；随机种子 20261224、20261225、20261226；策略 Full-Q2、Full；周期预算 180 ms；安全余量 3 ms；性能模型 原五模型 guard；
每窗刷新数 250；预热周期 8；机会式追加 关闭；窗口数量 6 … 两个策略交替执行，全部保持现有调度逻辑" — every window 250
refreshes over the same 8 lead-in periods, each round one new sequence file that its two windows read — and, for each,
what the sequence gives on the frozen times (on.expect: the loop as written on a virtual clock, a fake replay whose period
times are the table's).

    python3 -B make_windows.py            (in the batch folder, on the Mac) -> on_windows_frozen.csv

The order is the driver's: round by round, the two policies alternating — and the pair's order mirrored from one round
to the next (N1 Full-Q2 then Full; N2 Full then Full-Q2; N3 as N1), as Step 6.5.2's was, so that a board drifting
steadily through the batch does not put its whole drift into one policy's side of every difference. Everything else is
Step 6.5.2's: P = D = 180 ms, X = 0, lead-in 8, the same table, the same captured quotas, no append.
The three test windows (group "test") never run on the board: their stubs are what the check's row of every refresh's
work is tried against (a refresh given up after some layers, after an append, with nothing advanced).

The expectation columns are figures for the tables afterwards, not what the check holds a window to: with a random
sequence the measured paths are the table's at the measured delays, whatever they are. They carry what the user asked to
see beside the measured figures: the first action's mean, p95 and p99; the refreshes completed in the first 180 s and the
ones on time within five among them; the longest run of pauses; the layers the given-up refreshes computed.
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
           "appended_layers", "completed", "unfinished", "unfinished_layers", "kv_p50", "kv_p99", "action_p50", "action_p99",
           "action_mean", "action_p95", "in_180s_completed", "in_180s_ontime_five", "longest_pause_run",
           "kv_gap_median", "kv_gap_max", "span_s", "effective_per_s"]
# the board's windows: (the round, the policy's label) in the driver's order
ORDER = (("N1", "Full-Q2"), ("N1", "Full"), ("N2", "Full"), ("N2", "Full-Q2"), ("N3", "Full-Q2"), ("N3", "Full"))
SEQUENCE_OF = {"N1": "seq_N1.txt", "N2": "seq_N2.txt", "N3": "seq_N3.txt"}
# the test windows: (the window, the round's name, the policy, the append, the sequence)
TESTS = (("t653-abandon", "T1", "full", "none", "seq_T1.txt"), ("t653-abandon-append", "T2", "full", "R2", "seq_T2.txt"),
         ("t653-abandon-none", "T3", "full", "none", "seq_T3.txt"))
BASE_COLUMNS = 19                                      # the columns before the expectations: the window's own, through expert_hi
assert COLUMNS[:BASE_COLUMNS] == ["window", "order", "group", "round", "env", "label", "policy", "append", "overhead", "sequence", "loss_ms", "tick_loss",
                                   "budget_ms", "table", "release", "refreshes", "lead_in", "expert_lo", "expert_hi"]


def windows():
    out, order = [], 0
    for round_, text in ORDER:
        policy, append = on.POLICIES[text]
        order += 1
        out.append({"window": f"s653-{round_}-{on.TAGS[text]}", "order": order, "group": on.FORMAL, "round": round_, "env": "L2", "label": text,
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
    d = lambda x, k: f"{x[k]:.2f}" if x else ""   # noqa: E731
    return {"k_median": f"{e['k_median']:.1f}", "k_hist": " ".join(f"{k}×{n}" for k, n in e["k"].items()),
            "within_four": f"{e['within_four_rate']:.1f}", "within_five": f"{e['within_five_rate']:.1f}",
            "within_five_started": f"{e['within_five_of_started']:.1f}",
            "first_expert_late": f"{e['first_tick']['expert_rate']:.1f}", "expert_late": f"{e['periods']['expert_rate']:.1f}",
            "joint_late": f"{e['periods']['joint_rate']:.1f}", "pauses": str(sum(e["pauses"].values())),
            "appended_layers": str(e["appended_layers"]), "completed": f"{e['completion_rate']:.1f}",
            "unfinished": str(e["refreshes_started"] - e["refreshes_completed"]),
            "unfinished_layers": "+".join(str(x) for x in e["unfinished_layers"]),
            "kv_p50": d(e["kv_ready_ms"], "median"), "kv_p99": d(e["kv_ready_ms"], "p99"),
            "action_p50": d(e["t_action_ms"], "median"), "action_p99": d(e["t_action_ms"], "p99"),
            "action_mean": d(e["t_action_ms"], "mean"), "action_p95": d(e["t_action_ms"], "p95"),
            "in_180s_completed": str(e["in_180s_completed"]), "in_180s_ontime_five": str(e["in_180s_ontime_five"]),
            "longest_pause_run": str(e["longest_pause_run"]),
            "kv_gap_median": d(e["kv_gap_ms"], "median"), "kv_gap_max": d(e["kv_gap_ms"], "max"),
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
        e = w
        print(f"  {w['window']:22s} {w['group']:4s} {w['round']:2s} {w['label']:11s} k 中位 {e['k_median']} [{e['k_hist']}]  按时五拍 {e['within_five']} %（启动口径 {e['within_five_started']}）"
              f"  超期 {e['joint_late']} %  暂停 {e['pauses']}  启动/完成 {e['completed']} % 未完成 {e['unfinished']}（层 {e['unfinished_layers'] or '—'}）"
              f"  KV {e['kv_p50']}  动作 中位 {e['action_p50']} 均值 {e['action_mean']} p95 {e['action_p95']}  前 180 s {e['in_180s_completed']} / 按时五拍 {e['in_180s_ontime_five']}"
              f"  最长暂停段 {e['longest_pause_run']}  KV 间隔 {e['kv_gap_median']}/{e['kv_gap_max']}  {e['span_s']} s  {e['effective_per_s']} /s")


if __name__ == "__main__":
    main()
