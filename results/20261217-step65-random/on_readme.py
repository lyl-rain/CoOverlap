#!/usr/bin/env python3
"""Step 6.5's README tables from on_results_a1.csv (results/20261217-step65-random): one table an environment, a policy a row —
so that no number in README.txt is typed by hand.

    python3 -B on_readme.py [on_results_a1.csv]        (default: beside this script)  ->  stdout

Reads on_table_a1.py's on_results_a1.csv (every row a window with a reading: check PASS or PASS(A1)) and the frozen window
list (on_windows_frozen.csv: the unfinished refreshes expected on the frozen times). Stdlib only.
"""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
LABELS = ("Fixed", "Quota", "Layers", "Full-Q2", "Full", "Full+Return")
ENVS = {"L0": "L0（无扰动）", "L1": "L1（每拍随机损失 0–10 ms）", "L2": "L2（每拍随机损失 0–20 ms）", "L3": "L3（连续 2–4 拍各损失 20 ms 的突发，间隔 2–10 拍）"}


def pair(value, expected, digits=1):
    """Measured (expected); the parentheses left out when there is no expectation."""
    v = f"{float(value):.{digits}f}" if value not in ("", None) else "—"
    e = f"{float(expected):.{digits}f}" if expected not in ("", None) else None
    return f"{v}（{e}）" if e is not None else v


def main():
    source = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "on_results_a1.csv"
    rows = {(r["env"], r["label"]): r for r in csv.DictReader(open(source))}
    expected_unfinished = {}
    for w in csv.DictReader(open(HERE / "on_windows_frozen.csv")):
        expected_unfinished[(w["env"], w["label"])] = w.get("unfinished", "")
    for env, title in ENVS.items():
        print(f"{title}   ＊ = 按修正 A1 读取；括号里 = 冻结时间上的预期")
        print("  策略          k 中位    按时五拍且零违约 %  联合违约 %   首拍 Expert 违约 %  全部 Expert 违约 %  暂停      未完成   追加层      "
              "KV 就绪 中位/p99 ms（预期）        首个动作 中位/p99 ms（预期）      继承积压 中位   最小联合余量")
        for label in LABELS:
            r = rows.get((env, label))
            if r is None:
                print(f"  {label:12s}  —（没有读数）")
                continue
            mark = "＊" if r["check"] == "PASS(A1)" else " "
            unfinished = r.get("unfinished", "")
            exp_un = expected_unfinished.get((env, label), "")
            print(f"  {label:12s}{mark} {pair(r['k_median'], r['exp_k_median'], 0):8s}   {pair(r['within_five_pct'], r['exp_within_five_pct']):16s}     "
                  f"{pair(r['joint_late_pct'], r['exp_joint_late_pct']):14s} {pair(r['first_expert_late_pct'], ''):14s}       "
                  f"{pair(r['expert_late_pct'], r['exp_expert_late_pct']):14s}    {pair(r['pauses'], r['exp_pauses'], 0):8s}  "
                  f"{unfinished if unfinished else '0'}{'（' + exp_un + '）' if exp_un != '' else '':6s}   {pair(r['appended_layers'], r['exp_appended_layers'], 0):8s}    "
                  f"{pair(r['kv_p50_ms'], r['exp_kv_p50_ms'], 2)} / {r['kv_p99_ms']:7s}      {pair(r['action_p50_ms'], r['exp_action_p50_ms'], 2)} / {r['action_p99_ms']:7s}      "
                  f"{r['inherited_p50_ms']:8s}      {r['min_joint_margin_ms']}")
        print("  k 的分布（实测；冻结时间上）：")
        for label in LABELS:
            r = rows.get((env, label))
            if r is not None:
                print(f"    {label:12s}  {r['k_hist']}")
        print()


if __name__ == "__main__":
    main()
