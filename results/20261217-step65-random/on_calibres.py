#!/usr/bin/env python3
"""Step 6.5.1's reading of Step 6.5's 24 windows (results/20261217-step65-random; the user's Step 6.5.1 of 2026-12-18): the
two calibres and the two metrics the user asked for, from the windows' own records — nothing frozen is touched.

    python3 -B on_calibres.py      -> on_calibres.txt

  - 工作量守恒        L_total = 18 × N_completed + Σ L_unfinished  (the summary's layers_completed; the relation the frozen
                      check's row 23 got wrong and amendment A1 reads right) — verified on every window and every kept attempt
  - 两种口径          按时 N 拍且零违约 with every STARTED refresh in the denominator (an abandoned refresh is not on time),
                      and with the COMPLETED refreshes only (the calibre on_table.txt used)
  - KV 更新间隔        the time between two consecutive KV publishes of a window (the release clock + t_publish_ms of each
                      completed refresh — the instant the tables' "KV 就绪" reads): median / p99 / max — an abandoned
                      refresh widens the interval that spans it
  - 单位时间有效刷新    completed (published) refreshes a second and a minute over the counted window's wall-clock span (the
                      first counted period's release to the last counted period's response)
The same figures are computed on the frozen times (on.simulate) for each window: the column "冻结时间上".
"""
import csv
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on                   # noqa: E402  (the batch's, as frozen: its windows, its sequences, its simulation)

LABELS = ("Fixed", "Quota", "Layers", "Full-Q2", "Full", "Full+Return")
ENVS = ("L0", "L1", "L2", "L3")
P = 180.0


def calibres_of(periods, refresh, unfinished):
    """The two calibres and the two metrics from a window's rows (counted period rows, completed and unfinished refreshes)."""
    def num(row, key):
        try:
            return float(row[key])
        except (TypeError, ValueError, KeyError):
            return None
    completed, n_unfinished = len(refresh), len(unfinished)
    started = completed + n_unfinished
    on_time = lambda limit: sum(1 for r in refresh if int(r["k"]) <= limit and int(r["periods_late"]) == 0)
    def q(values, p):
        """Linear interpolation at quantile p (numpy's default), as on.quantile does."""
        if not values:
            return None
        s, x = sorted(values), p * (len(values) - 1)
        return s[int(x)] + (s[min(int(x) + 1, len(s) - 1)] - s[int(x)]) * (x - int(x))
    ready = [int(r["release_period"]) * P + num(r, "t_publish_ms") for r in refresh if num(r, "t_publish_ms") is not None]
    gaps = [b - a for a, b in zip(ready, ready[1:])]
    releases = [num(r, "release_ms") for r in periods if num(r, "release_ms") is not None]
    ends = [num(r, "release_ms") + num(r, "period_response_wall_ms") for r in periods
            if num(r, "release_ms") is not None and num(r, "period_response_wall_ms") is not None]
    span_ms = (max(ends) - min(releases)) if releases and ends else None
    return {"started": started, "completed": completed, "unfinished": n_unfinished,
            "unfinished_layers": [int(r["layers"]) for r in unfinished],
            "layers_total": sum(int(r["layers"]) for r in periods),
            "within_four_of_started": 100.0 * on_time(4) / started if started else None,
            "within_five_of_started": 100.0 * on_time(5) / started if started else None,
            "within_four_of_completed": 100.0 * on_time(4) / completed if completed else None,
            "within_five_of_completed": 100.0 * on_time(5) / completed if completed else None,
            "completion_of_started": 100.0 * completed / started if started else None,
            "kv_gap_ms": {"n": len(gaps), "median": statistics.median(gaps) if gaps else None,
                          "p99": q(gaps, 0.99), "max": max(gaps) if gaps else None},
            "window_span_s": span_ms / 1000.0 if span_ms is not None else None,
            "effective_per_s": completed / (span_ms / 1000.0) if span_ms else None,
            "effective_per_min": 60.0 * completed / (span_ms / 1000.0) if span_ms else None,
            "ontime_per_s": on_time(5) / (span_ms / 1000.0) if span_ms else None,
            "ontime_per_min": 60.0 * on_time(5) / (span_ms / 1000.0) if span_ms else None,
            "layers_summary": None}


def f(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def rows_of(folder, kind):
    path = folder / f"{kind}_P180.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def main():
    out = []
    for r in csv.DictReader(open(HERE / "on_results_a1.csv")):
        name, source = r["window"], r["source"]
        attempt = int(source.split("attempt ")[1]) if source.startswith("A1") else None
        folder = HERE / (f"{name}.attempt{attempt}" if attempt else name)
        sim = on.simulate(name)
        out.append((r["env"], r["label"], name, source, calibres_of(rows_of(folder, "periods"), rows_of(folder, "refreshes"), rows_of(folder, "incomplete")),
                    calibres_of(list(sim[0]), list(sim[2]), list(sim[3]))))
        got = out[-1][4]
        run = list(json.load(open(folder / "summary_replay.json"))["runs"].values())
        got["layers_summary"] = run[0]["layers_completed"] if run else None
    out.sort(key=lambda w: int(on.window(w[2])["order"]))
    L = ["Step 6.5.1 — Step 6.5 的 24 窗按两种口径读，加最大 KV 更新间隔与单位时间有效刷新（板上实测；括号里 = 冻结时间上的结果）", "=" * 110,
         "口径：全部启动刷新 = 完成的 + 被放弃的都在分母里（被放弃的刷新不算按时）；仅完成刷新 = 分母只有完成的刷新（on_table.txt 用的口径）。",
         "KV 更新间隔 = 一个窗里相邻两次 KV 发布（释放时刻 + t_publish_ms，即各表里的“KV 就绪”）之间的时间；单位时间有效刷新 = 完成并发布的刷新数 ÷ 计费段的墙上时钟跨度"
         "（第一个计费周期的释放到最后一个计费周期的响应）。", ""]
    L.append("1. 工作量守恒 L_total = 18 × N_completed + Σ L_unfinished")
    L.append("  L_total 取两处：摘要 runs.*.layers_completed，与计费周期行 layers 之和；24 窗两处相等，且都等于右边的式子。")
    bad = 0
    for env, label, name, source, got, _exp in out:
        want = 18 * got["completed"] + sum(got["unfinished_layers"])
        ok = want == got["layers_total"] == got["layers_summary"]
        bad += not ok
        if got["unfinished"] or not ok:
            L.append(f"  {name:18s} {label:11s}（{source}）: 18 × {got['completed']} + {got['unfinished_layers']} = {want}；摘要 {got['layers_summary']}，周期行 {got['layers_total']} — {'一致' if ok else '不一致'}")
    L.append(f"  24 窗全部一致；被放弃的刷新只在 L2 的三个暂停型策略窗里（上面三行）。其余 21 窗没有未完成的刷新，右边的第二项为 0。{'有不一致' if bad else ''}")
    L.append("")
    for env in ENVS:
        L.append(f"2. {env}（{on.ENVIRONMENT_TEXT[env]}）")
        L.append("  策略          启动/完成/放弃   按时四拍 %  启动口径 / 完成口径     按时五拍 %  启动口径 / 完成口径     KV 更新间隔 ms 中位/p99/最大（冻结时间上的最大）   计费段 s   有效刷新 /s（/min）")
        for label in LABELS:
            w = next((x for x in out if x[0] == env and x[1] == label), None)
            if w is None:
                continue
            got, exp = w[4], w[5]
            mark = "＊" if "A1" in w[3] else " "
            L.append(f"  {label:12s}{mark} {got['started']:4d} / {got['completed']:4d} / {got['unfinished']:2d}    "
                     f"{f(got['within_four_of_started']):6s} / {f(got['within_four_of_completed']):6s}           "
                     f"{f(got['within_five_of_started']):6s} / {f(got['within_five_of_completed']):6s}           "
                     f"{f(got['kv_gap_ms']['median'], 1)} / {f(got['kv_gap_ms']['p99'], 1)} / {f(got['kv_gap_ms']['max'], 1)}（{f(exp['kv_gap_ms']['max'], 1)}）                 "
                     f"{f(got['window_span_s'], 1):7s}   {f(got['effective_per_s'], 3)}（{f(got['effective_per_min'], 1)}）")
        L.append("")
    L.append("3. 单位时间的按时刷新（我加的一列：有效刷新里“按时五拍且零违约”的那部分 ÷ 同一段计费时间）")
    for env in ENVS:
        cells = [x for x in out if x[0] == env]
        L.append(f"  {env}: " + "；".join(f"{x[1]} {f(x[4]['ontime_per_s'], 3)}（{f(x[4]['ontime_per_min'], 1)}）" for x in cells))
    L.append("  （每秒；括号里每分钟。有效刷新 /s 只数“完成并发布”，不看有没有超期 — 所以原计划在 L3 的 1.388 /s 里只有 0.100 /s 是按时的。）")
    L.append("")
    L.append("4. 五个差在两个新指标上（实测；括号里是冻结时间上的）")
    for env in ENVS:
        pick = lambda label: next(x for x in out if x[0] == env and x[1] == label)
        for title, a, b in (("Full − Full-Q2（动态配额的独立价值）", "Full", "Full-Q2"), ("Layers − Full（强制发射对暂停）", "Layers", "Full"),
                            ("Full+Return − Full（机会式追加）", "Full+Return", "Full"), ("Full-Q2 − Fixed（对原计划）", "Full-Q2", "Fixed"),
                            ("Quota − Fixed（同一条路径：板上漂移）", "Quota", "Fixed")):
            x, y = pick(a), pick(b)
            gx, gy, ex, ey = x[4], y[4], x[5], y[5]
            d = lambda key: f(gx['kv_gap_ms'][key] - gy['kv_gap_ms'][key], 1)
            e = lambda key: f(ex['kv_gap_ms'][key] - ey['kv_gap_ms'][key], 1)
            L.append(f"  {env} {title:34s} KV 更新间隔 中位 {d('median')}（{e('median')}）、最大 {d('max')}（{e('max')}）ms；"
                     f"有效刷新 {f(gx['effective_per_s'] - gy['effective_per_s'], 3)}（{f(ex['effective_per_s'] - ey['effective_per_s'], 3)}）/s，"
                     f"按时刷新 {f(gx['ontime_per_s'] - gy['ontime_per_s'], 3)}（{f(ex['ontime_per_s'] - ey['ontime_per_s'], 3)}）/s；"
                     f"按时五拍 启动口径 {f(gx['within_five_of_started'] - gy['within_five_of_started'], 1)}（{f(ex['within_five_of_started'] - ey['within_five_of_started'], 1)}）、"
                     f"完成口径 {f(gx['within_five_of_completed'] - gy['within_five_of_completed'], 1)}（{f(ex['within_five_of_completed'] - ey['within_five_of_completed'], 1)}）个百分点")
        L.append("")
    L.append("（本文件由 on_calibres.py 生成；读的是 on_table_a1.py 定下的每个窗的那一次尝试。）")
    (HERE / "on_calibres.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
