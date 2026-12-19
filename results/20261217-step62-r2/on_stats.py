#!/usr/bin/env python3
"""Step 6.2's supplementary statistics (the review of round 1, 2026-12-16, item 3: "wake_late_ms 改称发射迟到，另按上一拍实际
完成时刻计算跨拍继承积压。新增按时四周期刷新率、按时五周期刷新率、forced 比例、首拍最小实测余量、每拍违约传播分布。
保留 Expert 违约、联合违约、KV 完成事件、首次消费、首个读者的释放、首个动作完成时间"), read from the windows' own period and refresh CSVs.
A new script beside round 2's batch (results/20261217-step62-r2): round 1's results, code and frozen files are not
touched — its windows are read through its own on.py from its own folder.

    python3 -B on_stats.py                      round 2's windows that are in this batch folder -> on_stats_r2.txt / .csv
    python3 -B on_stats.py --round1             round 1's 24 windows (../20261216-step62-online) -> on_stats_r1.txt / .csv

Definitions (the tool's marks, as on.py reads them; P = D = 180 ms):
- 发射迟到 (launch lateness; the tool's column wake_late_ms): how late a period's work was launched after its release —
  the lateness the clock handed on, i.e. what the backlog was when the period began.
- 跨拍继承积压 (inherited backlog): by the previous period's ACTUAL completion: max(0, previous period's
  period_response_wall_ms + its release_ms − this period's release_ms). Its difference from 发射迟到 is the launch jitter
  beyond what was inherited. The first counted period of a window has no predecessor in its CSV and is left out.
- 首拍余量 (first-tick margin): 180 − the first period's response, the smallest over a window's refreshes (and its median):
  by the Expert job (D − expert_response_ms) and by the main mark (P − period_response_wall_ms); negative = a violation.
- 按时四周期刷新率 / 按时五周期刷新率: the share of a window's refreshes that took at most 4 / 5 periods AND whose
  periods were all on time (the Expert's and the main mark's) — against the share that only took at most 4 / 5 periods.
- forced 比例: the share of periods whose decision's origin is "forced" (a fallback: no admitted edge), over all periods
  and over the first ticks.
- 每拍违约传播: by the period's place in its refresh (tick 1 carries the loss): the Expert and joint violation rates,
  the inherited backlog and 发射迟到; and, a refresh, how many of its periods violated the main mark.
- 偏离预期: a first tick whose edge or status is not the frozen table's deterministic path's, a refresh whose k or
  pauses are not the path's (the path = on.simulate on the frozen times, as on_windows_frozen.csv says).
- Kept: the Expert and joint violation rates (first tick, all periods), KV 完成事件 = t_publish_ms, 首次消费 =
  t_consume_ms, 首个动作完成 = t_action_ms (medians and p99 over the refreshes).
Percentiles are on.quantile's (linear), the batch's own definition.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import pathlib
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402

R1 = HERE.parent / "20261216-step62-online"
POLICY_CN = {"fixed": "固定计划", "quota": "仅改配额", "layers": "减层", "full": "完整调度器"}
ORIGIN_CN = {"plan": "原计划", "plan-over": "原计划（超预算照跑）", "replan": "重规划", "forced": "强制回退"}
TICK_CN = {True: "超", False: "内"}


def wide(text):
    return sum(2 if ord(ch) > 0x2E7F and not (0xFF61 <= ord(ch) <= 0xFF9F) else 1 for ch in text)


def fit(text, width, right=False):
    gap = " " * max(0, width - wide(text))
    return gap + text if right else text + gap


def load(base):
    """The batch folder's on.py (round 1's own for round 1; this folder's module for round 2)."""
    if pathlib.Path(base).resolve() == HERE:
        return on
    spec = importlib.util.spec_from_file_location("on_of_" + pathlib.Path(base).name, pathlib.Path(base) / "on.py")
    module = importlib.util.module_from_spec(spec)
    before = set(sys.path)
    spec.loader.exec_module(module)
    while sys.path and sys.path[0] not in before:
        sys.path.pop(0)
    return module


def d(values):
    return on.dist(values)


def cell(dist, digits=2):
    return "—" if dist is None else f"{dist['median']:.{digits}f} / {dist['p99']:.{digits}f} / {dist['max']:.{digits}f}"


def hist(count):
    return "{" + ", ".join(f"{k}×{v}" for k, v in sorted(count.items(), key=lambda kv: (len(str(kv[0])), str(kv[0])))) + "}"


def read(folder, name, module, spec=None):
    """A window's statistics from its CSVs, or None where it was not measured (or did not pass). `spec`: the window list's
    row where `name` is not in the module's list (a window of another round, read by this round's row of its cell)."""
    base = pathlib.Path(folder)
    if not (base / name / "periods_P180.csv").exists():
        return None
    w = spec if spec is not None else module.window(name)
    period_ms = float(w["budget_ms"])
    periods = list(csv.DictReader(open(base / name / f"periods_P{period_ms:g}.csv")))
    refresh = list(csv.DictReader(open(base / name / f"refreshes_P{period_ms:g}.csv")))
    passed = (base / f"{name}.passed").exists()
    one = module.policy()
    path = module.simulate(one, w["policy"], float(w["loss_ms"]), append=w["append"])
    P = period_ms
    F = float
    # 发射迟到 and the inherited backlog: the predecessor's actual completion against this period's release
    inherited = [max(0.0, F(a["period_response_wall_ms"]) + F(a["release_ms"]) - F(b["release_ms"])) for a, b in zip(periods, periods[1:])]
    late = [F(r["wake_late_ms"]) for r in periods[1:]]
    jitter = [max(0.0, b - a) for a, b in zip(inherited, late)]
    first = [r for r in periods if r["tick"] == "1"]
    joint_all = [F(r["period_response_wall_ms"]) for r in periods]
    expert_all = [F(r["expert_response_ms"]) for r in periods]
    joint_1 = [F(r["period_response_wall_ms"]) for r in first]
    expert_1 = [F(r["expert_response_ms"]) for r in first]
    margin_e = [P - x for x in expert_1]
    margin_j = [P - x for x in joint_1]
    # a refresh's periods: its on-time flags, its violations
    by_refresh = {}
    for r in periods:
        by_refresh.setdefault(r["refresh"], []).append(r)
    ks = [int(r["k"]) for r in refresh]
    timely = {4: 0, 5: 0}
    within = {4: 0, 5: 0}
    violated = Counter()
    violated_expert = Counter()
    for r in refresh:
        rows = by_refresh.get(r["refresh"], [])
        clean = bool(rows) and all(x["expert_on_time"] == "True" and x["on_time"] == "True" for x in rows)
        for n in timely:
            within[n] += int(r["k"]) <= n
            timely[n] += int(r["k"]) <= n and clean
        violated[sum(x["on_time"] != "True" for x in rows)] += 1
        violated_expert[sum(x["expert_on_time"] != "True" for x in rows)] += 1
    # by tick
    ticks = {}
    for i, r in enumerate(periods):
        t = ticks.setdefault(int(r["tick"]), {"joint": 0, "expert": 0, "inherited": [], "late": [], "joint_ms": [], "expert_ms": [], "cycle": [], "work": []})
        t["cycle"].append(F(r["period_response_ms"]) - F(r["wake_late_ms"]))     # the period by events: what the GPU took
        t["work"].append(F(r["expert_ms"]))                                      # the Expert job's own time by events
        t["joint"] += r["on_time"] != "True"
        t["expert"] += r["expert_on_time"] != "True"
        t["late"].append(F(r["wake_late_ms"]))
        t["joint_ms"].append(F(r["period_response_wall_ms"]))
        t["expert_ms"].append(F(r["expert_response_ms"]))
        if i:
            t["inherited"].append(inherited[i - 1])
    # the decisions and their deviations from the frozen path
    p0 = path["periods"][0]
    want_edge = p0["edge"].split("/")[1] if p0["edge"] else p0["status"]
    edges = Counter((r["edge"].split("/")[1] if r["edge"] else r["status"]) for r in first)
    origins = Counter(r["origin"] for r in first)
    all_origins = Counter(r["origin"] for r in periods)
    forced_all = sum(r["origin"] == "forced" for r in periods)
    forced_1 = sum(r["origin"] == "forced" for r in first)
    # the refresh-level figures the check reads: KV completion, first consumption, first action
    publish = [F(r["t_publish_ms"]) for r in refresh if r["t_publish_ms"] != ""]
    consume = [F(r["t_consume_ms"]) for r in refresh if r["t_consume_ms"] != ""]
    action = [F(r["t_action_ms"]) for r in refresh if r["t_action_ms"] != ""]
    reader = [F(r["t_publish_ms"]) + F(r["t_consume_ms"]) for r in refresh if r["t_publish_ms"] != "" and r["t_consume_ms"] != ""]   # the first reader's release
    pauses = sum(int(r["pause"]) for r in periods)
    return {"w": w, "passed": passed, "periods": len(periods), "refreshes": len(refresh), "path": path,
            "late": d(late), "inherited": d(inherited), "jitter": d(jitter),
            "margin_e": {"min": min(margin_e), "median": on.quantile(margin_e, 0.5), "p1": on.quantile(margin_e, 0.01)},
            "margin_j": {"min": min(margin_j), "median": on.quantile(margin_j, 0.5), "p1": on.quantile(margin_j, 0.01)},
            "first_e": d(expert_1), "first_j": d(joint_1), "first_d": d(r["d_ms"] for r in first),
            "first_late": d(r["wake_late_ms"] for r in first),
            "first_expert_rate": 100.0 * sum(x > P for x in expert_1) / len(first), "first_joint_rate": 100.0 * sum(x > P for x in joint_1) / len(first),
            "expert_rate": 100.0 * sum(x > P for x in expert_all) / len(periods), "joint_rate": 100.0 * sum(x > P for x in joint_all) / len(periods),
            "timely": {n: 100.0 * timely[n] / len(refresh) for n in timely}, "within": {n: 100.0 * within[n] / len(refresh) for n in within},
            "forced_all": 100.0 * forced_all / len(periods), "forced_1": 100.0 * forced_1 / len(first),
            "k": Counter(ks), "k_expected": path["k"], "k_off": sum(k != path["k"] for k in ks),
            "edges": edges, "want_edge": want_edge, "edge_off": sum(v for k, v in edges.items() if k != want_edge),
            "origins": origins, "all_origins": all_origins,
            "pauses": pauses, "pauses_expected": path["pauses"] * len(refresh),
            "publish": d(publish), "consume": d(consume), "action": d(action), "reader": d(reader),
            "violated": violated, "violated_expert": violated_expert, "ticks": ticks,
            "periods_late": sum(int(r["periods_late"]) for r in refresh)}


def table(folder, module, title, tag):
    base = pathlib.Path(folder)
    got = []
    for w in module.windows():
        one = read(base, w["window"], module)
        if one is not None:
            got.append(one)
    got.sort(key=lambda x: (float(x["w"]["loss_ms"]), list(POLICY_CN).index(x["w"]["policy"])))
    policy = module.policy()
    digest = hashlib.sha256(module.table("online_table.json").read_bytes()).hexdigest()
    L = [f"Step 6.2 {title} — 补充统计（评审意见 3，2026-12-16；读自各窗的周期与刷新 CSV；{base.name}）", "=" * 112,
         f"决策表 online_table.json sha256 {digest[:16]}；P = D = {policy.period:g} ms，δ = {policy.margin:g} ms；{len(got)} 个已测得的窗口（通过检查 "
         f"{sum(one['passed'] for one in got)} 个）。分位数取 on.quantile（线性插值）。",
         "发射迟到 = 工具的 wake_late_ms（这一拍的发射比释放时刻晚了多少）；继承积压 = max(0, 上一拍主指标实际完成 + 上一拍释放 − 本拍释放)；",
         "两者之差 = 继承之外多出的发射抖动。首拍余量 = 180 − 首拍响应，取一窗里最小的一次（负 = 违约）；E = Expert 任务（事件），联合 = 主指标（主机墙钟）。",
         "KV 完成事件 = t_publish_ms（刷新的释放 → 主机看到最后一个 VLM 事件）；首次消费 = t_consume_ms（KV 完成事件 → 新 KV 第一个读者的发射，等下一个 Expert 周期的释放）；",
         "首个动作完成 = t_action_ms（刷新的释放 → 首个读者那一拍的 Expert 任务完成）。",
         "按时 n 拍刷新率 = 拍数 ≤ n 且各拍 Expert 与联合都不超期的刷新占比；“≤ n 拍”一列只数拍数。forced = 决策来源为强制回退的拍的比例。"]
    out = []
    L += ["", "1. 每窗一行",
          "  " + fit("窗口", 23) + fit("策略", 11) + "  X  " + fit("发射迟到 p50/p99/max", 24) + fit("继承积压 p50/p99/max", 24) + fit("首拍余量 E 最小/p1/p50", 28)
          + fit("首拍余量 联合 最小/p1/p50", 29) + "按时4拍%  ≤4拍%  按时5拍%  forced% 全部/首拍   首拍决策偏离     k 偏离"]
    for one in got:
        w = one["w"]
        L.append("  " + fit(w["window"], 23) + fit(POLICY_CN[w["policy"]], 11) + f"{float(w['loss_ms']):3g}  " + fit(cell(one["late"], 2), 24)
                 + fit(cell(one["inherited"], 2), 24)
                 + fit(f"{one['margin_e']['min']:.3f} / {one['margin_e']['p1']:.2f} / {one['margin_e']['median']:.2f}", 28)
                 + fit(f"{one['margin_j']['min']:.3f} / {one['margin_j']['p1']:.2f} / {one['margin_j']['median']:.2f}", 29)
                 + f"{one['timely'][4]:7.1f}  {one['within'][4]:6.1f}  {one['timely'][5]:7.1f}   "
                 + fit(f"{one['forced_all']:.1f} / {one['forced_1']:.1f}", 16) + fit(f"{one['edge_off']} / {one['refreshes']}", 15) + f"{one['k_off']} / {one['refreshes']}")
        out.append({"window": w["window"], "policy": w["policy"], "loss_ms": w["loss_ms"], "passed": one["passed"], "periods": one["periods"], "refreshes": one["refreshes"],
                    "late_p50": f"{one['late']['median']:.3f}", "late_p99": f"{one['late']['p99']:.3f}", "late_max": f"{one['late']['max']:.3f}",
                    "inherited_p50": f"{one['inherited']['median']:.3f}", "inherited_p99": f"{one['inherited']['p99']:.3f}", "inherited_max": f"{one['inherited']['max']:.3f}",
                    "jitter_p99": f"{one['jitter']['p99']:.3f}", "jitter_max": f"{one['jitter']['max']:.3f}",
                    "margin_e_min": f"{one['margin_e']['min']:.4f}", "margin_e_p1": f"{one['margin_e']['p1']:.3f}", "margin_e_median": f"{one['margin_e']['median']:.3f}",
                    "margin_j_min": f"{one['margin_j']['min']:.4f}", "margin_j_p1": f"{one['margin_j']['p1']:.3f}", "margin_j_median": f"{one['margin_j']['median']:.3f}",
                    "first_e_max": f"{one['first_e']['max']:.3f}", "first_j_median": f"{one['first_j']['median']:.3f}", "first_j_p99": f"{one['first_j']['p99']:.3f}",
                    "first_j_max": f"{one['first_j']['max']:.3f}", "first_d_median": f"{one['first_d']['median']:.3f}", "first_d_max": f"{one['first_d']['max']:.3f}",
                    "timely4_rate": f"{one['timely'][4]:.1f}", "within4_rate": f"{one['within'][4]:.1f}", "timely5_rate": f"{one['timely'][5]:.1f}",
                    "forced_all_pct": f"{one['forced_all']:.1f}", "forced_first_pct": f"{one['forced_1']:.1f}",
                    "first_expert_rate": f"{one['first_expert_rate']:.1f}", "first_joint_rate": f"{one['first_joint_rate']:.1f}",
                    "periods_expert_rate": f"{one['expert_rate']:.1f}", "periods_joint_rate": f"{one['joint_rate']:.1f}",
                    "first_edges": json.dumps(one["edges"], ensure_ascii=False), "first_edge_expected": one["want_edge"], "first_edge_off": one["edge_off"],
                    "first_origins": json.dumps(one["origins"], ensure_ascii=False), "k": json.dumps(one["k"]), "k_expected": one["k_expected"], "k_off": one["k_off"],
                    "pauses": one["pauses"], "pauses_expected": one["pauses_expected"],
                    "publish_median": "—" if one["publish"] is None else f"{one['publish']['median']:.2f}",
                    "publish_p99": "—" if one["publish"] is None else f"{one['publish']['p99']:.2f}",
                    "consume_median": "—" if one["consume"] is None else f"{one['consume']['median']:.2f}",
                    "consume_p99": "—" if one["consume"] is None else f"{one['consume']['p99']:.2f}",
                    "action_median": "—" if one["action"] is None else f"{one['action']['median']:.2f}",
                    "action_p99": "—" if one["action"] is None else f"{one['action']['p99']:.2f}",
                    "reader_median": "—" if one["reader"] is None else f"{one['reader']['median']:.2f}",
                    "reader_p99": "—" if one["reader"] is None else f"{one['reader']['p99']:.2f}",
                    "joint_violations_per_refresh": json.dumps(one["violated"]), "expert_violations_per_refresh": json.dumps(one["violated_expert"])})
    L += ["", "2. 保留的指标：Expert 违约（首拍 / 全部周期，%）、联合违约（首拍 / 全部周期，%）；KV 完成事件、首次消费、首个动作完成各为中位 / p99 / max（ms）；",
          "   首个读者的释放 = KV 完成事件 + 首次消费（刷新的释放 → 新 KV 第一个读者那一拍的释放时刻；同一格里各策略的 KV 完成事件不同而它相同 = 首个动作没有被推迟）"]
    L.append("  " + fit("窗口", 23) + "  X  首拍E%  全周期E%  首拍联合%  全周期联合%   " + fit("KV 完成事件", 25) + fit("首次消费", 25) + fit("首个读者的释放", 25) + fit("首个动作完成", 25))
    for one in got:
        w = one["w"]
        L.append("  " + fit(w["window"], 23) + f"{float(w['loss_ms']):3g}  {one['first_expert_rate']:6.1f}  {one['expert_rate']:8.1f}   {one['first_joint_rate']:7.1f}   "
                 f"{one['joint_rate']:8.1f}    " + fit(cell(one["publish"]), 25) + fit(cell(one["consume"]), 25) + fit(cell(one["reader"]), 25) + fit(cell(one["action"]), 25))
    L += ["", "3. 首拍决策与 k 的实际分布（众数应与跑前预期一致；偏离 = 与冻结表的确定性轨迹不同的次数）",
          "  " + fit("窗口", 23) + "  X  " + fit("首拍决策（边 × 次数）", 40) + fit("首拍来源", 30) + fit("k 的分布", 20) + "预期 k   首拍决策偏离  k 偏离  暂停 实测/预期"]
    for one in got:
        w = one["w"]
        L.append("  " + fit(w["window"], 23) + f"{float(w['loss_ms']):3g}  " + fit("、".join(f"{k} ×{v}" for k, v in one["edges"].items()), 40)
                 + fit("、".join(f"{ORIGIN_CN.get(k, k)} {v}" for k, v in one["origins"].items()), 30) + fit(hist(one["k"]), 20)
                 + f"{one['k_expected']:4d}   {one['edge_off']:6d} / {one['refreshes']}   {one['k_off']:3d} / {one['refreshes']}   {one['pauses']} / {one['pauses_expected']:g}")
    L += ["", "4. 每拍违约传播（按一拍在它的刷新里的位置；第 1 拍带着注入的延迟）：Expert 违约 % / 联合违约 %，继承积压与发射迟到的 p50 / p99 / max（ms）；",
          "   以及一个刷新里联合超期的拍数分布（× 刷新数）"]
    for one in got:
        w = one["w"]
        L.append(f"  {w['window']}（{POLICY_CN[w['policy']]}, X = {float(w['loss_ms']):g}；首拍响应 联合 中位 {one['first_j']['median']:.2f} / p99 {one['first_j']['p99']:.2f} / max {one['first_j']['max']:.3f}，"
                 f"Expert max {one['first_e']['max']:.3f}；首拍 d 中位 {one['first_d']['median']:.3f} / max {one['first_d']['max']:.3f}）")
        L.append("     " + fit("拍", 4) + fit("n", 6) + "Expert违约%  联合违约%   " + fit("继承积压 p50/p99/max", 24) + fit("发射迟到 p50/p99/max", 24) + fit("联合响应 p50/p99/max", 24))
        for tick in sorted(one["ticks"]):
            t = one["ticks"][tick]
            n = len(t["late"])
            L.append("     " + f"{tick:<4d}" + fit(str(n), 6) + f"{100.0 * t['expert'] / n:9.1f}  {100.0 * t['joint'] / n:9.1f}   "
                     + fit(cell(d(t["inherited"])) if t["inherited"] else "—", 24) + fit(cell(d(t["late"])), 24) + fit(cell(d(t["joint_ms"])), 24))
        L.append("     一个刷新里联合超期的拍数: " + hist(one["violated"]) + "；Expert 超期的拍数: " + hist(one["violated_expert"]))
    if module is on:
        L += drift(base, module, got)
    text = "\n".join(L) + "\n"
    return text, out


def drift(base, module, got):
    """Section 5: the repeated cells' replicates beside each other — round 1's window read from round 1's folder by this
    round's row of the cell, and this round's two. What differs between windows of one cell is the board's state, not the
    policy: its size is the scale to read every difference between cells against."""
    if not (R1 / "on.py").exists():
        return []
    cells = {}
    for x in got:
        w = x["w"]
        if w["round1"]:
            cells.setdefault((w["policy"], w["loss_ms"]), {})[int(w["repeat"])] = x
    L = ["", "5. 同格重复之间的漂移（重复 1 = 第一轮的窗口，读自第一轮的目录；重复 2、3 = 本轮）",
         "   周期 = period_response_ms − wake_late_ms 的中位（按事件，这一拍 GPU 实际用了多久）；Expert = expert_ms 的中位（Expert 任务按事件）；",
         "   极差 = 各重复中位数的最大 − 最小（ms）。同一格各窗之差 = 板上状态的尺度：先看它，再看策略之间、延迟之间的差。"]
    for (policy, loss), reps in sorted(cells.items(), key=lambda kv: (float(kv[0][1]), list(POLICY_CN).index(kv[0][0]))):
        any_ = next(iter(reps.values()))
        old = read(R1, any_["w"]["round1"], module, spec=any_["w"])
        group = [(1, any_["w"]["round1"], old)] + [(n, f"s62-{policy}-x{float(loss):g}-r2p{n}", reps.get(n)) for n in (2, 3)]
        have = [g for g in group if g[2] is not None]
        if len(have) < 2:
            continue
        L.append(f"   {POLICY_CN[policy]}，X = {float(loss):g} ms：" + "；".join(f"重复 {n} = {name}" for n, name, _ in have))
        for tick in sorted(set().union(*(x["ticks"] for _, _, x in have))):
            if not all(tick in x["ticks"] for _, _, x in have):
                continue
            cyc = [on.quantile(x["ticks"][tick]["cycle"], 0.5) for _, _, x in have]
            wrk = [on.quantile(x["ticks"][tick]["work"], 0.5) for _, _, x in have]
            L.append(f"      第 {tick} 拍   周期 " + " / ".join(f"{v:7.2f}" for v in cyc) + f"   极差 {max(cyc) - min(cyc):5.2f}      Expert " + " / ".join(f"{v:7.2f}" for v in wrk) + f"   极差 {max(wrk) - min(wrk):5.2f}")

        def line(title, values, digits=2):
            vs = [v for v in values if v is not None]
            return f"      {title}" + " / ".join(f"{v:.{digits}f}" if v is not None else "—" for v in values) + f"   极差 {max(vs) - min(vs):.{digits}f}" if len(vs) > 1 else ""
        L.append(line("KV 就绪 中位      ", [x["publish"]["median"] if x["publish"] else None for _, _, x in have]))
        L.append(line("首个动作 中位    ", [x["action"]["median"] if x["action"] else None for _, _, x in have]))
        L.append(line("首拍联合响应 中位", [x["first_j"]["median"] for _, _, x in have]))
        L.append(line("首拍余量 最小    ", [x["margin_j"]["min"] for _, _, x in have], 3))
        L.append(line("首拍联合违约 %   ", [x["first_joint_rate"] for _, _, x in have], 1))
        L.append(line("首拍 d 中位      ", [x["first_d"]["median"] for _, _, x in have], 3))
    return L


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default=None)
    parser.add_argument("--round1", action="store_true", help="round 1's windows, through round 1's own on.py")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    folder = pathlib.Path(args.folder) if args.folder else (R1 if args.round1 else HERE)
    tag = args.tag or ("r1" if args.round1 else "r2")
    module = load(folder)
    text, rows = table(folder, module, "第一轮" if args.round1 else "第二轮", tag)
    (HERE / f"on_stats_{tag}.txt").write_text(text)
    if rows:
        with open(HERE / f"on_stats_{tag}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
