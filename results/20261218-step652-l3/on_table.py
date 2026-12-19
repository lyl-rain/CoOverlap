#!/usr/bin/env python3
"""Step 6.5.2's tables (results/20261218-step652-l3): Full-Q2 and Full under L3 over four rounds — R2 Step 6.5's original
sequence, R3–R5 new seeds of its rule — every window read back through on.check.

    python3 -B on_table.py [the batch folder]      (default: this script's folder) -> on_table.txt, on_results.csv

1. 每轮一张表 — a metric a row, a policy a column (measured, and in brackets what the sequence gives on the frozen
   times: on.expect): the refreshes started, completed and given up (with the layers the given-up ones advanced), the
   window's layers beside 18 × completed + their sum, the periods a refresh took, the four- and five-period rates with no
   period over P in both calibres (every started refresh in the denominator; the completed ones only), the first
   period's and all periods' violation rates, the pauses, the KV's ready time, the first action on the new KV, the KV
   update interval (median / p99 / max), the counted window's span, the effective refreshes a second and the on-time ones.
2. Full − Full-Q2 — a round a line: the dynamic quota's own value (the user's ablation), in both calibres, with the KV
   ready time, the first action, the KV update interval, the refreshes a second — measured and, in brackets, on the
   frozen times; then over the four rounds the mean, the least and the most of each difference.
3. R2 对 Step 6.5 的 R1 — the same sequence run the day before (results/20261217-step65-random, 2026-12-17 21:18–21:31):
   per policy the figures of both days and their difference — the board's drift between two days, beside the difference
   between two policies.
4. 逐窗 — what each window's periods ran: the TPC quotas, the PaliGemma layers by period of a refresh, the edges most
   run, the origins, the pauses, the smallest margins.
5. 读法.
"""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402

LABELS = tuple(on.LABELS)                 # Full-Q2, Full
READ = {}
S65 = HERE.parent / "20261217-step65-random"
R1 = {"Full-Q2": "s65-L3-FullQ2-r1", "Full": "s65-L3-Full-r1", "Fixed": "s65-L3-Fixed-r1", "Quota": "s65-L3-Quota-r1"}   # Step 6.5's windows over the sequence of R2


def read(name, base=HERE):
    """A window's check: (the rows, the failed ones' names, the figures)."""
    if (name, str(base)) not in READ:
        rows, failed, figures = on.check(pathlib.Path(base) / name, name)
        READ[(name, str(base))] = (rows, failed, figures)
    return READ[(name, str(base))]


def short(d, digits=1):
    return "—" if d is None else f"{d['median']:.{digits}f} / {d['p99']:.{digits}f}"


def pct(x, digits=1):
    return "—" if x is None or x != x else f"{x:.{digits}f}"


def num(x, digits=2):
    return "—" if x is None or x != x else f"{x:.{digits}f}"


def hist_text(h):
    return " ".join(f"{k}×{n}" for k, n in h.items())


def pauses(figures):
    return str(sum(figures["pauses"].values()))


def row_of(name, base=HERE):
    """A window's figures as one flat row (on_results.csv, the tables' columns)."""
    w = on.window(name)
    rows, failed, f = read(name, base)
    e = f["expected"]
    periods = [r for r in csv.DictReader(open(pathlib.Path(base) / name / f"periods_P{float(w['budget_ms']):g}.csv")) if r["refresh"] != ""]
    d = lambda x, k: None if x is None else x[k]   # noqa: E731
    return {"window": name, "round": w["round"], "env": w["env"], "label": on.label(name), "policy": f["policy"], "append": f["append"],
            "sequence": f["sequence"], "sequence_sha256": f["sequence_sha256"][:16], "check": "PASS" if not failed else "FAIL",
            "started": f["refreshes_started"], "completed": f["refreshes_completed"], "unfinished": sum(f["incomplete"].values()),
            "unfinished_layers": "+".join(str(x) for x in f["unfinished_layers"]), "layers_total": f["layers_total"], "periods": f["periods"]["n"],
            "k_median": f["k_median"], "k_hist": " ".join(f"{k}×{n}" for k, n in f["k"].items()),
            "within_four_pct": f"{f['within_four_rate']:.2f}", "within_five_pct": f"{f['within_five_rate']:.2f}",
            "within_five_started_pct": f"{f['within_five_of_started']:.2f}",
            "first_expert_late_pct": f"{f['first_tick']['expert_rate']:.2f}", "expert_late_pct": f"{f['periods']['expert_rate']:.2f}",
            "joint_late_pct": f"{f['periods']['joint_rate']:.2f}",
            "pauses": sum(f["pauses"].values()), "completion_pct": f"{f['completion_rate']:.2f}",
            "appended_layers": f["appended_layers"],
            "kv_p50_ms": f"{f['kv_ready_ms']['median']:.2f}" if f["kv_ready_ms"] else "", "kv_p99_ms": f"{f['kv_ready_ms']['p99']:.2f}" if f["kv_ready_ms"] else "",
            "action_p50_ms": f"{f['t_action_ms']['median']:.2f}" if f["t_action_ms"] else "", "action_p99_ms": f"{f['t_action_ms']['p99']:.2f}" if f["t_action_ms"] else "",
            "kv_gap_median_ms": f"{f['kv_gap_ms']['median']:.2f}" if f["kv_gap_ms"] else "", "kv_gap_p99_ms": f"{f['kv_gap_ms']['p99']:.2f}" if f["kv_gap_ms"] else "",
            "kv_gap_max_ms": f"{f['kv_gap_ms']['max']:.2f}" if f["kv_gap_ms"] else "",
            "span_s": f"{f['window_span_s']:.2f}" if f["window_span_s"] else "", "effective_per_s": f"{f['effective_per_s']:.3f}" if f["effective_per_s"] else "",
            "effective_per_min": f"{f['effective_per_min']:.1f}" if f["effective_per_min"] else "", "ontime_per_s": f"{f['ontime_per_s']:.3f}" if f["ontime_per_s"] else "",
            "first_reader_p50_ms": f"{f['first_reader_ms']['median']:.2f}" if f["first_reader_ms"] else "",
            "inherited_p50_ms": f"{f['inherited_ms']['median']:.2f}" if f["inherited_ms"] else "", "inherited_p99_ms": f"{f['inherited_ms']['p99']:.2f}" if f["inherited_ms"] else "",
            "min_joint_margin_ms": f"{min(180.0 - float(r['period_response_wall_ms']) for r in periods):.2f}" if periods else "",
            "quotas_run": "；".join(f"{k} ×{v}" for k, v in f["quotas_run"].items()),
            "origins": "；".join(f"{k} ×{v}" for k, v in f["origins"].items()),
            "decision_p99_ms": f"{f['decision_ms']['p99']:.4f}", "capture_seconds": f["capture_seconds"],
            "exp_k_median": e["k_median"], "exp_within_four_pct": f"{e['within_four_rate']:.2f}", "exp_within_five_pct": f"{e['within_five_rate']:.2f}",
            "exp_within_five_started_pct": f"{e['within_five_of_started']:.2f}",
            "exp_expert_late_pct": f"{e['periods']['expert_rate']:.2f}", "exp_joint_late_pct": f"{e['periods']['joint_rate']:.2f}",
            "exp_kv_p50_ms": f"{e['kv_ready_ms']['median']:.2f}" if e["kv_ready_ms"] else "",
            "exp_action_p50_ms": f"{e['t_action_ms']['median']:.2f}" if e["t_action_ms"] else "",
            "exp_pauses": sum(e["pauses"].values()), "exp_appended_layers": e["appended_layers"],
            "exp_kv_gap_median_ms": f"{e['kv_gap_ms']['median']:.2f}" if e["kv_gap_ms"] else "",
            "exp_kv_gap_max_ms": f"{e['kv_gap_ms']['max']:.2f}" if e["kv_gap_ms"] else "",
            "exp_effective_per_s": f"{e['effective_per_s']:.3f}" if e["effective_per_s"] else "",
            "exp_ontime_per_s": f"{e['ontime_per_s']:.3f}" if e["ontime_per_s"] else ""}


def kv(f):
    return f["kv_ready_ms"]["median"] if f["kv_ready_ms"] else float("nan")


def act(f):
    return f["t_action_ms"]["median"] if f["t_action_ms"] else float("nan")


def gap(f, key):
    return f["kv_gap_ms"][key] if f["kv_gap_ms"] else float("nan")


# the difference's figures: (the title, a function of the two figures -> the measured value, digits)
DIFFS = (("按时五拍且零违约 完成口径", lambda a, b: a["within_five_rate"] - b["within_five_rate"], 1, "个百分点"),
         ("按时五拍且零违约 启动口径", lambda a, b: a["within_five_of_started"] - b["within_five_of_started"], 1, "个百分点"),
         ("按时四拍且零违约 完成口径", lambda a, b: a["within_four_rate"] - b["within_four_rate"], 1, "个百分点"),
         ("KV 就绪（中位）", lambda a, b: kv(a) - kv(b), 2, "ms"),
         ("首个动作（中位）", lambda a, b: act(a) - act(b), 2, "ms"),
         ("KV 更新间隔 中位", lambda a, b: gap(a, "median") - gap(b, "median"), 2, "ms"),
         ("KV 更新间隔 最大", lambda a, b: gap(a, "max") - gap(b, "max"), 2, "ms"),
         ("有效刷新", lambda a, b: a["effective_per_s"] - b["effective_per_s"], 3, "/s"),
         ("按时刷新", lambda a, b: a["ontime_per_s"] - b["ontime_per_s"], 3, "/s"),
         ("k 中位", lambda a, b: a["k_median"] - b["k_median"], 1, "拍"),
         ("暂停的周期", lambda a, b: sum(a["pauses"].values()) - sum(b["pauses"].values()), 0, "个"),
         ("联合违约（Full 对 Full-Q2）", lambda a, b: (a["periods"]["joint_rate"], b["periods"]["joint_rate"]), 1, "%"))


def r1_figures():
    """Step 6.5's windows over the sequence of R2, read with this batch's figures_of from their own rows; {} where that
    batch's folder is not beside (the board). Fixed and Quota are there for the drift of one path (they ran the same path)."""
    if "r1" not in READ:
        out = {}
        if S65.is_dir():
            for label, name in R1.items():
                folder = S65 / name
                if (folder / "refreshes_P180.csv").exists():
                    rows = lambda kind: list(csv.DictReader(open(folder / f"{kind}_P180.csv"))) if (folder / f"{kind}_P180.csv").exists() else []   # noqa: E731
                    out[label] = on.figures_of(rows("periods"), rows("refreshes"), rows("incomplete"))
        READ["r1"] = out
    return READ["r1"]


def table(base=HERE):
    """-> (the text, the rows of on_results.csv)."""
    got = [w["window"] for w in on.formal() if (pathlib.Path(base) / w["window"]).is_dir()]
    rows = [row_of(name, base) for name in got]
    by = {r["window"]: r for r in rows}
    L = [f"Step 6.5.2 — L3 下动态配额的独立收益的重复验证（板上实测）：Full-Q2 与 Full，四轮（R2 原始序列，R3–R5 新种子），P = 180 ms，X = 0，每窗 {on.REFRESHES} 刷新",
         "=" * 110,
         f"环境 {on.ENVIRONMENT_TEXT['L3']}；每轮一个序列文件（该轮的两窗读同一个文件，按周期释放序号逐拍注入；lead-in 8 拍也带序列的损失）：",
         "  " + "；".join(f"{r} {filename}（种子 {on.sequence_meta(f's652-{r}-Full')['seed']}，{on.sequence_meta(f's652-{r}-Full')['sha256'][:12]}…）" for r, filename in
                        zip(on.ROUNDS, ("seq_L3.txt", "seq_R3.txt", "seq_R4.txt", "seq_R5.txt"))),
         "两种策略同一原计划（SigLIP+2 | 6 | 6 | 4，2/6）、同一组捕获的图（配额 1、2）、同一性能模型（guard）、同一目标函数与安全余量（δ = 3 ms）— 与 Step 6.5 相同，只差表。",
         f"已测得 {len(rows)} / 8 窗，其中通过检查 {sum(r['check'] == 'PASS' for r in rows)} 窗；括号里 = 同一序列在冻结时间上的结果（on.expect，待检验的预期）。", ""]

    # ---- 1. a table a round ------------------------------------------------------------------------------------------
    for i, r in enumerate(on.ROUNDS):
        names = [n for n in got if on.window(n)["round"] == r]
        if not names:
            continue
        L.append(f"1.{i + 1} 第 {r} 轮（{on.ROUND_TEXT[r]}）— 一列一种策略：实测（冻结时间上的）")
        head = ["指标"] + [on.label(n) for n in names]
        widths = [34] + [max(len(h) + 2, 26) for h in head[1:]]
        L.append("  " + head[0].ljust(widths[0]) + "  ".join(h.rjust(widths[i]) for i, h in enumerate(head[1:], 1)))
        f_of = lambda n: read(n, base)[2]   # noqa: E731
        metrics = [("启动 / 完成 / 放弃", lambda f: f"{f['refreshes_started']} / {f['refreshes_completed']} / {sum(f['incomplete'].values())}", ""),
                   ("被放弃的刷新推进的层数", lambda f: "+".join(str(x) for x in f["unfinished_layers"]) or "—", ""),
                   ("L_total = 18 × 完成 + Σ 未完成", lambda f: f"{f['layers_total']} = 18 × {f['refreshes_completed']} + {sum(f['unfinished_layers'])}", ""),
                   ("计费周期数", lambda f: str(f["periods"]["n"]), ""),
                   ("k 中位", lambda f: f"{f['k_median']:g}", ""),
                   ("按时四拍且零违约 % 完成口径", lambda f: pct(f["within_four_rate"]), ""),
                   ("按时五拍且零违约 % 完成口径", lambda f: pct(f["within_five_rate"]), ""),
                   ("按时五拍且零违约 % 启动口径", lambda f: pct(f["within_five_of_started"]), ""),
                   ("完成率 %（启动口径）", lambda f: pct(f["completion_rate"]), ""),
                   ("首拍 Expert 违约 %", lambda f: pct(f["first_tick"]["expert_rate"]), ""),
                   ("全部周期 Expert 违约 %", lambda f: pct(f["periods"]["expert_rate"]), ""),
                   ("联合违约 %", lambda f: pct(f["periods"]["joint_rate"]), ""),
                   ("暂停的周期数", lambda f: pauses(f), ""),
                   ("KV 就绪 中位/p99 ms", lambda f: short(f["kv_ready_ms"]), ""),
                   ("首个动作 中位/p99 ms", lambda f: short(f["t_action_ms"]), ""),
                   ("KV 更新间隔 中位/p99 ms", lambda f: short(f["kv_gap_ms"]), ""),
                   ("KV 更新间隔 最大 ms", lambda f: num(gap(f, "max")), ""),
                   ("计费段 s（墙上时钟）", lambda f: num(f["window_span_s"]), ""),
                   ("有效刷新 /s、/min", lambda f: f"{num(f['effective_per_s'], 3)}、{num(f['effective_per_min'], 1)}", ""),
                   ("按时五拍的刷新 /s", lambda f: num(f["ontime_per_s"], 3), ""),
                   ("继承积压 中位/p99 ms", lambda f: short(f["inherited_ms"], 2), ""),
                   ("追加的层数", lambda f: str(f["appended_layers"]), "")]
        for title, mine, _unit in metrics:
            cells = [f"{mine(f_of(n))}（{mine(f_of(n)['expected'])}）" for n in names]
            L.append("  " + title.ljust(widths[0]) + "  ".join(c.rjust(widths[i]) for i, c in enumerate(cells, 1)))
        L.append("  " + "k 的分布".ljust(widths[0]) + "  ".join(hist_text(f_of(n)["k"]).rjust(widths[i]) for i, n in enumerate(names, 1)))
        L.append("  " + "k 的分布（冻结时间上）".ljust(widths[0]) + "  ".join(hist_text(f_of(n)["expected"]["k"]).rjust(widths[i]) for i, n in enumerate(names, 1)))
        L.append("")

    # ---- 2. Full − Full-Q2 a round ------------------------------------------------------------------------------------
    L.append("2. Full − Full-Q2（动态配额的独立价值）：一轮一行 — 实测（冻结时间上的）；只对通过检查的窗做差")
    differences = {title: [] for title, _f, _d, _u in DIFFS}
    for r in on.ROUNDS:
        here = {on.label(n): n for n in got if on.window(n)["round"] == r and by[n]["check"] == "PASS"}
        if len(here) < 2:
            continue
        fa, fb = read(here["Full"], base)[2], read(here["Full-Q2"], base)[2]
        ea, eb = fa["expected"], fb["expected"]
        L.append(f"  {r}（{on.ROUND_TEXT[r]}）")
        for title, diff, digits, unit in DIFFS:
            x, y = diff(fa, fb), diff(ea, eb)
            if title.startswith("联合违约"):
                L.append(f"     {title:28s} {x[0]:.1f} 对 {x[1]:.1f} %（冻结时间上 {y[0]:.1f} 对 {y[1]:.1f}）")
                continue
            differences[title].append((x, y))
            L.append(f"     {title:28s} {x:+.{digits}f}（{y:+.{digits}f}）{unit}")
        L.append("")
    if differences["按时五拍且零违约 完成口径"] and all(len(v) == 4 for v in differences.values() if v):     # the four rounds measured; the violations' entry stays empty
        L.append("  四轮合起来（实测的差：均值、最小、最大；冻结时间上的均值）")
        for title, values in differences.items():
            if len(values) != 4:
                continue
            digits = next(d for t, _f, d, _u in DIFFS if t == title)
            unit = next(u for t, _f, _d, u in DIFFS if t == title)
            xs = [x for x, _y in values]
            same = sum(1 for x, y in values if (x > 0) == (y > 0))
            L.append(f"     {title:28s} {sum(xs) / len(xs):+.{digits}f}（{sum(y for _x, y in values) / len(values):+.{digits}f}），最小 {min(xs):+.{digits}f}，最大 {max(xs):+.{digits}f} {unit}；"
                     f"方向与冻结时间一致 {same} / 4 轮")
        L.append("")

    # ---- 3. R2 against Step 6.5's R1 -----------------------------------------------------------------------------------
    r1 = r1_figures()
    L.append("3. R2 对 Step 6.5 的 R1：同一个序列隔一天再跑（R1 = results/20261217-step65-random 的 s65-L3-FullQ2-r1 / s65-L3-Full-r1，2026-12-17 21:18–21:31）")
    if r1 and any(on.window(n)["round"] == "R2" for n in got):
        L.append("  策略          指标                            R1（12-17）        R2（本批）        差 R2 − R1")
        for label in LABELS:
            if label not in r1:
                continue
            name = next((n for n in got if on.window(n)["round"] == "R2" and on.label(n) == label), None)
            if name is None:
                continue
            a, b = read(name, base)[2], r1[label]
            L.append(f"  {label:12s}  检查 {by[name]['check']}；R1 按时五拍 {pct(b['within_five_rate'])} %")
            for title, x, y, digits, unit in (("按时五拍且零违约 %", a["within_five_rate"], b["within_five_rate"], 2, "个百分点"),
                                               ("超期周期 %", a["periods"]["joint_rate"], b["periods"]["joint_rate"], 2, "个百分点"),
                                               ("k 中位", a["k_median"], b["k_median"], 1, "拍"),
                                               ("KV 就绪（中位）", kv(a), kv(b), 2, "ms"),
                                               ("KV 就绪（p99）", a["kv_ready_ms"]["p99"], b["kv_ready_ms"]["p99"], 2, "ms"),
                                               ("首个动作（中位）", act(a), act(b), 2, "ms"),
                                               ("KV 更新间隔 中位", gap(a, "median"), gap(b, "median"), 2, "ms"),
                                               ("KV 更新间隔 最大", gap(a, "max"), gap(b, "max"), 2, "ms"),
                                               ("有效刷新 /s", a["effective_per_s"], b["effective_per_s"], 3, "/s"),
                                               ("按时刷新 /s", a["ontime_per_s"], b["ontime_per_s"], 3, "/s"),
                                               ("暂停的周期", sum(a["pauses"].values()), sum(b["pauses"].values()), 0, "个"),
                                               ("1/7 的周期", a["quotas_run"].get("co-run 1/7", 0), b["quotas_run"].get("co-run 1/7", 0), 0, "个")):
                L.append(f"  {'':12s}  {title:26s} {y:>12.{digits}f} {x:>16.{digits}f} {x - y:>+16.{digits}f} {unit}")
        if "Full" in r1 and "Full-Q2" in r1:
            L.append("  同一天的 Full − Full-Q2（R1）：" + "；".join(f"{t} {f(r1['Full'], r1['Full-Q2']):+.{d}f}" for t, f, d, _u in DIFFS if not t.startswith("联合违约")))
        L.append("  读法：R2 − R1 是同一个窗隔一天的差别 — 板上漂移的尺度；四轮里 Full − Full-Q2 的差要和它一起看。")
    else:
        L.append("  （Step 6.5 的文件夹不在旁边，或 R2 还没有测得：不出这一节。）")
    L.append("")

    # ---- 4. a window a block -----------------------------------------------------------------------------------------
    L.append("4. 逐窗：实际 TPC 配额、每拍 PG 层数、发射最多的边、来源、暂停、最小余量（计费周期；配额 = 执行方式 VLM TPC/Expert TPC）")
    for name in got:
        w, f = on.window(name), read(name, base)[2]
        L.append(f"  {name} — 第 {w['round']} 轮（{on.ROUND_TEXT[w['round']]}），{on.label(name)}（policy {f['policy']}，append {f['append']}），序列 {f['sequence']}；检查 {by[name]['check']}")
        L.append(f"     跑过的配额：{'；'.join(f'{k} ×{v}' for k, v in f['quotas_run'].items())}；来源：{'；'.join(f'{k} ×{v}' for k, v in f['origins'].items())}；"
                 f"发射最多的边：{'；'.join(f'{e.split('/')[1]}@{e.split('/')[2]}/8 ×{n}' for e, n in list(f['edges_run'].items())[:6])}")
        L.append(f"     每拍 PG 层数中位：{' | '.join(f'{t}:{one_tick['layers_median']:g}' for t, one_tick in f['by_tick'].items())}；暂停 {pauses(f)}；"
                 f"最小联合余量 {by[name]['min_joint_margin_ms']} ms；这些周期的序列值 {on.say(f['seq_ms'], 3)} ms；等待超出序列 {on.say(f['loss_overhang_ms'], 3)} ms")
        L.append(f"     决策 {on.say(f['decision_ms'], 4)} ms；图捕获 {f['capture_seconds']} s；峰值 RSS {(f['memory'] or {}).get('peak_rss_gib', '—')} GiB")
        L.append("")

    L += ["5. 读法",
          "  - 每轮两个窗读同一个序列文件：Full 与 Full-Q2 的比较是配对的（同一拍面对同一个损失），差别只来自策略。",
          "  - 「按时 N 拍且零违约」= 拍数 ≤ N 且该刷新各拍 Expert 与联合都不超期的刷新占比。完成口径只数完成的刷新；启动口径把被放弃的刷新也算在分母里（不算按时）。",
            "    本批的冻结时间上没有被放弃的刷新，两个口径应当相同。",
          "  - KV 更新间隔 = 相邻两次 KV 发布之间的时间（发布时刻 = 释放时刻 + t_publish_ms，即“KV 就绪”）；最大值回答“最长多久没有新 KV”。",
          "  - 有效刷新 /s = 完成并发布的刷新数 ÷ 计费段的墙上时钟跨度（第一个计费周期的释放到最后一个计费周期的响应），不看有没有超期；",
          "    按时刷新 /s 只数按时五拍且零违约的那些。",
          "  - 冻结时间上的结果与实测的差别来自板上各边的实际时间与模型的差别；每一拍的决策都按那一拍实测的 d 查冻结表做出，检查逐拍重算。",
          "  - R2 的两窗与 Step 6.5 的两窗是同一个序列、同一套参数，隔一天：它们的差是板上漂移的尺度（第 3 节）。",
          "  （本文件由 on_table.py 生成。）"]
    return "\n".join(L) + "\n", rows


def main():
    base = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    text, rows = table(base)
    out = HERE
    (out / "on_table.txt").write_text(text)
    if rows:
        with open(out / "on_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(text)
    print(f"wrote on_table.txt, on_results.csv ({len(rows)} windows)")


if __name__ == "__main__":
    main()
