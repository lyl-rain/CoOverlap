#!/usr/bin/env python3
"""Step 6.5.3's tables (results/20261218-step653-l2): Full-Q2 and Full under L2 over three new sequences — every window read
back through on.check.

    python3 -B on_table.py [the batch folder]      (default: this script's folder) -> on_table.txt, on_results.csv

1. 每条序列一张表 — a metric a row, a policy a column (measured, and in brackets what the sequence gives on the frozen
   times: on.expect): the refreshes started, completed and given up — with where each given-up one sat, how long it
   paused and the layers it had computed —, the window's layers beside 18 × completed + their sum, the periods a refresh
   took and their whole distribution, the on-time rate with no period over P at every limit from four to eight periods in
   both calibres (every started refresh in the denominator; the completed ones only), the first period's and all periods'
   violation rates, the pauses and the longest run of them, the KV's ready time, the first action on the new KV (median,
   mean, p95, p99 — the user's list of 2026-12-18), the refreshes completed in the first 180 s and those on time within
   five among them, the KV update interval (median / p99 / max, the refreshes the longest one spans, how many are longer
   than the loop's patience), the counted window's span, the effective refreshes a second and the on-time ones, the
   periods run under each quota.
2. Full − Full-Q2 — a sequence a line: the dynamic quota's own value (the user's ablation), in both calibres, with every
   statistic of the first action, the first 180 s, the stalls, the given-up refreshes — measured and, in brackets, on the
   frozen times; then over the three sequences the mean, the least and the most of each difference.
3. 三个问题的读数 — the user's three questions of 2026-12-18, each answered from the measured rows beside the frozen
   times: is dynamic quota still worth something under continuous random loss; does the first round's 155 ms first-action
   gain repeat (median, mean, p95, p99 read apart); with no violations, are there long stalls.
4. 首轮对照 — Step 6.5's L2 windows over the original sequence (one window a cell, read under amendment A1) and the
   attempts kept beside them, read with THIS batch's figures_of; and that sequence on the frozen times — where the
   first round's figures came from.
5. 逐窗 — what each window's periods ran: the TPC quotas, the PaliGemma layers by period of a refresh, the edges most
   run, the origins, the pauses, the smallest margins.
6. 读法.
"""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402

LABELS = tuple(on.LABELS)                 # Full-Q2, Full
ROUNDS = tuple(on.ROUNDS)                 # N1, N2, N3
READ = {}
S65 = HERE.parent / "20261217-step65-random"     # Step 6.5: read, never written
# Step 6.5's L2 windows over the original sequence (seed 20261219): attempt 1 = the first round's result under A1; the
# later attempts = what was kept beside (those that failed the frozen check's row 25 alone are marked by their overshoot)
FIRST = {"Full-Q2": "s65-L2-FullQ2-r1", "Full": "s65-L2-Full-r1"}
FIRST_ATTEMPTS = (1, 2, 3, 4)
HALF_PERIOD = 90.0                        # ms: a median first-action difference at least this large is "the 155 ms kind"
ONE_PERIOD = on.PERIODS[0]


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


def given_up_text(f):
    """Where each given-up refresh sat, how long it paused, what it had computed — as the tables write it."""
    return "；".join(f"第 {u['refresh']} 个（第 {u['release_period']} 拍释放）暂停 {u['pauses']} 拍、已算 {u['layers']} 层" for u in f["unfinished_where"]) or "—"


def span_text(f):
    s = f["kv_gap_span"]
    return "—" if not s else f"第 {s['from']} → {s['to']} 拍释放的刷新之间，其间放弃 {s['refreshes_between']} 个"


def nan(key):
    return float("nan")


def kv(f):
    return f["kv_ready_ms"]["median"] if f["kv_ready_ms"] else nan("kv")


def act(f, key="median"):
    return f["t_action_ms"][key] if f["t_action_ms"] else nan("act")


def gap(f, key):
    return f["kv_gap_ms"][key] if f["kv_gap_ms"] else nan("gap")


def given(f):
    return len(f["unfinished_where"])


# the difference's figures: (the title, a function of the two figures -> the measured value, digits, the unit)
DIFFS = (("按时五拍且零违约 完成口径", lambda a, b: a["within_five_rate"] - b["within_five_rate"], 1, "个百分点"),
         ("按时五拍且零违约 启动口径", lambda a, b: a["within_five_of_started"] - b["within_five_of_started"], 1, "个百分点"),
         ("按时四拍且零违约 完成口径", lambda a, b: a["within_four_rate"] - b["within_four_rate"], 1, "个百分点"),
         ("KV 就绪（中位）", lambda a, b: kv(a) - kv(b), 2, "ms"),
         ("首个动作（中位）", lambda a, b: act(a) - act(b), 2, "ms"),
         ("首个动作（均值）", lambda a, b: act(a, "mean") - act(b, "mean"), 2, "ms"),
         ("首个动作 p95", lambda a, b: act(a, "p95") - act(b, "p95"), 2, "ms"),
         ("首个动作 p99", lambda a, b: act(a, "p99") - act(b, "p99"), 2, "ms"),
         ("前 180 s 完成的刷新", lambda a, b: a["in_180s_completed"] - b["in_180s_completed"], 0, "个"),
         ("前 180 s 按时五拍且零违约", lambda a, b: a["in_180s_ontime_five"] - b["in_180s_ontime_five"], 0, "个"),
         ("KV 更新间隔 中位", lambda a, b: gap(a, "median") - gap(b, "median"), 2, "ms"),
         ("KV 更新间隔 最大", lambda a, b: gap(a, "max") - gap(b, "max"), 2, "ms"),
         ("超过 14 拍的 KV 间隔", lambda a, b: a["kv_gap_over_patience"] - b["kv_gap_over_patience"], 0, "个"),
         ("其中含被放弃刷新的间隔", lambda a, b: a["kv_gap_over_patience_given_up"] - b["kv_gap_over_patience_given_up"], 0, "个"),
         ("最长连续暂停", lambda a, b: a["longest_pause_run"] - b["longest_pause_run"], 0, "拍"),
         ("被放弃的刷新", lambda a, b: given(a) - given(b), 0, "个"),
         ("被放弃刷新已算层数", lambda a, b: a["unfinished_layers_total"] - b["unfinished_layers_total"], 0, "层"),
         ("有效刷新", lambda a, b: a["effective_per_s"] - b["effective_per_s"], 3, "/s"),
         ("按时刷新", lambda a, b: a["ontime_per_s"] - b["ontime_per_s"], 3, "/s"),
         ("k 中位", lambda a, b: a["k_median"] - b["k_median"], 1, "拍"),
         ("暂停的周期", lambda a, b: sum(a["pauses"].values()) - sum(b["pauses"].values()), 0, "个"),
         ("联合违约（Full 对 Full-Q2）", lambda a, b: (a["periods"]["joint_rate"], b["periods"]["joint_rate"]), 1, "%"))
ACTION_KEYS = (("中位", "median"), ("均值", "mean"), ("p95", "p95"), ("p99", "p99"))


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
            "unfinished_layers": "+".join(str(x) for x in f["unfinished_layers"]), "unfinished_layers_total": f["unfinished_layers_total"],
            "unfinished_where": given_up_text(f), "layers_total": f["layers_total"], "periods": f["periods"]["n"],
            "k_median": f["k_median"], "k_hist": " ".join(f"{k}×{n}" for k, n in f["k"].items()),
            "within_by_limit": " / ".join(f"{f['within_by_limit'][k]:.1f}" for k in ("4", "5", "6", "7", "8")),
            "within_started_by_limit": " / ".join(f"{f['within_started_by_limit'][k]:.1f}" for k in ("4", "5", "6", "7", "8")),
            "within_four_pct": f"{f['within_four_rate']:.2f}", "within_five_pct": f"{f['within_five_rate']:.2f}",
            "within_five_started_pct": f"{f['within_five_of_started']:.2f}",
            "first_expert_late_pct": f"{f['first_tick']['expert_rate']:.2f}", "expert_late_pct": f"{f['periods']['expert_rate']:.2f}",
            "joint_late_pct": f"{f['periods']['joint_rate']:.2f}",
            "pauses": sum(f["pauses"].values()), "longest_pause_run": f["longest_pause_run"], "pause_runs": " ".join(f"{k}拍×{n}" for k, n in f["pause_runs"].items()),
            "completion_pct": f"{f['completion_rate']:.2f}",
            "appended_layers": f["appended_layers"],
            "kv_p50_ms": f"{f['kv_ready_ms']['median']:.2f}" if f["kv_ready_ms"] else "", "kv_p99_ms": f"{f['kv_ready_ms']['p99']:.2f}" if f["kv_ready_ms"] else "",
            "action_p50_ms": f"{act(f):.2f}", "action_p99_ms": f"{act(f, 'p99'):.2f}", "action_mean_ms": f"{act(f, 'mean'):.2f}", "action_p95_ms": f"{act(f, 'p95'):.2f}",
            "in_180s_completed": f["in_180s_completed"], "in_180s_ontime_five": f["in_180s_ontime_five"],
            "kv_gap_median_ms": f"{gap(f, 'median'):.2f}" if f["kv_gap_ms"] else "", "kv_gap_p99_ms": f"{gap(f, 'p99'):.2f}" if f["kv_gap_ms"] else "",
            "kv_gap_max_ms": f"{gap(f, 'max'):.2f}" if f["kv_gap_ms"] else "", "kv_gap_max_span": span_text(f),
            "kv_gap_over_patience": f["kv_gap_over_patience"], "kv_gap_over_patience_given_up": f["kv_gap_over_patience_given_up"],
            "span_s": f"{f['window_span_s']:.2f}" if f["window_span_s"] else "", "effective_per_s": f"{f['effective_per_s']:.3f}" if f["effective_per_s"] else "",
            "effective_per_min": f"{f['effective_per_min']:.1f}" if f["effective_per_min"] else "", "ontime_per_s": f"{f['ontime_per_s']:.3f}" if f["ontime_per_s"] else "",
            "first_reader_p50_ms": f"{f['first_reader_ms']['median']:.2f}" if f["first_reader_ms"] else "",
            "inherited_p50_ms": f"{f['inherited_ms']['median']:.2f}" if f["inherited_ms"] else "", "inherited_p99_ms": f"{f['inherited_ms']['p99']:.2f}" if f["inherited_ms"] else "",
            "min_joint_margin_ms": f"{min(on.PERIODS[0] - float(r['period_response_wall_ms']) for r in periods):.2f}" if periods else "",
            "quotas_run": "；".join(f"{k} ×{v}" for k, v in f["quotas_run"].items()),
            "origins": "；".join(f"{k} ×{v}" for k, v in f["origins"].items()),
            "decision_p99_ms": f"{f['decision_ms']['p99']:.4f}", "capture_seconds": f["capture_seconds"],
            "exp_k_median": e["k_median"], "exp_within_four_pct": f"{e['within_four_rate']:.2f}", "exp_within_five_pct": f"{e['within_five_rate']:.2f}",
            "exp_within_five_started_pct": f"{e['within_five_of_started']:.2f}",
            "exp_expert_late_pct": f"{e['periods']['expert_rate']:.2f}", "exp_joint_late_pct": f"{e['periods']['joint_rate']:.2f}",
            "exp_kv_p50_ms": f"{kv(e):.2f}" if e["kv_ready_ms"] else "",
            "exp_action_p50_ms": f"{act(e):.2f}", "exp_action_mean_ms": f"{act(e, 'mean'):.2f}", "exp_action_p95_ms": f"{act(e, 'p95'):.2f}", "exp_action_p99_ms": f"{act(e, 'p99'):.2f}",
            "exp_pauses": sum(e["pauses"].values()), "exp_longest_pause_run": e["longest_pause_run"], "exp_appended_layers": e["appended_layers"],
            "exp_unfinished": given(e), "exp_unfinished_layers_total": e["unfinished_layers_total"],
            "exp_in_180s_completed": e["in_180s_completed"], "exp_in_180s_ontime_five": e["in_180s_ontime_five"],
            "exp_kv_gap_median_ms": f"{gap(e, 'median'):.2f}" if e["kv_gap_ms"] else "",
            "exp_kv_gap_max_ms": f"{gap(e, 'max'):.2f}" if e["kv_gap_ms"] else "", "exp_kv_gap_over_patience": e["kv_gap_over_patience"], "exp_kv_gap_over_patience_given_up": e["kv_gap_over_patience_given_up"],
            "exp_effective_per_s": f"{e['effective_per_s']:.3f}" if e["effective_per_s"] else "",
            "exp_ontime_per_s": f"{e['ontime_per_s']:.3f}" if e["ontime_per_s"] else ""}


def figures_of_folder(folder):
    """A measured folder's figures with this batch's figures_of from its own rows ({} where its records are not all there)."""
    folder = pathlib.Path(folder)
    rows = lambda kind: list(csv.DictReader(open(folder / f"{kind}_P{on.PERIODS[0]:g}.csv"))) if (folder / f"{kind}_P{on.PERIODS[0]:g}.csv").exists() else []   # noqa: E731
    if not (folder / f"refreshes_P{on.PERIODS[0]:g}.csv").exists():
        return None
    return on.figures_of(rows("periods"), rows("refreshes"), rows("incomplete"))


def first_figures():
    """Step 6.5's L2 attempts over the original sequence, read with this batch's figures_of: {label: {attempt: (figures, the
    largest wait overshoot in ms)}}; {} where that batch's folder is not beside."""
    if "first" not in READ:
        out = {}
        for label, name in FIRST.items():
            for attempt in FIRST_ATTEMPTS:
                f = figures_of_folder(S65 / f"{name}.attempt{attempt}")
                if f is None:
                    continue
                path = S65 / f"{name}.attempt{attempt}" / f"periods_P{on.PERIODS[0]:g}.csv"
                over = max((float(r["loss_ms"]) - float(r["seq_ms"]) for r in csv.DictReader(open(path)) if r["seq_ms"] and r["loss_ms"]), default=None)
                out.setdefault(label, {})[attempt] = (f, over)
        READ["first"] = out
    return READ["first"]


def original_figures():
    """The original L2 sequence (Step 6.5's, seed 20261219) on the frozen times, both policies: {label: figures}; {} where that
    batch's folder or the loop is not beside."""
    if "original" not in READ:
        out = {}
        path = S65 / "seq_L2.txt"
        if path.exists() and on.REPLAY:
            values = [float(l.split("#", 1)[0]) for l in path.read_text().splitlines() if l.split("#", 1)[0].strip()]
            for label in LABELS:
                periods, _lead, refresh, unfinished = on.online_fake.World(on.REPLAY).run(
                    on.policy(), on.POLICIES[label][0], 0.0, refreshes=on.REFRESHES, lead_in=on.LEAD_IN, jitter=0.0, append="none",
                    append_overhead=1.0, release_every=None, refresh_release="after",
                    loss_sequence={"values": values, "sha256": "—", "name": "seq_L2.txt"})[1:5]
                out[label] = on.figures_of(periods, refresh, unfinished)
        READ["original"] = out
    return READ["original"]


LONG = ("被放弃的刷新：位置、暂停、已算层数", "最长的间隔跨过什么", "k 的分布", "暂停段的长度 {拍: 段数}", "各配额使用的周期数")   # the rows printed a policy a line


def table(base=HERE):
    """-> (the text, the rows of on_results.csv)."""
    base = pathlib.Path(base)
    got = [w["window"] for w in on.formal() if (base / w["window"]).is_dir()]
    rows = [row_of(name, base) for name in got]
    by = {r["window"]: r for r in rows}
    n_all = len(on.formal())
    L = [f"Step 6.5.3 — L2 验证（板上实测）：Full-Q2 与 Full，三条新序列，P = 180 ms，X = 0，每窗 {on.REFRESHES} 刷新", "=" * 110,
         f"环境 {on.ENVIRONMENT_TEXT['L2']}；每条序列一个文件（该序列的两窗读同一个文件，按周期释放序号逐拍注入；lead-in 8 拍也带序列的损失）：",
         "  " + "；".join(f"{r} {on.sequence_meta(f's653-{r}-Full')['sha256'][:12]}…（种子 {on.sequence_meta(f's653-{r}-Full')['seed']}）" for r in ROUNDS),
         "两种策略同一原计划（SigLIP+2 | 6 | 6 | 4，2/6）、同一组捕获的图（配额 1、2）、同一性能模型（guard）、同一目标函数与安全余量（δ = 3 ms）— 与 Step 6.5 / 6.5.2 相同，只差表。",
         f"已测得 {len(rows)} / {n_all} 窗，其中通过检查 {sum(r['check'] == 'PASS' for r in rows)} 窗；括号里 = 同一序列在冻结时间上的结果（on.expect，待检验的预期）。", ""]

    # ---- 1. a table a sequence ----------------------------------------------------------------------------------------
    for i, r in enumerate(ROUNDS):
        names = [n for n in got if on.window(n)["round"] == r]
        if not names:
            continue
        L.append(f"1.{i + 1} 第 {r} 条序列（{on.ROUND_TEXT[r]}）— 一列一种策略：实测（冻结时间上的）")
        head = ["指标"] + [on.label(n) for n in names]
        widths = [42] + [max(len(h) + 2, 27) for h in head[1:]]
        L.append("  " + head[0].ljust(widths[0]) + "  ".join(h.rjust(widths[i]) for i, h in enumerate(head[1:], 1)))
        f_of = lambda n: read(n, base)[2]   # noqa: E731
        by_limit = lambda f, key: " / ".join(f"{f[key][k]:.1f}" for k in ("4", "5", "6", "7", "8"))   # noqa: E731
        metrics = [("启动 / 完成 / 放弃", lambda f: f"{f['refreshes_started']} / {f['refreshes_completed']} / {given(f)}", ""),
                   ("被放弃的刷新：位置、暂停、已算层数", lambda f: given_up_text(f), ""),
                   ("被放弃刷新已计算层数（合计）", lambda f: str(f["unfinished_layers_total"]), ""),
                   ("L_total = 18 × 完成 + Σ 未完成", lambda f: f"{f['layers_total']} = 18 × {f['refreshes_completed']} + {f['unfinished_layers_total']}", ""),
                   ("计费周期数", lambda f: str(f["periods"]["n"]), ""),
                   ("k 中位", lambda f: f"{f['k_median']:g}", ""),
                   ("k 的分布", lambda f: hist_text(f["k"]), ""),
                   ("按时 N 拍且零违约 % 完成口径 N = 4…8", lambda f: by_limit(f, "within_by_limit"), ""),
                   ("按时 N 拍且零违约 % 启动口径 N = 4…8", lambda f: by_limit(f, "within_started_by_limit"), ""),
                   ("按时四拍且零违约 % 完成口径", lambda f: pct(f["within_four_rate"]), ""),
                   ("按时五拍且零违约 % 完成口径", lambda f: pct(f["within_five_rate"]), ""),
                   ("按时五拍且零违约 % 启动口径", lambda f: pct(f["within_five_of_started"]), ""),
                   ("完成率 %（启动口径）", lambda f: pct(f["completion_rate"]), ""),
                   ("首拍 Expert 违约 %", lambda f: pct(f["first_tick"]["expert_rate"]), ""),
                   ("全部周期 Expert 违约 %", lambda f: pct(f["periods"]["expert_rate"]), ""),
                   ("联合违约 %", lambda f: pct(f["periods"]["joint_rate"]), ""),
                   ("暂停的周期数", lambda f: str(sum(f["pauses"].values())), ""),
                   ("最长连续暂停 拍", lambda f: str(f["longest_pause_run"]), ""),
                   ("暂停段的长度 {拍: 段数}", lambda f: " ".join(f"{k}:{n}" for k, n in f["pause_runs"].items()), ""),
                   ("KV 就绪 中位/p99 ms", lambda f: f"{f['kv_ready_ms']['median']:.1f} / {f['kv_ready_ms']['p99']:.1f}" if f["kv_ready_ms"] else "—", ""),
                   ("首个动作 中位/p99 ms", lambda f: f"{act(f):.1f} / {act(f, 'p99'):.1f}", ""),
                   ("首个动作 均值 ms", lambda f: f"{act(f, 'mean'):.1f}", ""),
                   ("首个动作 p95 ms", lambda f: f"{act(f, 'p95'):.1f}", ""),
                   (f"前 {on.WINDOW_S:g} s 完成的刷新数", lambda f: str(f["in_180s_completed"]), ""),
                   (f"前 {on.WINDOW_S:g} s 按时五拍且零违约的刷新数", lambda f: str(f["in_180s_ontime_five"]), ""),
                   ("KV 更新间隔 中位/p99 ms", lambda f: f"{gap(f, 'median'):.1f} / {gap(f, 'p99'):.1f}" if f["kv_gap_ms"] else "—", ""),
                   ("KV 更新间隔 最大 ms", lambda f: f"{gap(f, 'max'):.2f}" if f["kv_gap_ms"] else "—", ""),
                   ("最长的间隔跨过什么", lambda f: span_text(f), ""),
                   (f"超过 {on.PATIENCE} 拍的 KV 间隔 个数（其中含被放弃的刷新）", lambda f: f"{f['kv_gap_over_patience']}（{f['kv_gap_over_patience_given_up']}）", ""),
                   ("计费段 s（墙上时钟）", lambda f: f"{f['window_span_s']:.2f}" if f["window_span_s"] else "—", ""),
                   ("有效刷新 /s、/min", lambda f: f"{f['effective_per_s']:.3f}、{f['effective_per_min']:.1f}" if f["effective_per_s"] else "—", ""),
                   ("按时五拍的刷新 /s", lambda f: f"{f['ontime_per_s']:.3f}" if f["ontime_per_s"] else "—", ""),
                   ("继承积压 中位/p99 ms", lambda f: short(f["inherited_ms"]) if f["inherited_ms"] else "—", ""),
                   ("追加的层数", lambda f: str(f["appended_layers"]), ""),
                   ("各配额使用的周期数", lambda f: "；".join(f"{k} ×{v}" for k, v in f["quotas_run"].items()), ""),
                   ("k 的分布（冻结时间上）", lambda f: hist_text(f["expected"]["k"]), "")]
        for title, fn, _u in metrics:
            if title in LONG:      # a text a policy: one indented line each
                L.append("  " + title)
                for n in names:
                    L.append(f"      {on.label(n):8s} {fn(f_of(n))}（{fn(f_of(n)['expected'])}）")
                continue
            cells = []
            for n in names:
                f = f_of(n)
                cells.append(f"{fn(f)}（{fn(f['expected'])}）" if not title.startswith("k 的分布（冻结") else fn(f))
            L.append("  " + title.ljust(widths[0]) + "  ".join(c.rjust(widths[i]) for i, c in enumerate(cells, 1)))
        L.append("")

    # ---- 2. Full − Full-Q2 a sequence ---------------------------------------------------------------------------------
    L.append("2. Full − Full-Q2（动态配额的独立价值）：一条序列一行 — 实测（冻结时间上的）；只对通过检查的窗做差")
    differences = {title: [] for title, _f, _d, _u in DIFFS}
    for r in ROUNDS:
        here = {on.label(n): n for n in got if on.window(n)["round"] == r and by[n]["check"] == "PASS"}
        if len(here) < 2:
            continue
        fa, fb = read(here["Full"], base)[2], read(here["Full-Q2"], base)[2]
        ea, eb = fa["expected"], fb["expected"]
        L.append(f"  {r}（{on.ROUND_TEXT[r]}）")
        for title, diff, digits, unit in DIFFS:
            x, y = diff(fa, fb), diff(ea, eb)
            if title.startswith("联合违约"):
                L.append(f"     {title:30s} {x[0]:.2f} 对 {x[1]:.2f} %（冻结时间上 {y[0]:.2f} 对 {y[1]:.2f}）")
                continue
            differences[title].append((x, y))
            L.append(f"     {title:30s} {x:+.{digits}f}（{y:+.{digits}f}）{unit}")
        L.append("")
    n_pairs = max(len(v) for v in differences.values() if v)
    if n_pairs:
        L.append(f"  {'三条' if n_pairs == 3 else n_pairs}序列合起来（实测的差：均值、最小、最大；冻结时间上的均值）")
        for title, values in differences.items():
            if len(values) != n_pairs:
                continue
            digits = next(d for t, _f, d, _u in DIFFS if t == title)
            unit = next(u for t, _f, d, u in DIFFS if t == title)
            xs = [x for x, _y in values]
            same = sum(1 for x, y in values if (x > 0) == (y > 0) or (x == 0 and y == 0))
            L.append(f"     {title:30s} {sum(xs) / len(xs):+.{digits}f}（{sum(y for _x, y in values) / len(values):+.{digits}f}），最小 {min(xs):+.{digits}f}，最大 {max(xs):+.{digits}f} {unit}；"
                     f"方向与冻结时间一致 {same} / {n_pairs}")
        L.append("")

    # ---- 3. the user's three questions ---------------------------------------------------------------------------------
    L.append("3. 三个问题的读数（你的 6.2，2026-12-18；以实测为准，括号里 = 冻结时间上的）")
    pairs = {r: (read(n, base)[2], read(next(m for m in got if on.window(m)["round"] == r and on.label(m) == "Full-Q2"), base)[2])
             for r in ROUNDS for n in got if on.window(n)["round"] == r and on.label(n) == "Full" and by[n]["check"] == "PASS"
             if any(on.window(m)["round"] == r and on.label(m) == "Full-Q2" and by[m]["check"] == "PASS" for m in got)}
    if pairs:
        L.append("  问题 1  动态配额在连续随机时间损失下是否仍然有效 — 按时五拍且零违约，Full − Full-Q2：")
        for r, (a, b) in pairs.items():
            L.append(f"     {r}  完成口径 {a['within_five_rate'] - b['within_five_rate']:+.1f} 个百分点（{a['expected']['within_five_rate'] - b['expected']['within_five_rate']:+.1f}），"
                     f"启动口径 {a['within_five_of_started'] - b['within_five_of_started']:+.1f}（{a['expected']['within_five_of_started'] - b['expected']['within_five_of_started']:+.1f}）；"
                     f"按时率 {a['within_five_rate']:.1f} 对 {b['within_five_rate']:.1f} %；前 180 s 按时五拍 {a['in_180s_ontime_five']} 对 {b['in_180s_ontime_five']}")
        pos = {key: sum(1 for a, b in pairs.values() if (a[key] - b[key]) > 0) for key in ("within_five_rate", "within_five_of_started")}
        L.append(f"     为正的序列：完成口径 {pos['within_five_rate']} / {len(pairs)}，启动口径 {pos['within_five_of_started']} / {len(pairs)}。")
        L.append("  问题 2  首轮的 155 ms 首个动作改善能否重复 — Full − Full-Q2 的首个动作差，四个统计量分开读：")
        for r, (a, b) in pairs.items():
            L.append("     " + r + "  " + "，".join(f"{text} {act(a, key) - act(b, key):+.1f}（{act(a['expected'], key) - act(b['expected'], key):+.1f}）" for text, key in ACTION_KEYS)
                     + f" ms；k 中位 {a['k_median']:g} 对 {b['k_median']:g}（{a['expected']['k_median']:g} 对 {b['expected']['k_median']:g}）")
        neg = {key: sum(1 for a, b in pairs.values() if act(a, key) - act(b, key) < 0) for _t, key in ACTION_KEYS}
        kind = sum(1 for a, b in pairs.values() if act(a) - act(b) <= -HALF_PERIOD)
        L.append(f"     差为负（Full 早）的序列：中位 {neg['median']} / {len(pairs)}，均值 {neg['mean']} / {len(pairs)}，p95 {neg['p95']} / {len(pairs)}，p99 {neg['p99']} / {len(pairs)}；"
                 f"中位差到半个周期（{HALF_PERIOD:g} ms）以上的：{kind} / {len(pairs)}。")
        L.append(f"  问题 3  零违约下是否有过长的刷新停滞 — 每窗：联合违约率、最长的 KV 更新间隔与它跨过的刷新、超过 {on.PATIENCE} 拍的间隔数、最长连续暂停、被放弃的刷新：")
        for n in got:
            f = read(n, base)[2]
            if by[n]["check"] != "PASS":
                continue
            e = f["expected"]
            L.append(f"     {on.window(n)['round']} {on.label(n):8s} 联合违约 {f['periods']['joint_rate']:.2f} %（{e['periods']['joint_rate']:.2f}）；最长间隔 {gap(f, 'max'):.0f} ms（{gap(e, 'max'):.0f}），{span_text(f)}；"
                     f"超过 {on.PATIENCE} 拍的间隔 {f['kv_gap_over_patience']} 个（{e['kv_gap_over_patience']}），其中含被放弃的刷新 {f['kv_gap_over_patience_given_up']} 个（{e['kv_gap_over_patience_given_up']}）；最长连续暂停 {f['longest_pause_run']} 拍（{e['longest_pause_run']}）；"
                     f"被放弃 {given(f)} 个、已算 {f['unfinished_layers_total']} 层（{given(e)} 个、{e['unfinished_layers_total']} 层）")
        longer = sum(1 for a, b in pairs.values() if gap(a, "max") - gap(b, "max") > ONE_PERIOD)
        L.append(f"     Full 的最长间隔比 Full-Q2 长过一拍（{ONE_PERIOD:g} ms）的序列：{longer} / {len(pairs)}；"
                 f"最长间隔之差（Full − Full-Q2）：{'；'.join(f'{r} {gap(a, 'max') - gap(b, 'max'):+.0f} ms' for r, (a, b) in pairs.items())}。")
    else:
        L.append("  （还没有一对通过检查的窗。）")
    L.append("")

    # ---- 4. the first round: Step 6.5's L2 windows over the original sequence --------------------------------------------
    first, original = first_figures(), original_figures()
    L.append("4. 首轮对照：Step 6.5 的 L2（原始序列，种子 20261219，每格一窗，按 A1 读）— 用这一批的数字定义重读；同一序列在冻结时间上的结果")
    if first and "Full-Q2" in first and "Full" in first:
        L.append("  策略          尝试  最大等待超出 ms  按时五拍 % 完成/启动口径  k 中位  被放弃（层）     KV 就绪   首个动作 中位 / 均值 / p95 / p99 ms   前 180 s 完成 / 按时五拍  最长连续暂停  最长 KV 间隔  超过 14 拍的间隔  配额的周期")
        for label in ("Full-Q2", "Full"):
            for attempt, (f, over) in first[label].items():
                L.append(f"  {label:12s}  {attempt}     {over:6.2f}{'（第 25 行拒）' if over is not None and over > on.LOSS_OVER else '':10s}  {f['within_five_rate']:.2f} / {f['within_five_of_started']:.2f}       "
                         f"{f['k_median']:g}      {given(f)}（{f['unfinished_layers_total']}）      {kv(f):8.1f}   {act(f):.1f} / {act(f, 'mean'):.1f} / {act(f, 'p95'):.1f} / {act(f, 'p99'):.1f}        "
                         f"{f['in_180s_completed']:3d} / {f['in_180s_ontime_five']:3d}            {f['longest_pause_run']:2d}        {gap(f, 'max'):.0f}          {f['kv_gap_over_patience']}          "
                         + "；".join(f"{k} ×{v}" for k, v in f["quotas_run"].items()))
        a, b = first["Full"][1][0], first["Full-Q2"][1][0]
        L.append("  首轮（各自的第 1 次尝试）Full − Full-Q2：" + "；".join(f"{title} {fn(a, b):+.{d}f}" for title, fn, d, _u in DIFFS if not title.startswith("联合违约")))
    if original:
        a, b = original["Full"], original["Full-Q2"]
        L.append("  同一序列在冻结时间上 Full-Q2：" + f"按时五拍 {b['within_five_rate']:.1f} %，k 中位 {b['k_median']:g}，KV 就绪 {kv(b):.1f}，首个动作 {act(b):.1f} / {act(b, 'mean'):.1f} / {act(b, 'p95'):.1f} / {act(b, 'p99'):.1f}，被放弃 {given(b)} 个；")
        L.append("                  冻结时间上 Full ：" + f"按时五拍 {a['within_five_rate']:.1f} %，k 中位 {a['k_median']:g}，KV 就绪 {kv(a):.1f}，首个动作 {act(a):.1f} / {act(a, 'mean'):.1f} / {act(a, 'p95'):.1f} / {act(a, 'p99'):.1f}，被放弃 {given(a)} 个；"
                 + "差：" + "；".join(f"{title} {fn(a, b):+.{d}f}" for title, fn, d, _u in DIFFS if not title.startswith("联合违约")))
    if not first:
        L.append("  （Step 6.5 的文件夹不在旁边，或它的 L2 记录不全：不出这一节。）")
    L.append("")

    # ---- 5. a window a block -----------------------------------------------------------------------------------------
    L.append("5. 逐窗：实际 TPC 配额、每拍 PG 层数、发射最多的边、来源、暂停、最小余量（计费周期；配额 = 执行方式 VLM TPC/Expert TPC）")
    for name in got:
        w, f = on.window(name), read(name, base)[2]
        L.append(f"  {name} — 第 {w['round']} 条序列（{on.ROUND_TEXT[w['round']]}），{on.label(name)}（policy {f['policy']}，append {f['append']}），序列 {f['sequence']}；检查 {by[name]['check']}")
        L.append(f"     跑过的配额：{'；'.join(f'{k} ×{v}' for k, v in f['quotas_run'].items())}；来源：{'；'.join(f'{k} ×{v}' for k, v in f['origins'].items())}；"
                 f"发射最多的边：{'；'.join(f'{e.split('/')[1]}@{e.split('/')[2]}/8 ×{n}' for e, n in list(f['edges_run'].items())[:6])}")
        L.append(f"     每拍 PG 层数中位：{' | '.join(f'{t}:{one_tick['layers_median']:g}' for t, one_tick in f['by_tick'].items())}；暂停 {pauses(f)}，最长连续 {f['longest_pause_run']} 拍；"
                 f"最小联合余量 {by[name]['min_joint_margin_ms']} ms；这些周期的序列值 {on.say(f['seq_ms'], 3)} ms，等待超出序列 {on.say(f['loss_overhang_ms'], 3)} ms")
        L.append(f"     决策 {on.say(f['decision_ms'], 4)} ms；图捕获 {f['capture_seconds']} s；峰值 RSS {(f['memory'] or {}).get('peak_rss_gib', '—')} GiB")
        L.append("")

    # ---- 6. how to read ----------------------------------------------------------------------------------------------
    L += ["6. 读法",
          "  - 每条序列两窗读同一个文件：Full 与 Full-Q2 的比较是配对的（同一拍面对同一个损失），差别只来自策略；三条序列是三次配对的重复。",
          "  - 「按时 N 拍且零违约」= 拍数 ≤ N 且该刷新各拍 Expert 与联合都不超期的刷新占比。完成口径只数完成的刷新；启动口径把被放弃的刷新也算在分母里（不算按时）。",
          "    L2 下两个口径不同：被放弃的刷新在这里是常态（冻结时间上每条序列都有）。",
          "  - 首个动作的中位数由 k 的中位数定（(k − 1) × 180 + 一拍的尾），两个策略的 k 中位相差 1 时，中位数之差就量化成约 ±155 或 ±180 ms，相差 0 时约 0；",
          "    均值、p95、p99 不受这一跳变影响 — 四个一起读。",
          f"  - 前 {on.WINDOW_S:g} s = 原计划（k = 4）跑完 250 个刷新所需的时间：完成数与其中按时五拍的数是同一段时间长度下的对照；一个刷新按它的发布时刻（释放时钟 + t_publish_ms）计入。",
          f"  - KV 更新间隔 = 相邻两次发布之间的空档 = 后一个刷新从释放到发布的拍数，加上其间被放弃的刷新占的拍数。最长的一段写明它跨过了什么。",
          f"    超过 {on.PATIENCE} 拍（{on.PATIENCE * ONE_PERIOD:g} ms）的间隔只有两种来处：其间有被放弃的刷新，或后一个刷新自己跑满了 15 拍（回路上限：{on.PATIENCE} 拍之后",
          "    仍在暂停的刷新被放弃）— 表里分开数。被放弃的刷新已算的层数是无效计算；它的位置、暂停拍数在表里。",
          "  - 冻结时间上的结果与实测的差别来自板上各边的实际时间与模型的差别（Step 6.5 量到：1/7 一侧的 Expert 任务板上比模型慢 1.75–2.06 ms）；",
          "    每一拍的决策都按那一拍实测的 d 查冻结表做出，检查逐拍重算。",
          "  - 结果的接受由你定。",
          "（本文件由 on_table.py 生成。）"]
    return "\n".join(L) + "\n", rows


def main():
    base = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE
    text, rows = table(base)
    (HERE / "on_table.txt").write_text(text)
    if rows:
        with open(HERE / "on_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(text)
    print(f"wrote on_table.txt{' and on_results.csv' if rows else ''}")


if __name__ == "__main__":
    main()
