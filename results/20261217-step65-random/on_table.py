#!/usr/bin/env python3
"""Step 6.5's tables (results/20261217-step65-random): the six policies of the user's table under the four loss
environments, every window read back through on.check.

    python3 -B on_table.py [the batch folder]      (default: this script's folder) -> on_table.txt, on_results.csv

1. 每个环境一张表 — a metric a row, a policy a column (measured, and in brackets what the sequence gives on the frozen
   times: on.expect): the periods a refresh took, the four- and five-period rates with no period over P, the first
   period's and all periods' violation rates, the completion, the pauses, the KV's ready time, the first action on the
   new KV, the inherited backlog, the appended layers.
2. 五个差 a environment — Full-Q2 − Fixed (fewer layers, a serial period, a pause), Full − Full-Q2 (the quota: the
   user's ablation), Full+Return − Full (the opportunistic return), Layers − Full (a forced edge against a pause),
   Quota − Fixed (another quota at the plan's boundaries: none is ever taken).
3. 逐窗 — what each window's periods ran: the TPC quotas, the PaliGemma layers by period of a refresh, the edges most
   run, the origins, the pauses, the smallest margins.
4. 读法.
"""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402

LABELS = tuple(on.POLICIES)                 # the user's order
READ = {}


def read(name, base=HERE):
    """A window's check: (the rows, the failed ones' names, the figures)."""
    if name not in READ:
        rows, failed, figures = on.check(pathlib.Path(base) / name, name)
        READ[name] = (rows, failed, figures)
    return READ[name]


def short(d, digits=1):
    return "—" if d is None else f"{d['median']:.{digits}f} / {d['p99']:.{digits}f}"


def pct(x, digits=1):
    return "—" if x != x else f"{x:.{digits}f}"


def hist_text(h):
    return " ".join(f"{k}×{n}" for k, n in h.items())


def pauses(figures):
    return str(sum(figures["pauses"].values()))


def row_of(name, base=HERE):
    """A window's figures as one flat row (on_results.csv, the tables' columns)."""
    w = on.window(name)
    rows, failed, f = read(name, base)
    e = f["expected"]
    periods = [r for r in csv.DictReader(open(pathlib.Path(base) / name / "periods_P180.csv")) if r["refresh"] != ""]
    return {"window": name, "env": w["env"], "label": on.label(name), "policy": f["policy"], "append": f["append"],
            "sequence": f["sequence"], "sequence_sha256": f["sequence_sha256"][:16], "check": "PASS" if not failed else "FAIL",
            "refreshes": f["refreshes_completed"], "started": f["refreshes_started"], "periods": f["periods"]["n"],
            "k_median": f["k_median"], "k_hist": " ".join(f"{k}×{n}" for k, n in f["k"].items()),
            "within_four_pct": f"{f['within_four_rate']:.2f}", "within_five_pct": f"{f['within_five_rate']:.2f}",
            "first_expert_late_pct": f"{f['first_tick']['expert_rate']:.2f}", "expert_late_pct": f"{f['periods']['expert_rate']:.2f}",
            "joint_late_pct": f"{f['periods']['joint_rate']:.2f}",
            "pauses": sum(f["pauses"].values()), "completion_pct": f"{f['completion_rate']:.2f}",
            "appended_layers": f["appended_layers"],
            "kv_p50_ms": f"{f['kv_ready_ms']['median']:.2f}" if f["kv_ready_ms"] else "", "kv_p99_ms": f"{f['kv_ready_ms']['p99']:.2f}" if f["kv_ready_ms"] else "",
            "action_p50_ms": f"{f['t_action_ms']['median']:.2f}" if f["t_action_ms"] else "", "action_p99_ms": f"{f['t_action_ms']['p99']:.2f}" if f["t_action_ms"] else "",
            "first_reader_p50_ms": f"{f['first_reader_ms']['median']:.2f}" if f["first_reader_ms"] else "",
            "inherited_p50_ms": f"{f['inherited_ms']['median']:.2f}" if f["inherited_ms"] else "", "inherited_p99_ms": f"{f['inherited_ms']['p99']:.2f}" if f["inherited_ms"] else "",
            "min_joint_margin_ms": f"{min(180.0 - float(r['period_response_wall_ms']) for r in periods):.2f}" if periods else "",
            "quotas_run": "；".join(f"{k} ×{v}" for k, v in f["quotas_run"].items()),
            "origins": "；".join(f"{k} ×{v}" for k, v in f["origins"].items()),
            "decision_p99_ms": f"{f['decision_ms']['p99']:.4f}", "capture_seconds": f["capture_seconds"],
            "exp_k_median": e["k_median"], "exp_within_four_pct": f"{e['within_four_rate']:.2f}", "exp_within_five_pct": f"{e['within_five_rate']:.2f}",
            "exp_expert_late_pct": f"{e['periods']['expert_rate']:.2f}", "exp_joint_late_pct": f"{e['periods']['joint_rate']:.2f}",
            "exp_kv_p50_ms": f"{e['kv_ready_ms']['median']:.2f}" if e["kv_ready_ms"] else "",
            "exp_action_p50_ms": f"{e['t_action_ms']['median']:.2f}" if e["t_action_ms"] else "",
            "exp_pauses": sum(e["pauses"].values()), "exp_appended_layers": e["appended_layers"]}


def kv(f):
    return f["kv_ready_ms"]["median"] if f["kv_ready_ms"] else float("nan")


def act(f):
    return f["t_action_ms"]["median"] if f["t_action_ms"] else float("nan")


def table(base=HERE):
    """-> (the text, the rows of on_results.csv)."""
    got = [w["window"] for w in on.windows() if (pathlib.Path(base) / w["window"]).is_dir()]
    rows = [row_of(name, base) for name in got]
    by = {r["window"]: r for r in rows}
    done = sum(r["check"] == "PASS" for r in rows)
    L = [f"Step 6.5 — 随机扰动下的调度性能（板上实测）：四个环境 × 六种策略，P = 180 ms，X = 0（损失全部来自序列），每窗 {on.REFRESHES} 刷新",
         "=" * 110,
         "每个环境一个序列文件（同环境的六窗读同一个文件，按周期释放序号逐拍注入；lead-in 8 拍也带序列的损失）：",
         "  " + "；".join(f"{env} {on.ENVIRONMENT_TEXT[env]}（{on.sequence_meta(None, f'seq_{env}.txt')['sha256'][:12]}…）" for env in on.ENVIRONMENTS),
         "六种策略同一原计划（SigLIP+2 | 6 | 6 | 4，2/6）、同一组捕获的图（配额 1、2）、同一性能模型（guard）、同一目标函数与安全余量（δ = 3 ms）。",
         f"已测得 {len(rows)} / 24 窗，其中通过检查 {sum(r['check'] == 'PASS' for r in rows)} 窗；括号里 = 同一序列在冻结时间上的结果（on.expect，待检验的预期）。", ""]

    # ---- 1. a table an environment ----------------------------------------------------------------------------------
    for env in on.ENVIRONMENTS:
        names = [n for n in got if on.window(n)["env"] == env]
        if not names:
            continue
        L.append(f"1{env[1]}. {env}（{on.ENVIRONMENT_TEXT[env]}）— 一列一种策略：实测（冻结时间上的）")
        head = ["指标"] + [on.label(n) for n in names]
        widths = [26] + [max(len(h) + 2, 22) for h in head[1:]]
        L.append("  " + head[0].ljust(widths[0]) + "  ".join(h.rjust(widths[i]) for i, h in enumerate(head[1:], 1)))
        metrics = [("k 中位", lambda f: f"{f['k_median']:g}"),
                   ("按时四拍且零违约 %", lambda f: pct(f["within_four_rate"])),
                   ("按时五拍且零违约 %", lambda f: pct(f["within_five_rate"])),
                   ("首拍 Expert 违约 %", lambda f: pct(f["first_tick"]["expert_rate"])),
                   ("全部周期 Expert 违约 %", lambda f: pct(f["periods"]["expert_rate"])),
                   ("联合违约 %", lambda f: pct(f["periods"]["joint_rate"])),
                   ("完成率 %", lambda f: pct(f["completion_rate"])),
                   ("暂停的周期数", lambda f: pauses(f)),
                   ("KV 就绪 中位/p99 ms", lambda f: short(f["kv_ready_ms"])),
                   ("首个动作 中位/p99 ms", lambda f: short(f["t_action_ms"])),
                   ("继承积压 中位/p99 ms", lambda f: short(f["inherited_ms"], 2)),
                   ("追加的层数", lambda f: str(f["appended_layers"]))]
        for title, mine in metrics:
            cells = [f"{mine(read(n, base)[2])}（{mine(read(n, base)[2]['expected'])}）" for n in names]
            L.append("  " + title.ljust(widths[0]) + "  ".join(c.rjust(widths[i]) for i, c in enumerate(cells, 1)))
        cells = [f"{hist_text(read(n, base)[2]['k'])}" for n in names]
        L.append("  " + "k 的分布".ljust(widths[0]) + "  ".join(c.rjust(widths[i]) for i, c in enumerate(cells, 1)))
        cells = [f"{hist_text(read(n, base)[2]['expected']['k'])}" for n in names]
        L.append("  " + "k 的分布（冻结时间上）".ljust(widths[0]) + "  ".join(c.rjust(widths[i]) for i, c in enumerate(cells, 1)))
        L.append("")

    # ---- 2. the differences a environment ---------------------------------------------------------------------------
    L.append("2. 五个差（实测；括号里是冻结时间上的；只对通过检查的窗做差）")
    pairs = (("Full-Q2 − Fixed", "Full-Q2", "Fixed", "减层、串行周期与暂停对原计划"),
             ("Full − Full-Q2", "Full", "Full-Q2", "动态配额的独立价值（你的消融组）"),
             ("Full+Return − Full", "Full+Return", "Full", "机会式追加"),
             ("Layers − Full", "Layers", "Full", "无可发射的边时：强制发射对暂停"),
             ("Quota − Fixed", "Quota", "Fixed", "只换配额不换层数"))
    for env in on.ENVIRONMENTS:
        here = {on.label(n): n for n in got if on.window(n)["env"] == env and by[n]["check"] == "PASS"}
        if len(here) < 2:
            continue
        L.append(f"  {env}（{on.ENVIRONMENT_TEXT[env]}）")
        for title, a, b, what in pairs:
            if a not in here or b not in here:
                continue
            fa, fb = read(here[a], base)[2], read(here[b], base)[2]
            ea, eb = fa["expected"], fb["expected"]
            L.append(f"     {title:18s} 按时五拍且零违约 {fa['within_five_rate']:.1f} − {fb['within_five_rate']:.1f} = {fa['within_five_rate'] - fb['within_five_rate']:+.1f}"
                     f"（{ea['within_five_rate'] - eb['within_five_rate']:+.1f}）个百分点；超期周期 {fa['periods']['joint_rate']:.1f} 对 {fb['periods']['joint_rate']:.1f} %；"
                     f"KV 就绪 {kv(fa) - kv(fb):+.2f}（{kv(ea) - kv(eb):+.2f}）ms；首个动作 {act(fa) - act(fb):+.2f}（{act(ea) - act(eb):+.2f}）ms；"
                     f"k 中位 {fa['k_median']:g} 对 {fb['k_median']:g} — {what}")
        L.append("")

    # ---- 3. a window a block -----------------------------------------------------------------------------------------
    L.append("3. 逐窗：实际 TPC 配额、每拍 PG 层数、发射最多的边、来源、暂停、最小余量（计费周期；配额 = 执行方式 VLM TPC/Expert TPC）")
    for name in got:
        w, f = on.window(name), read(name, base)[2]
        L.append(f"  {name} — {w['env']}（{on.ENVIRONMENT_TEXT[w['env']]}），{on.label(name)}（policy {f['policy']}，append {f['append']}），序列 {f['sequence']}；检查 {by[name]['check']}")
        L.append(f"     跑过的配额：{'；'.join(f'{k} ×{v}' for k, v in f['quotas_run'].items())}；来源：{'；'.join(f'{k} ×{v}' for k, v in f['origins'].items())}；"
                 f"发射最多的边：{'；'.join(f'{e.split('/')[1]}@{e.split('/')[2]}/8 ×{n}' for e, n in list(f['edges_run'].items())[:6])}")
        L.append(f"     每拍 PG 层数中位：{' | '.join(f'{t}:{one_tick['layers_median']:g}' for t, one_tick in f['by_tick'].items())}；暂停 {pauses(f)}；"
                 f"最小联合余量 {by[name]['min_joint_margin_ms']} ms；这些周期的序列值 {on.say(f['seq_ms'], 3)} ms；等待超出序列 {on.say(f['loss_overhang_ms'], 3)} ms")
        L.append(f"     决策 {on.say(f['decision_ms'], 4)} ms；图捕获 {f['capture_seconds']} s；峰值 RSS {(f['memory'] or {}).get('peak_rss_gib', '—')} GiB")
        L.append("")

    L += ["4. 读法",
          "  - 每窗一次锁频窗；同一环境的六窗读同一个序列文件：策略之间的比较是配对的（同一拍面对同一个损失），差别只来自策略。",
          "  - 「按时 N 拍且零违约」= 拍数 ≤ N 且该刷新各拍 Expert 与联合都不超期的刷新占比。Fixed / Quota 保持 4 拍，但以违约计。",
          "  - 冻结时间上的结果与实测的差别来自板上各边的实际时间与模型的差别；每一拍的决策都按那一拍实测的 d 查冻结表做出，检查逐拍重算。",
          "  - Quota 在这套表上与 Fixed 逐拍相同（原计划的层边界上没有别的配额被准入或强制选中）：它是 Fixed 的一个重复窗，差值 = 板上漂移的尺度。",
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
