#!/usr/bin/env python3
"""Step 6.3 — the supplementary statistics of the formal windows (offline: reads the windows' CSVs, changes nothing).

    python3 -B on_stats63.py            -> on_stats63.txt, on_stats63_windows.csv, on_stats63_paths.csv, on_stats63_costs.csv
    python3 -B on_stats63.py <folder>   the same on another copy of the batch folder (a dry run's sandbox)

The user's list of 2026-12-17 (the independent review's check.py of the same day for the definitions):
 1. the warm-up appends and the counted-period appends counted apart;
 2. the refreshes grouped by their whole path — a tick's base layers, appended layers, TPC quota, the work left after
    it; a path's count and share;
 3. the GPU append wait (append_gap_ms), the host's rule + launch (append_host_ms), and the effective extra cost
    period_response_wall_ms − both_done_ms − the predicted tail (the frozen table's rule for that prefix and that many
    layers): min / p50 / p99 / max, and how many are over h;
 4. at 200 ms: R2 against R0, R2 against the static k3_D, and the whole paths with and without the tick-2 append —
    the tick-1 count and the following quotas held apart, the whole difference not attributed to the tick-2 append;
 5. at 190 ms: whether R2 moves the VLM completion event, the first read and the first action; whether R3 fires;
 6. a row a window: the Expert and the joint violation, k, the on-time three- and four-tick rates, the VLM completion
    event, the first consumption, the first action, the smallest margins, the inherited backlog.
A violation is a response over P on the tool's own marks: Expert = expert_response_ms, joint = period_response_wall_ms
(the main mark, the host's clock). The warm-up is leadin_P*.csv, the counted periods periods_P*.csv.
"""
import collections
import csv
import json
import pathlib
import sys
import unicodedata

HERE = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent)
sys.path.insert(0, str(HERE))
import on  # noqa: E402

TOTAL = 19   # single-layer sub-blocks a refresh: SigLIP and 18 PaliGemma layers
CN = {"full": "完整调度器", "fixed": "固定计划", "none": "不追加"}
OUT = []
emit = OUT.append
F = float


def q(v, p):
    return on.quantile(v, p) if v else float("nan")


def wide(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def fit(text, width, right=False):
    gap = " " * max(0, width - wide(text))
    return gap + text if right else text + gap


def cell(v, digits=2):
    """min / p50 / p99 / max."""
    if not v:
        return "—"
    return f"{min(v):.{digits}f} / {q(v, .5):.{digits}f} / {q(v, .99):.{digits}f} / {max(v):.{digits}f}"


def p5099(v, digits=2):
    return "—" if not v else f"{q(v, .5):.{digits}f} / {q(v, .99):.{digits}f}"


def hist(counts):
    return "{" + ", ".join(f"{k}×{v}" for k, v in sorted(counts.items())) + "}"


def read(window, name=None):
    """A measured item: the window `window`'s spec read in the folder `name` (a formal window: its own name; an overhead window: overhead-<window>)."""
    spec = on.window(window)
    name = name or window
    P = F(spec["budget_ms"])
    folder = HERE / name
    pfile = folder / f"periods_P{P:g}.csv"
    if not pfile.exists():
        return None
    lfile = folder / f"leadin_P{P:g}.csv"
    return {"window": name, "spec": spec, "P": P, "folder": folder, "overhead": name != window,
            "periods": [r for r in csv.DictReader(open(pfile)) if r["period"] != ""],
            "lead": [r for r in csv.DictReader(open(lfile)) if r["period"] != ""] if lfile.exists() else [],
            "refreshes": list(csv.DictReader(open(folder / f"refreshes_P{P:g}.csv")))}


def short(z):
    """A tick's edge as text: its layers, the TPC quota, the appended layers in brackets."""
    edge = z["edge"].split("/")
    name = edge[1] if len(edge) > 1 else z["status"]
    quota = "" if z["execution"] == "serial" else f"@{z['vlm_tpcs']}"
    app = len(z["appended"].split("+")) if z["appended"] else 0
    return f"{name}{quota}" + (f"[+{app}]" if app else "")


def measures(w):
    """A window's figures: the review's definitions (E / J over P on the tool's marks), the paths, the appends."""
    P, per, ref, spec = w["P"], w["periods"], w["refreshes"], w["spec"]
    e = lambda z: F(z["expert_response_ms"]) > P   # noqa: E731
    j = lambda z: F(z["period_response_wall_ms"]) > P   # noqa: E731
    first = [z for z in per if z["tick"] == "1"]
    m = {"refreshes": len(ref), "periods": len(per), "k": collections.Counter(int(a["k"]) for a in ref),
         "E1": sum(map(e, first)), "J1": sum(map(j, first)), "E": sum(map(e, per)), "J": sum(map(j, per))}
    timely = {3: 0, 4: 0}
    paths = []
    for a in ref:
        s, en = int(a["release_period"]), int(a["ready_period"])
        ticks = per[s:en + 1]
        clean = not any(e(z) or j(z) for z in ticks)
        for n in timely:
            timely[n] += int(en - s + 1 <= n and clean)
        paths.append({"refresh": int(a["refresh"]), "ticks": ticks, "clean": clean,
                      "label": " | ".join(short(z) for z in ticks),
                      "publish": F(a["t_publish_ms"]) if a["t_publish_ms"] else None,
                      "consume": F(a["t_consume_ms"]) if a["t_consume_ms"] else None,
                      "action": F(a["t_action_ms"]) if a["t_action_ms"] else None,
                      "appends": [len(z["appended"].split("+")) if z["appended"] else 0 for z in ticks]})
    m["timely"] = timely
    m["publish"] = [p["publish"] for p in paths if p["publish"] is not None]
    m["consume"] = [p["consume"] for p in paths if p["consume"] is not None]
    m["reader"] = [p["publish"] + p["consume"] for p in paths if p["publish"] is not None and p["consume"] is not None]
    m["action"] = [p["action"] for p in paths if p["action"] is not None]
    m["margin_e1"] = [P - F(z["expert_response_ms"]) for z in first]
    m["margin_j1"] = [P - F(z["period_response_wall_ms"]) for z in first]
    m["margin_e"] = [P - F(z["expert_response_ms"]) for z in per]
    m["margin_j"] = [P - F(z["period_response_wall_ms"]) for z in per]
    m["late"] = [F(z["wake_late_ms"]) for z in per]
    m["inherited"] = [max(0.0, F(a_["period_response_wall_ms"]) - P) for p in paths for a_, _b in zip(p["ticks"], p["ticks"][1:])]
    m["decision"] = [F(z["decision_ms"]) for z in per if z["decision_ms"] != ""]
    m["paths"] = paths
    # the appends, the warm-up and the counted periods apart; what each cost against the table's predicted tail
    rule = spec["append"]
    table = json.loads((HERE / spec["table"]).read_text())["append"]
    m["rules"] = {int(k): {int(n): F(t) for n, t in (list(map(list, v)) if not isinstance(v, dict) else v.items())}
                  for k, v in table[rule].items()} if rule != "none" else {}
    m["costs"], m["asked"] = [], {"lead": 0, "counted": 0}
    for phase, rows in (("lead", w["lead"]), ("counted", per)):
        for z in rows:
            if z["both_done_ms"] == "":
                continue
            m["asked"][phase] += 1
            if z["appended"] == "":
                continue
            n = len(z["appended"].split("+"))
            prefix = int(z["edge"].split("/")[0].split("-")[1])
            tail = m["rules"][prefix][n]
            wall, both = F(z["period_response_wall_ms"]), F(z["both_done_ms"])
            m["costs"].append({"phase": phase, "period": int(z["period"]), "tick": int(z["tick"]), "n": n, "prefix": prefix, "both": both,
                               "wall": wall, "tail": tail, "gap": F(z["append_gap_ms"]), "host": F(z["append_host_ms"]),
                               "cost": wall - both - tail, "over": wall - both - tail - F(spec["overhead"]), "slack": P - wall})
    m["made"] = {phase: [c for c in m["costs"] if c["phase"] == phase] for phase in ("lead", "counted")}
    return m


def path_groups(m):
    """The paths of a window grouped by label: count, share, a tick's details, the refreshes' times."""
    groups = collections.OrderedDict()
    for p in m["paths"]:
        groups.setdefault(p["label"], []).append(p)
    out = []
    for label, ps in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        ticks = ps[0]["ticks"]
        rows = []
        for i, z in enumerate(ticks):
            end = int(z["edge"].split("/")[0].split("-")[1])
            app = ps[0]["appends"][i]
            same = [p["ticks"][i] for p in ps if len(p["ticks"]) == len(ticks)]
            rows.append({"tick": i + 1, "base": int(z["n_blocks"]), "appended": app, "quota": f"{z['vlm_tpcs']}/{z['expert_tpcs']}",
                         "left": TOTAL - end - app, "edge": z["edge"], "origin": z["origin"],
                         "response": [F(x["period_response_wall_ms"]) for x in same], "expert": [F(x["expert_response_ms"]) for x in same],
                         "vlm_end": [F(x["vlm_span_ms"]) for x in same], "both": [F(x["both_done_ms"]) for x in same if x["both_done_ms"] != ""]})
        out.append({"label": label, "count": len(ps), "share": 100.0 * len(ps) / len(m["paths"]), "k": len(ticks), "ticks": rows,
                    "publish": [p["publish"] for p in ps if p["publish"] is not None],
                    "action": [p["action"] for p in ps if p["action"] is not None],
                    "consume": [p["consume"] for p in ps if p["consume"] is not None],
                    "reader": [p["publish"] + p["consume"] for p in ps if p["publish"] is not None and p["consume"] is not None],
                    "clean": sum(p["clean"] for p in ps), "appends": ps[0]["appends"]})
    return out


def title():
    windows = [on.window(w["window"]) for w in on.windows()]
    emit("Step 6.3 — 正式六窗的补充统计（你的第 1–6 条；离线，读各窗的周期与刷新 CSV；" + HERE.name + "）")
    emit("=" * 112)
    emit(f"决策表 table_P190.json / table_P200.json（第三张 = P200 的原计划换成静态三拍）；P = D = 190 / 200 ms，δ = 3 ms，h = 1.0 ms，追加规则 R2 / R3 如冻结表。")
    emit("违约 = 响应超过 P（工具自己的标记）：Expert = expert_response_ms，联合 = period_response_wall_ms（主指标，主机墙钟）。")
    emit("预热 = leadin_P*.csv 的周期（不进指标），计费 = periods_P*.csv 的周期；追加的预测 tail = 冻结表里该前缀、该层数的值。")
    emit("按时 n 拍刷新率 = 拍数 ≤ n 且各拍 Expert 与联合都不超期的刷新占比；继承积压 = max(0, 上一拍主指标实际完成 − 本拍释放)；")
    emit("发射迟到 = wake_late_ms；余量 = P − 响应（负 = 违约）；首个读者的释放 = KV 完成事件 + 首次消费。分位数取 on.quantile（线性插值）。")


def section_windows(got):
    emit("")
    emit("1. 每窗一行（第 6 条）")
    emit("  " + fit("窗口", 20) + "规则  " + fit("k 中位 {分布} / 预期", 34) + "首拍E%  首拍J%  全周期E% 全周期J%  按时3拍% 按时4拍%   "
         + fit("KV 完成事件 p50/p99/max", 30) + fit("首次消费 p50/p99", 20) + fit("首个读者的释放 p50/p99/min/max", 38) + fit("首个动作 p50/p99/max", 30))
    for w in got:
        m, spec = w["m"], w["spec"]
        k = q(sorted(int(a["k"]) for a in w["refreshes"]), .5)
        n = max(1, m["refreshes"])
        reader = m["reader"]
        emit("  " + fit(w["window"], 26) + fit(spec["append"] if spec["append"] != "none" else "—", 4) + "  "
             + fit(f"{k:g} {hist(m['k'])} / {F(spec['k_expected']):g}", 34)
             + f"{100 * m['E1'] / n:6.1f} {100 * m['J1'] / n:7.1f}  {100 * m['E'] / max(1, m['periods']):7.1f} {100 * m['J'] / max(1, m['periods']):8.1f}  "
             + f"{100 * m['timely'][3] / n:7.1f}  {100 * m['timely'][4] / n:7.1f}    "
             + fit(f"{q(m['publish'], .5):.2f} / {q(m['publish'], .99):.2f} / {max(m['publish']):.2f}" if m["publish"] else "—", 30)
             + fit(p5099(m["consume"]), 20)
             + fit(f"{q(reader, .5):.2f} / {q(reader, .99):.2f} / {min(reader):.2f} / {max(reader):.2f}" if reader else "—", 38)
             + fit(f"{q(m['action'], .5):.2f} / {q(m['action'], .99):.2f} / {max(m['action']):.2f}" if m["action"] else "—", 30))
    emit("  （违约的次数：见 on_stats63_windows.csv 的 E1 / J1 / E / J。）")
    emit("")
    emit("  " + fit("窗口", 20) + fit("首拍余量 E 最小/p1", 24) + fit("首拍余量 联合 最小/p1", 26) + fit("全部周期余量 E 最小", 24) + fit("全部周期余量 联合 最小", 26)
         + fit("继承积压 p50/p99/max", 32) + fit("发射迟到 p50/p99/max", 32) + fit("决策开销 p50/p99/max", 38) + "刷新  拍")
    for w in got:
        m = w["m"]
        emit("  " + fit(w["window"], 26)
             + fit(f"{min(m['margin_e1']):.3f} / {q(m['margin_e1'], .01):.2f}", 24) + fit(f"{min(m['margin_j1']):.3f} / {q(m['margin_j1'], .01):.2f}", 26)
             + fit(f"{min(m['margin_e']):.3f}", 24) + fit(f"{min(m['margin_j']):.3f}", 26)
             + fit(cell(m["inherited"], 2), 32) + fit(cell(m["late"], 2), 32) + fit(cell(m["decision"], 4), 38) + f"{m['refreshes']:4d}  {m['periods']}")


def section_appends(got):
    emit("")
    emit("2. 追加次数：预热与计费分开（第 1 条）")
    emit("  " + fit("窗口", 20) + "规则  " + fit("预热：问了 / 追加 / 没放（层数）", 40) + fit("计费：问了 / 追加 / 没放（层数）", 42) + "计费里每拍追加的层数分布")
    for w in got:
        m, spec = w["m"], w["spec"]
        if spec["append"] == "none":
            emit("  " + fit(w["window"], 26) + "—     （不问规则）")
            continue
        made = {ph: m["made"][ph] for ph in ("lead", "counted")}
        by_tick = collections.defaultdict(collections.Counter)
        for c in made["counted"]:
            by_tick[c["tick"]][c["n"]] += 1
        text = "; ".join(f"第 {t} 拍 {hist(dict(sorted(c.items())))}" for t, c in sorted(by_tick.items())) or "—"
        emit("  " + fit(w["window"], 26) + fit(spec["append"], 4) + "  "
             + fit(f"{m['asked']['lead']} / {len(made['lead'])} / {m['asked']['lead'] - len(made['lead'])}（{sum(c['n'] for c in made['lead'])}）", 40)
             + fit(f"{m['asked']['counted']} / {len(made['counted'])} / {m['asked']['counted'] - len(made['counted'])}（{sum(c['n'] for c in made['counted'])}）", 42) + text)


def section_paths(got, path_rows):
    emit("")
    emit("3. 完整刷新路径（第 2 条）：同一窗的刷新按整条路径分组；每拍的基础层数、追加层数、TPC 配额（VLM/Expert）、该拍之后余下的子块数（共 19）、该拍响应")
    for w in got:
        m = w["m"]
        groups = path_groups(m)
        emit("")
        emit(f"  {w['window']} — {m['refreshes']} 个刷新，{len(groups)} 条路径（不超期的刷新 {sum(g['clean'] for g in groups)}）")
        for g in groups:
            emit(f"    {g['count']:4d} 个  {g['share']:5.1f} %  拍数 {g['k']}   {g['label']}   不超期 {g['clean']}")
            emit("      " + fit("拍", 4) + fit("边（冻结表）", 24) + fit("来源", 10) + "基础层数  追加  TPC    余下   该拍响应 p50/p99/max        该拍 Expert p50   该拍 VLM 结束 p50   双方完成 p50/p99/max")
            for t in g["ticks"]:
                emit("      " + f"{t['tick']:>3d}  " + fit(t["edge"], 24) + fit(t["origin"], 10) + f"{t['base']:7d}  {t['appended']:3d}  {t['quota']:5s}  {t['left']:4d}   "
                     + fit(cell(t["response"]), 28) + f"{q(t['expert'], .5):12.2f}      " + f"{q(t['vlm_end'], .5):10.2f}        " + (cell(t["both"], 2) if t["both"] else "—（不问）"))
            emit("      " + f"KV 完成事件 p50 {q(g['publish'], .5):.2f} [{min(g['publish']):.2f}–{max(g['publish']):.2f}]   首次消费 p50 {q(g['consume'], .5):.2f}   "
                 f"首个读者的释放 p50 {q(g['reader'], .5):.2f}   首个动作 p50 {q(g['action'], .5):.2f}（n {len(g['action'])}）"
                 if g["action"] else f"KV 完成事件 p50 {q(g['publish'], .5):.2f}")
            for t in g["ticks"]:
                path_rows.append({"window": w["window"], "path": g["label"], "count": g["count"], "share_pct": f"{g['share']:.1f}", "k": g["k"], "tick": t["tick"],
                                  "edge": t["edge"], "origin": t["origin"], "base_layers": t["base"], "appended_layers": t["appended"], "tpcs_vlm_expert": t["quota"],
                                  "left_after": t["left"], "response_p50": f"{q(t['response'], .5):.3f}", "response_p99": f"{q(t['response'], .99):.3f}", "response_max": f"{max(t['response']):.3f}",
                                  "expert_p50": f"{q(t['expert'], .5):.3f}", "vlm_end_p50": f"{q(t['vlm_end'], .5):.3f}",
                                  "both_p50": f"{q(t['both'], .5):.3f}" if t["both"] else "", "both_p99": f"{q(t['both'], .99):.3f}" if t["both"] else "", "both_max": f"{max(t['both']):.3f}" if t["both"] else "",
                                  "kv_p50": f"{q(g['publish'], .5):.3f}", "kv_min": f"{min(g['publish']):.3f}", "kv_max": f"{max(g['publish']):.3f}",
                                  "consume_p50": f"{q(g['consume'], .5):.3f}" if g["consume"] else "", "action_p50": f"{q(g['action'], .5):.3f}" if g["action"] else "",
                                  "clean": g["clean"]})


def section_costs(got, cost_rows):
    emit("")
    emit("4. 追加开销（第 3 条；只在有追加的窗）：GPU 追加等待 = append_gap_ms（GPU 时钟，双方完成 → 第一个追加图开始）；主机决策发射 = append_host_ms（主机时钟）；")
    emit("   有效额外成本 = period_response_wall_ms − both_done_ms − 预测 tail（主机时钟上从双方完成到主机收到完成通知，扣掉预测的追加工作时间）。各为 最小 / p50 / p99 / 最大；超过 h 的次数。")
    emit("  " + fit("窗口", 20) + fit("范围", 8) + fit("追加层数", 10) + "次数   " + fit("GPU 追加等待 ms", 38) + "超h  " + fit("主机决策发射 ms", 38) + "超h  " + fit("有效额外成本 ms", 38) + "超h")
    for w in got:
        m = w["m"]
        if not m["costs"]:
            continue
        for phase in ("lead", "counted"):
            made = m["made"][phase]
            if not made:
                continue
            for what, sel in (("all", None),):
                rows = made
                emit("  " + fit(w["window"], 26) + fit("预热" if phase == "lead" else "计费", 8) + fit("全部", 10) + f"{len(rows):4d}   "
                     + fit(cell([r["gap"] for r in rows], 4), 38) + f"{sum(r['gap'] > F(w['spec']['overhead']) for r in rows):3d}  "
                     + fit(cell([r["host"] for r in rows], 4), 38) + f"{sum(r['host'] > F(w['spec']['overhead']) for r in rows):3d}  "
                     + fit(cell([r["cost"] for r in rows], 4), 38) + f"{sum(r['over'] > 0 for r in rows):3d}")
            for n in sorted({r["n"] for r in made}):
                rows = [r for r in made if r["n"] == n]
                emit("  " + fit("", 26) + fit("", 8) + fit(f"{n} 层", 10) + f"{len(rows):4d}   "
                     + fit(cell([r["gap"] for r in rows], 4), 38) + f"{sum(r['gap'] > F(w['spec']['overhead']) for r in rows):3d}  "
                     + fit(cell([r["host"] for r in rows], 4), 38) + f"{sum(r['host'] > F(w['spec']['overhead']) for r in rows):3d}  "
                     + fit(cell([r["cost"] for r in rows], 4), 38) + f"{sum(r['over'] > 0 for r in rows):3d}")
            over = [r for r in made if r["over"] > 0]
            for r in over:
                emit(f"       超过 h 的一个周期（{'预热' if phase == 'lead' else '计费'}）：周期 {r['period']} 第 {r['tick']} 拍，追加 {r['n']} 层：双方完成 {r['both']:.3f}，墙钟响应 {r['wall']:.3f}，"
                     f"预测 tail {r['tail']:.3f} → 有效额外成本 {r['cost']:.3f}（超 h {r['over']:.3f} ms；该拍余量 {r['slack']:.3f} ms）；GPU 等待 {r['gap']:.4f}，主机 {r['host']:.4f}")
            for r in made:
                cost_rows.append({"window": w["window"], "phase": phase, **{k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()}})


def by_name(got, policy, P, append):
    for w in got:
        if w["spec"]["policy"] == policy and w["P"] == P and w["spec"]["append"] == append:
            return w
    return None


def numdiff(b, a, digits=2):
    """b − a of two single numbers as text; a compound cell (two numbers, a range) has no difference."""
    try:
        return f"{F(b) - F(a):+.{digits}f}"
    except ValueError:
        return "—"


def last(group):
    """A three-tick path's third tick as text: its layers and the TPC quota."""
    return group["ticks"][2]["edge"].split("/")[1] + "@" + group["ticks"][2]["quota"].split("/")[0]


def diff(a, b, key, digits=2):
    if a is None or b is None or not a["m"][key] or not b["m"][key]:
        return "—"
    return f"{q(a['m'][key], .5) - q(b['m'][key], .5):+.{digits}f}"


def section_200(got):
    emit("")
    emit("5. 200 ms 的比较（第 4 条）")
    r0, r2, k3 = by_name(got, "full", 200.0, "none"), by_name(got, "full", 200.0, "R2"), by_name(got, "fixed", 200.0, "none")
    if not (r0 and r2 and k3):
        emit("  （三窗尚未都测得）")
        return
    emit("  5a. 三窗并排（中位数；预期 = 冻结表上的确定性轨迹）")
    emit("  " + fit("指标", 36) + fit("R0", 18) + fit("R2", 18) + fit("静态 k3_D", 18) + fit("R2 − R0（实测 / 预期）", 26) + fit("R2 − k3_D（实测 / 预期）", 26) + fit("k3_D − R0", 14))
    rows = [("k（中位）", lambda w: f"{q(sorted(int(a['k']) for a in w['refreshes']), .5):g}", None, 0),
            ("KV 完成事件 p50 ms", lambda w: f"{q(w['m']['publish'], .5):.2f}", "kv_ready_ms", 2),
            ("KV 完成事件 p99 ms", lambda w: f"{q(w['m']['publish'], .99):.2f}", None, 2),
            ("首次消费 p50 ms", lambda w: f"{q(w['m']['consume'], .5):.2f}", None, 2),
            ("首个读者的释放 p50 ms", lambda w: f"{q(w['m']['reader'], .5):.2f}", None, 2),
            ("首个动作 p50 ms", lambda w: f"{q(w['m']['action'], .5):.2f}", "first_action_ms", 2),
            ("按时 3 拍 %", lambda w: f"{100 * w['m']['timely'][3] / w['m']['refreshes']:.1f}", None, 1),
            ("按时 4 拍 %", lambda w: f"{100 * w['m']['timely'][4] / w['m']['refreshes']:.1f}", None, 1),
            ("首拍联合违约 %", lambda w: f"{100 * w['m']['J1'] / w['m']['refreshes']:.1f}", None, 1),
            ("全周期联合违约 %", lambda w: f"{100 * w['m']['J'] / w['m']['periods']:.1f}", None, 1),
            ("全周期 Expert 违约 %", lambda w: f"{100 * w['m']['E'] / w['m']['periods']:.1f}", None, 1),
            ("最小余量 联合 ms（首拍 / 全部）", lambda w: f"{min(w['m']['margin_j1']):.2f} / {min(w['m']['margin_j']):.2f}", None, 2),
            ("继承积压 p50 / p99 ms", lambda w: f"{q(w['m']['inherited'], .5):.2f} / {q(w['m']['inherited'], .99):.2f}", None, 2)]
    for name, fn, exp, d in rows:
        a, b, c = fn(r0), fn(r2), fn(k3)
        if exp:
            e1 = F(r2["spec"][exp]) - F(r0["spec"][exp])
            e2 = F(r2["spec"][exp]) - F(k3["spec"][exp])
            got1, got2 = q(r2["m"]["publish" if exp == "kv_ready_ms" else "action"], .5) - q(r0["m"]["publish" if exp == "kv_ready_ms" else "action"], .5), \
                q(r2["m"]["publish" if exp == "kv_ready_ms" else "action"], .5) - q(k3["m"]["publish" if exp == "kv_ready_ms" else "action"], .5)
            d1, d2 = f"{got1:+.{d}f} / {e1:+.{d}f}", f"{got2:+.{d}f} / {e2:+.{d}f}"
        else:
            d1 = "—" if a == "—" or b == "—" else numdiff(b, a, d)
            d2 = "—" if b == "—" or c == "—" else numdiff(b, c, d)
        d3 = "—" if a == "—" or c == "—" else numdiff(c, a, d)
        emit("  " + fit(name, 36) + fit(a, 18) + fit(b, 18) + fit(c, 18) + fit(d1, 26) + fit(d2, 26) + fit(d3, 14))
    emit("  5b. R2 在 200 ms 的完整路径，按第一拍追加数、第二拍的边、第二拍追加数分（控制第一拍追加数量与后续配额）")
    emit("  " + fit("第一拍追加", 12) + fit("第二拍的边", 12) + fit("第二拍追加", 12) + fit("第三拍的边", 12) + "次数    比例   " + fit("第一拍响应 p50", 16) + fit("第二拍响应 p50", 16)
         + fit("第三拍响应 p50", 16) + fit("末拍 VLM 结束 p50", 20) + fit("第二拍双方完成 p50/p99/max", 36) + fit("KV 完成事件 p50 [min–max]", 32) + "首个动作 p50")
    groups = path_groups(r2["m"])
    keyed = collections.defaultdict(list)
    for g in groups:
        keyed[(g["appends"][0], g["ticks"][1]["edge"].split("/")[1] + "@" + g["ticks"][1]["quota"].split("/")[0], g["appends"][1] if len(g["appends"]) > 1 else 0,
               g["ticks"][2]["edge"].split("/")[1] + "@" + g["ticks"][2]["quota"].split("/")[0] if len(g["ticks"]) > 2 else "")].append(g)
    for key in sorted(keyed, key=lambda k: -sum(g["count"] for g in keyed[k])):
        gs = keyed[key]
        n = sum(g["count"] for g in gs)
        tk = [[x for g in gs for x in g["ticks"][t - 1]["response"]] if all(len(g["ticks"]) >= t for g in gs) else [] for t in (1, 2, 3)]
        vlm = [x for g in gs for x in g["ticks"][-1]["vlm_end"]]
        both = [x for g in gs for x in g["ticks"][1]["both"]]
        pub = [p for g in gs for p in g["publish"]]
        act = [p for g in gs for p in g["action"]]
        emit("  " + fit(f"+{key[0]}" if key[0] else "0", 12) + fit(key[1], 12) + fit(f"+{key[2]}" if key[2] else "0", 12) + fit(key[3], 12) + f"{n:4d}  {100 * n / r2['m']['refreshes']:5.1f} % "
             + "".join(fit(f"{q(t, .5):.2f}", 16) if t else fit("—", 16) for t in tk) + fit(f"{q(vlm, .5):.2f}", 20) + fit(cell(both), 36)
             + fit(f"{q(pub, .5):.2f} [{min(pub):.2f}–{max(pub):.2f}]", 32) + (f"{q(act, .5):.2f}" if act else "—"))
    emit("  5c. 第二拍追加与未追加的对照：同一第一拍追加数、同一第二拍的边（差别只在第二拍放不放，以及随之重规划的第三拍）")
    pairs = collections.defaultdict(lambda: {True: [], False: []})
    for g in groups:
        if len(g["ticks"]) < 3:
            continue
        pairs[(g["appends"][0], g["ticks"][1]["edge"].split("/")[1] + "@" + g["ticks"][1]["quota"].split("/")[0])][g["appends"][1] > 0].append(g)
    found = False
    for key in sorted(pairs, key=lambda k: -sum(len(v) for v in pairs[k].values())):
        with_, without = pairs[key][True], pairs[key][False]
        total = sum(g['count'] for g in with_ + without)
        if not with_ or not without:
            emit(f"      第一拍 +{key[0]}、第二拍 {key[1]}：{total} 个刷新第二拍{'都放了' if with_ else '都没放'} — 没有同组的对照，不与第一拍追加数或第二拍边不同的组做差")
            continue
        found = True

        def take(gs, tick, what):
            return [x for g in gs for x in g["ticks"][tick][what]]
        pw, po = [p_ for g in with_ for p_ in g["publish"]], [p_ for g in without for p_ in g["publish"]]
        emit(f"      第一拍 +{key[0]}、第二拍 {key[1]}：第二拍放了 {len(pw)} 个 → 第三拍 {last(with_[0])}，KV 完成事件 p50 {q(pw, .5):.2f} [{min(pw):.2f}–{max(pw):.2f}]；"
             f"没放 {len(po)} 个 → 第三拍 {last(without[0])}，KV 完成事件 p50 {q(po, .5):.2f} [{min(po):.2f}–{max(po):.2f}]；差 {q(pw, .5) - q(po, .5):+.2f} ms")
        r2w, r2o = take(with_, 1, "response"), take(without, 1, "response")
        r3w, r3o = take(with_, 2, "response"), take(without, 2, "response")
        vw, vo = take(with_, 2, "vlm_end"), take(without, 2, "vlm_end")
        ew, eo = take(with_, 1, "expert"), take(without, 1, "expert")
        emit(f"        第二拍响应 p50 {q(r2w, .5):.2f} 对 {q(r2o, .5):.2f}（差 {q(r2w, .5) - q(r2o, .5):+.2f}：追加的层在这一拍里跑，不进 KV 完成事件；Expert 侧 {q(ew, .5):.2f} 对 {q(eo, .5):.2f}）；"
             f"第三拍响应 p50 {q(r3w, .5):.2f} 对 {q(r3o, .5):.2f}（差 {q(r3w, .5) - q(r3o, .5):+.2f}）；末拍 VLM 结束 p50 {q(vw, .5):.2f} 对 {q(vo, .5):.2f}（差 {q(vw, .5) - q(vo, .5):+.2f}）")
        act_w, act_o = [x for g in with_ for x in g["action"]], [x for g in without for x in g["action"]]
        if act_w and act_o:
            emit(f"        首个动作 p50 {q(act_w, .5):.2f} 对 {q(act_o, .5):.2f}（差 {q(act_w, .5) - q(act_o, .5):+.2f}）— 两组的首个读者落在同一次 Expert 周期释放上")
    if not found:
        emit("      （没有同一第一拍追加数、同一第二拍边下既有放又有不放的组）")
    emit("      读法：KV 完成事件 = (拍数 − 1) × P + 末拍的 VLM 结束时刻；拍数相同时，差全部落在末拍的边上。第二拍追加让余下的刷新在前缀 13 重规划，")
    emit("      不追加则在前缀 12 — 末拍的边与配额随之不同（6@2 对 7@3）。所以这里量到的是「第二拍追加 + 它引起的末拍重规划」的合计，")
    emit("      追加本身的代价（第 4 节的 GPU 等待、主机发射、有效额外成本）只在第二拍的响应里；两者不混为一个数。第一拍追加数不同的组之间不做差。")


def section_190(got):
    emit("")
    emit("6. 190 ms 的比较（第 5 条）")
    r0, r2, r3 = by_name(got, "full", 190.0, "none"), by_name(got, "full", 190.0, "R2"), by_name(got, "full", 190.0, "R3")
    if not (r0 and r2 and r3):
        emit("  （三窗尚未都测得）")
        return
    emit("  6a. 三窗并排（中位数；预期 = 冻结表上的确定性轨迹）")
    emit("  " + fit("指标", 36) + fit("R0", 18) + fit("R2", 18) + fit("R3", 18) + fit("R2 − R0（实测 / 预期）", 24) + fit("R3 − R0（同配置的重复：漂移）", 28))
    rows = [("k（中位）", lambda w: f"{q(sorted(int(a['k']) for a in w['refreshes']), .5):g}", None, 0),
            ("KV 完成事件 p50 ms", lambda w: f"{q(w['m']['publish'], .5):.2f}", "kv_ready_ms", 2),
            ("KV 完成事件 p99 ms", lambda w: f"{q(w['m']['publish'], .99):.2f}", None, 2),
            ("首次消费 p50 ms", lambda w: f"{q(w['m']['consume'], .5):.2f}", None, 2),
            ("首个读者的释放 p50 ms", lambda w: f"{q(w['m']['reader'], .5):.2f}", None, 2),
            ("首个读者的释放 最小 / 最大 ms", lambda w: f"{min(w['m']['reader']):.2f} / {max(w['m']['reader']):.2f}", None, 2),
            ("首个动作 p50 ms", lambda w: f"{q(w['m']['action'], .5):.2f}", "first_action_ms", 2),
            ("首个动作 p99 ms", lambda w: f"{q(w['m']['action'], .99):.2f}", None, 2),
            ("按时 4 拍 %", lambda w: f"{100 * w['m']['timely'][4] / w['m']['refreshes']:.1f}", None, 1),
            ("首拍联合违约 %", lambda w: f"{100 * w['m']['J1'] / w['m']['refreshes']:.1f}", None, 1),
            ("全周期联合违约 %", lambda w: f"{100 * w['m']['J'] / w['m']['periods']:.1f}", None, 1),
            ("全周期 Expert 违约 %", lambda w: f"{100 * w['m']['E'] / w['m']['periods']:.1f}", None, 1),
            ("最小余量 联合 ms（首拍 / 全部）", lambda w: f"{min(w['m']['margin_j1']):.2f} / {min(w['m']['margin_j']):.2f}", None, 2),
            ("继承积压 p50 / p99 ms", lambda w: f"{q(w['m']['inherited'], .5):.2f} / {q(w['m']['inherited'], .99):.2f}", None, 2)]
    for name, fn, exp, d in rows:
        a, b, c = fn(r0), fn(r2), fn(r3)
        if exp:
            key = "publish" if exp == "kv_ready_ms" else "action"
            got1 = q(r2["m"][key], .5) - q(r0["m"][key], .5)
            e1 = F(r2["spec"][exp]) - F(r0["spec"][exp])
            d1 = f"{got1:+.{d}f} / {e1:+.{d}f}"
        elif a == "—" or b == "—":
            d1 = "—"
        else:
            d1 = numdiff(b, a, d)
        d3 = "—" if a == "—" or c == "—" else numdiff(c, a, d)
        emit("  " + fit(name, 36) + fit(a, 18) + fit(b, 18) + fit(c, 18) + fit(d1, 24) + fit(d3, 28))
    emit("  6b. R2 在 190 ms 的路径")
    for g in path_groups(r2["m"]):
        emit(f"      {g['count']:4d} 个  {g['share']:5.1f} %   {g['label']}   KV 完成事件 p50 {q(g['publish'], .5):.2f} [{min(g['publish']):.2f}–{max(g['publish']):.2f}]"
             + (f"   首个读者的释放 p50 {q(g['reader'], .5):.2f}   首个动作 p50 {q(g['action'], .5):.2f}" if g["action"] else ""))
    same = r0["m"]["reader"] and r2["m"]["reader"] and abs(q(r2["m"]["reader"], .5) - q(r0["m"]["reader"], .5)) < 1.0
    emit(f"      R2 能否提前 VLM 完成事件：{'能' if q(r2['m']['publish'], .5) < q(r0['m']['publish'], .5) else '不能'}（p50 之差 {q(r2['m']['publish'], .5) - q(r0['m']['publish'], .5):+.2f} ms，"
         f"预期 {F(r2['spec']['kv_ready_ms']) - F(r0['spec']['kv_ready_ms']):+.2f} ms）；是否改变首次读取：{'否 — 首个读者落在同一次 Expert 周期释放上（两个中位数相差 < 1 ms）' if same else '是 — 首个读者的释放时刻不同'}；"
         f"是否改变动作生成时间：首个动作 p50 之差 {q(r2['m']['action'], .5) - q(r0['m']['action'], .5):+.2f} ms")
    emit(f"  6c. R3 是否触发：问了 {r3['m']['asked']['counted']} 个计费周期，追加 {len(r3['m']['made']['counted'])} 个（预热问了 {r3['m']['asked']['lead']}，追加 {len(r3['m']['made']['lead'])}）— "
         f"{'触发了' if r3['m']['costs'] else '没有触发（冻结表上 R3 的候选都要双方完成早 25 ms 以上）'}；R3 窗因此是 R0 的重复窗，两者之差（上表最后一列）= 本批板上漂移的尺度")


def main():
    got = []
    items = [(spec["window"], None) for spec in on.windows()] + [(window, f"overhead-{window}") for window, _ in on.OVERHEAD]   # the formal windows first
    for window, name in items:
        w = read(window, name)
        if w is not None:
            w["m"] = measures(w)
            got.append(w)
    title()
    formal = [w for w in got if not w["overhead"]]
    emit(f"已测得 {len(formal)} / {len(on.windows())} 个正式窗（按冻结顺序），另有冒烟级的开销窗 {[w['window'] for w in got if w['overhead']]}：")
    for w in got:
        rows, failed, _ = on.check(w["folder"], w["spec"]["window"])
        w["failed"] = failed
        emit(f"  {w['window']:24s} {'PASS' if not failed else 'FAIL ' + str([r[1] for r in failed])}（{len(rows)} 行检查）")
    for spec in on.windows():
        if not any(w["window"] == spec["window"] for w in got):
            emit(f"  {spec['window']:24s} 未测得")
    path_rows, cost_rows = [], []
    section_windows(got)
    section_appends(got)
    section_paths(got, path_rows)
    section_costs(got, cost_rows)
    section_200(got)
    section_190(got)
    text = "\n".join(OUT) + "\n"
    print(text, end="")
    if len(sys.argv) <= 1:
        (HERE / "on_stats63.txt").write_text(text)
        for name, rows in (("windows", [{"window": w["window"], "policy": w["spec"]["policy"], "append": w["spec"]["append"], "P": w["P"],
                                         "check": "PASS" if not w["failed"] else "FAIL", "refreshes": w["m"]["refreshes"], "periods": w["m"]["periods"],
                                         "k": json.dumps(w["m"]["k"]), "k_expected": w["spec"]["k_expected"],
                                         "E1": w["m"]["E1"], "J1": w["m"]["J1"], "E": w["m"]["E"], "J": w["m"]["J"],
                                         "timely3": w["m"]["timely"][3], "timely4": w["m"]["timely"][4],
                                         "kv_ready_median": f"{q(w['m']['publish'], .5):.3f}", "kv_ready_p99": f"{q(w['m']['publish'], .99):.3f}", "kv_ready_max": f"{max(w['m']['publish']):.3f}",
                                         "kv_ready_expected": w["spec"]["kv_ready_ms"],
                                         "consume_median": f"{q(w['m']['consume'], .5):.3f}" if w["m"]["consume"] else "",
                                         "reader_release_median": f"{q(w['m']['reader'], .5):.3f}" if w["m"]["reader"] else "",
                                         "reader_release_min": f"{min(w['m']['reader']):.3f}" if w["m"]["reader"] else "",
                                         "reader_release_max": f"{max(w['m']['reader']):.3f}" if w["m"]["reader"] else "",
                                         "action_median": f"{q(w['m']['action'], .5):.3f}" if w["m"]["action"] else "", "action_p99": f"{q(w['m']['action'], .99):.3f}" if w["m"]["action"] else "",
                                         "action_expected": w["spec"]["first_action_ms"],
                                         "margin_e1_min": f"{min(w['m']['margin_e1']):.4f}", "margin_j1_min": f"{min(w['m']['margin_j1']):.4f}",
                                         "margin_e_min": f"{min(w['m']['margin_e']):.4f}", "margin_j_min": f"{min(w['m']['margin_j']):.4f}",
                                         "inherited_p50": f"{q(w['m']['inherited'], .5):.3f}" if w["m"]["inherited"] else "", "inherited_p99": f"{q(w['m']['inherited'], .99):.3f}" if w["m"]["inherited"] else "",
                                         "inherited_max": f"{max(w['m']['inherited']):.3f}" if w["m"]["inherited"] else "",
                                         "late_p50": f"{q(w['m']['late'], .5):.3f}", "late_p99": f"{q(w['m']['late'], .99):.3f}", "late_max": f"{max(w['m']['late']):.3f}",
                                         "asked_lead": w["m"]["asked"]["lead"], "made_lead": len(w["m"]["made"]["lead"]), "asked_counted": w["m"]["asked"]["counted"],
                                         "made_counted": len(w["m"]["made"]["counted"]),
                                         "appended_layers_counted": sum(c["n"] for c in w["m"]["made"]["counted"])} for w in got]),
                              ("paths", path_rows), ("costs", cost_rows)):
            with open(HERE / f"on_stats63_{name}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["window"])
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
