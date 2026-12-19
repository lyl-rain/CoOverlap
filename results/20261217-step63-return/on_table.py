#!/usr/bin/env python3
"""Step 6.3, read on the Mac after the batch (results/20261217-step63-return): the six windows of the configuration —
190 ms R0 / R2 / R3, 200 ms R0 / R2 / the static three-period plan — each re-read through on.py's check, and set
against what the frozen tables say (on_windows_frozen.csv). A table a budget: a column a window, a row a figure; the
differences that answer the step's question beside them (R2 − R0: what the return gives at the same budget and the
same plan; at 200 ms R2 and the static three-period plan against each other: the dynamic return against the
same-budget optimised static plan). Then a row a window, the append's own cost as measured (by the number of layers
appended), the margins, and — where Step 6.1's windows are beside — the same-budget four-period plan with block
graphs (s61-k4_ref-190 / -200), for the granularity reading.

    on_table.py [a folder with the windows]      (the batch folder by default; the outputs go there)

Writes, in the batch folder:
    on_table.txt        everything below, as text
    on_results.csv      a row a window: the figures, the append's cost, the margins, the differences from the expectation
Definitions as Step 6.2's (the tool's marks, as on.py reads them): the main mark = period_response_wall_ms (a joint
violation: over the period); an Expert violation: expert_on_time false; the first period = a refresh's tick 1; KV ready =
t_publish_ms; the first action on a new KV = t_action_ms; the append's cost: append_gap_ms (the GPU's clock, from the
both-done stamp to the first appended graph's start) and append_host_ms (the host's, the rule and its launches).
"""
import argparse
import csv
import hashlib
import json
import pathlib
import sys
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402

MODE_CN = {"R0": "R0 不归还", "R2": "R2 能放就放", "R3": "R3 缩短才放", "k3D": "静态三拍 k3_D"}
TABLES = ("table_P190.json", "table_P200.json", "table_P200_k3D.json")
GROUPS = {190: ("R0", "R2", "R3"), 200: ("R0", "R2", "k3D")}        # a budget: its windows
PAIRS = {190: (("R2", "R0"), ("R3", "R0")), 200: (("R2", "R0"), ("k3D", "R0"), ("R2", "k3D"))}   # what is compared with what
# Step 6.1's four-period plan with block graphs (SigLIP+1 | 6 | 6 | 5), the same budget: the granularity reading
S61 = {190: "s61-k4_ref-190-r1", 200: "s61-k4_ref-200-r1"}
COL = 32                        # a window's column


def hist(value):
    return "{" + ", ".join(f"{k}×{v}" for k, v in value.items()) + "}" if value else "0"


def med(dist):
    return "—" if dist is None else f"{dist['median']:.1f}"


def med_p99(dist, digits=1):
    return "—" if dist is None else f"{dist['median']:.{digits}f} / {dist['p99']:.{digits}f}"


def three(dist, digits=3):
    return "—" if dist is None else f"{dist['median']:.{digits}f} / {dist['p99']:.{digits}f} / {dist['max']:.{digits}f}"


def wide(text):
    """A text's width in terminal cells (a CJK character is two)."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def fit(text, width, right=False):
    gap = " " * max(0, width - wide(text))
    return gap + text if right else text + gap


def spread(values):
    """n, min, p1, median, p99, max — of the values that are not empty; None without any."""
    values = sorted(float(v) for v in values if v not in ("", None))
    if not values:
        return None
    return {"n": len(values), "min": values[0], "p1": on.quantile(values, 0.01), "median": on.quantile(values, 0.5),
            "p99": on.quantile(values, 0.99), "max": values[-1]}


def read_window(name, base, module=on):
    """A measured window -> {the window list's row, the check's rows, failed, figures, env, periods, refreshes} or None
    where it is not."""
    folder = pathlib.Path(base) / name
    if not (folder / "summary_replay.json").exists():
        return None
    rows, failed, figures = module.check(folder, name)
    w = module.window(name)
    tag = f"_P{float(w['budget_ms']):g}.csv"
    return {"w": w, "rows": rows, "failed": failed, "figures": figures, "periods": list(csv.DictReader(open(folder / ("periods" + tag)))),
            "refreshes": list(csv.DictReader(open(folder / ("refreshes" + tag)))),
            "env": json.loads((folder / "summary_replay.json").read_text())["environment"]}


def margins(periods, period_ms):
    """The first periods' and all periods' margins: the Expert's (D − expert_response_ms) and the joint's (P − the main mark)."""
    out = {}
    for label, group in (("first", [r for r in periods if r["tick"] == "1"]), ("all", periods)):
        for side, key in (("expert", "expert_response_ms"), ("joint", "period_response_wall_ms")):
            out[f"{label}_{side}"] = spread(period_ms - float(r[key]) for r in group if r[key] != "")
    return out


def append_cost(periods):
    """The append's cost by the number of layers appended: {count: {n, gap, host, both, joint}}."""
    groups = {}
    for r in periods:
        if r["appended"] != "":
            groups.setdefault(len(r["appended"].split("+")), []).append(r)
    return {count: {"n": len(group), "gap": spread(r["append_gap_ms"] for r in group), "host": spread(r["append_host_ms"] for r in group),
                    "both": spread(r["both_done_ms"] for r in group), "joint": spread(r["period_response_wall_ms"] for r in group)}
            for count, group in sorted(groups.items())}


def collect(base=HERE):
    """The windows in `base`: {name: the window read}; every window's expectation from its own table."""
    got = {}
    for w in on.windows():
        one = read_window(w["window"], base)
        if one is not None:
            one["expect"] = on.simulate(on.policy(w["window"]), w["policy"], float(w["loss_ms"]), append=w["append"], overhead=float(w["overhead"]))
            one["margins"], one["cost"] = margins(one["periods"], float(w["budget_ms"])), append_cost(one["periods"])
            got[w["window"]] = one
    return got


def step61(period_ms):
    """Step 6.1's four-period window at this budget (block graphs) where it is beside: its kinds' cycle medians and its
    KV figures — or None."""
    for base in (HERE.parent / "20261216-step61-static-plans", HERE.parent.parent / "20261216-step61-static-plans"):
        folder = base / S61[period_ms]
        if (folder / f"periods_P{period_ms:g}.csv").exists():
            kinds = {}
            for r in csv.DictReader(open(folder / f"periods_P{period_ms:g}.csv")):
                if r["refresh"] != "" and r["blocks"]:
                    kinds.setdefault(r["blocks"], []).append(float(r["period_response_ms"]) - float(r["wake_late_ms"]))
            run = list(json.load(open(folder / "summary_replay.json"))["runs"].values())[0]
            refresh = list(csv.DictReader(open(folder / f"refreshes_P{period_ms:g}.csv")))
            return {"kinds": {k: spread(v) for k, v in kinds.items()}, "k": run.get("k"), "violations": run.get("period_violations"),
                    "kv_ready": spread(r["t_publish_ms"] for r in refresh), "t_consume": spread(r["t_consume_ms"] for r in refresh)}
    return None


# a figure of a window: its title, its text from the window read, the expected text
FIGURES = (
    ("完整刷新周期数 k（中位 {分布} / 预期）",
     lambda x: f"{x['figures']['k_median']:g} {hist(x['figures']['k'])}", lambda x: f"{x['expect']['k']:g}"),
    ("有效刷新完成率（%）", lambda x: f"{x['figures']['completion_rate']:.1f}", lambda x: f"{100 if x['expect']['completed'] else 0:g}"),
    ("首拍 Expert 违约率（%）", lambda x: f"{x['figures']['first_tick']['expert_rate']:.1f}", lambda x: f"{100 * x['expect']['first_expert_late']:g}"),
    ("首拍联合违约率（%）", lambda x: f"{x['figures']['first_tick']['joint_rate']:.1f}", lambda x: f"{100 * x['expect']['periods'][0]['joint_late']:g}"),
    ("全部周期 Expert 违约率（%）", lambda x: f"{x['figures']['periods']['expert_rate']:.2f}", lambda x: f"{100 * x['expect']['expert_late'] / x['expect']['k']:.1f}"),
    ("全部周期联合违约率（%）", lambda x: f"{x['figures']['periods']['joint_rate']:.2f}", lambda x: f"{100 * x['expect']['joint_late'] / x['expect']['k']:.1f}"),
    ("暂停（每次刷新）", lambda x: f"{sum(x['figures']['pauses'].values()) / max(1, x['figures']['started']):.2f}", lambda x: f"{x['expect']['pauses']:g}"),
    ("首拍余量 Expert / 联合，最小（ms）", lambda x: f"{x['margins']['first_expert']['min']:.3f} / {x['margins']['first_joint']['min']:.3f}", lambda x: "—"),
    ("全部周期余量 Expert / 联合，最小（ms）", lambda x: f"{x['margins']['all_expert']['min']:.3f} / {x['margins']['all_joint']['min']:.3f}", lambda x: "—"),
    ("每刷新追加的层数（中位 / max / 预期）", lambda x: med_p99(x['figures']['appended_per_refresh']) if x['figures']['appended_per_refresh'] else "0",
     lambda x: f"{sum(p['appended'] for p in x['expect']['periods']):g}"),
    ("追加开销 gap（GPU 时钟，中位 / p99 / max，ms）", lambda x: three(x['figures']['append_gap_ms']), lambda x: "h = 1"),
    ("追加开销 host（主机时钟，中位 / p99 / max，ms）", lambda x: three(x['figures']['append_host_ms']), lambda x: "—"),
    ("决策开销 p99 / max（ms）", lambda x: "—" if x['figures']['decision_ms'] is None else f"{x['figures']['decision_ms']['p99']:.4f} / {x['figures']['decision_ms']['max']:.4f}",
     lambda x: "p99 ≤ 0.5"),
)
# the differences beside the table: the title, a window read as text (measured), its expectation as text, and the two as
# numbers (the differences between two windows are taken of these)
DIFFS = (
    ("KV 就绪时间 t_publish（中位 / p99；预期中位，ms）", lambda x: med_p99(x['figures']['kv_ready_ms']),
     lambda x: format(x['expect']['kv_ready_ms'], '.1f'), lambda x: x['figures']['kv_ready_ms']['median'], lambda x: x['expect']['kv_ready_ms']),
    ("新 KV 上首个动作的时间（中位 / p99；预期中位，ms）", lambda x: med_p99(x['figures']['t_action_ms']),
     lambda x: format(x['expect']['first_action_ms'], '.1f'), lambda x: x['figures']['t_action_ms']['median'], lambda x: x['expect']['first_action_ms']),
    ("完整刷新周期数 k（中位 / 预期）", lambda x: f"{x['figures']['k_median']:g}", lambda x: f"{x['expect']['k']:g}",
     lambda x: x['figures']['k_median'], lambda x: x['expect']['k']),
)


def table(base=HERE):
    base = pathlib.Path(base)
    got = collect(base)
    L = ["Step 6.3 — 机会式资源归还（R0 / R2 / R3）与同预算静态三拍（板上实测）", "=" * 118]
    for name in TABLES:
        one = on.online_policy.Policy(on.table(name))
        L.append(f"{name} sha256 {hashlib.sha256(on.table(name).read_bytes()).hexdigest()[:16]}: P = D = {one.period:g} ms，δ = {one.margin:g} ms，"
                 f"guard = 五个模型的最大值，原计划 {' | '.join(one.edges[one.plan[p]].label + f' @{one.edges[one.plan[p]].q}/{8 - one.edges[one.plan[p]].q}' for p in sorted(one.plan))}"
                 f"{'（静态三拍）' if name.endswith('k3D.json') else ''}；可发射配额 {sorted({e.q for edges in one.allowed.values() for e in edges if e.q != 8})}")
    L += [f"6 窗，已测得 {len(got)} 窗（通过检查 {sum(not x['failed'] for x in got.values())} 窗）；X = 0，单层子块 19 个，SM mask，每窗 250 刷新、lead-in 8；"
          "追加规则在双方完成时按实测时刻查冻结表，决策用的追加开销 h = 1 ms（板上实测见第 4 节）。",
          "预期 = 冻结表在冻结时间上的确定性轨迹（on_windows_frozen.csv）；冻结时间有 1–4 ms 的已知偏差（Step 6.2 第一轮），以实测为准。",
          "R3 在两个预算下按冻结表都不触发（没有一种追加能缩短余下的刷新）：R3 窗同时是 R0 的重复窗，两者之差 = 本批板上漂移的尺度。"]
    out = []
    for w in on.windows():
        x = got.get(w["window"])
        if x is None:
            continue
        f, memory, m, cost = x["figures"], x["env"].get("memory") or {}, x["margins"], x["cost"]
        row = {"window": w["window"], "budget_ms": w["budget_ms"], "mode": w["mode"], "policy": w["policy"], "append": w["append"],
               "check": "PASS" if not x["failed"] else "FAIL", "periods": f["periods"]["n"], "started": f["started"], "completed": f["started"] - f["unfinished"],
               "unfinished": f["unfinished"], "k": hist(f["k"]), "k_median": f["k_median"], "within_plan_rate": f["within_plan_rate"],
               "completion_rate": f["completion_rate"], "first_tick_expert_rate": f["first_tick"]["expert_rate"], "first_tick_joint_rate": f["first_tick"]["joint_rate"],
               "periods_expert_rate": f["periods"]["expert_rate"], "periods_joint_rate": f["periods"]["joint_rate"], "pauses": hist(f["pauses"]),
               "kv_ready_median": med(f["kv_ready_ms"]), "kv_ready_p99": "—" if f["kv_ready_ms"] is None else f"{f['kv_ready_ms']['p99']:.2f}",
               "kv_ready_max": "—" if f["kv_ready_ms"] is None else f"{f['kv_ready_ms']['max']:.2f}",
               "t_consume_median": med(spread(r["t_consume_ms"] for r in x["refreshes"])),
               "first_action_median": med(f["t_action_ms"]), "first_action_p99": "—" if f["t_action_ms"] is None else f"{f['t_action_ms']['p99']:.2f}",
               "first_tick_expert_margin_min": f"{m['first_expert']['min']:.3f}", "first_tick_joint_margin_min": f"{m['first_joint']['min']:.3f}",
               "first_tick_joint_margin_p1": f"{m['first_joint']['p1']:.3f}", "first_tick_joint_margin_median": f"{m['first_joint']['median']:.3f}",
               "all_expert_margin_min": f"{m['all_expert']['min']:.3f}", "all_joint_margin_min": f"{m['all_joint']['min']:.3f}",
               "asked": f["asked"], "appended_periods": f["appended_periods"], "appended_layers": f["appended_layers"],
               "appended_per_refresh_median": med(f["appended_per_refresh"]),
               "append_gap_median": med(f["append_gap_ms"]), "append_gap_p99": "—" if f["append_gap_ms"] is None else f"{f['append_gap_ms']['p99']:.4f}",
               "append_gap_max": "—" if f["append_gap_ms"] is None else f"{f['append_gap_ms']['max']:.4f}",
               "append_host_median": med(f["append_host_ms"]), "append_host_p99": "—" if f["append_host_ms"] is None else f"{f["append_host_ms"]['p99']:.4f}",
               "append_host_max": "—" if f["append_host_ms"] is None else f"{f['append_host_ms']['max']:.4f}",
               "both_done_median": med(f["both_done_ms"]),
               **{f"gap_by_{count}_median": med(c["gap"]) for count, c in cost.items()},
               **{f"gap_by_{count}_max": "—" if c["gap"] is None else f"{c['gap']['max']:.4f}" for count, c in cost.items()},
               **{f"host_by_{count}_median": med(c["host"]) for count, c in cost.items()},
               "expected_k": x["expect"]["k"], "expected_kv_ready_ms": x["expect"]["kv_ready_ms"], "expected_first_action_ms": x["expect"]["first_action_ms"],
               "kv_ready_minus_expected": f"{f['kv_ready_ms']['median'] - x['expect']['kv_ready_ms']:.2f}",
               "first_action_minus_expected": f"{f['t_action_ms']['median'] - x['expect']['first_action_ms']:.2f}",
               "decision_p99": "—" if f["decision_ms"] is None else f"{f['decision_ms']['p99']:.4f}", "decision_max": "—" if f["decision_ms"] is None else f"{f['decision_ms']['max']:.4f}",
               "backlog_p99": f"{f['backlog_ms']['p99']:.2f}", "capture_seconds": x["env"].get("capture_seconds"),
               "peak_rss_gib": memory.get("peak_rss_gib"), "torch_max_reserved_gib": memory.get("torch_max_reserved_gib")}
        out.append(row)
    # 1–2. a table a budget: a column a window, the figures and the differences beside
    number = 1
    for period, modes in GROUPS.items():
        cols = [(mode, got.get(f"s63-{mode}-P{period}-r1")) for mode in modes]
        have = sum(x is not None for _, x in cols)
        L.append("")
        L.append(f"{number}. {period} ms：" + " / ".join(MODE_CN[m] for m in modes) + f"（已测得 {have} / {len(modes)}）")
        L.append("  " + fit("指标（实测 / 预期）", 40) + "".join(fit(MODE_CN[m], COL, right=True) for m in modes))
        for title, text, expected in FIGURES:
            L.append("  " + fit(title, 40) + "".join(fit("—" if x is None else f"{text(x)} / {expected(x)}", COL, right=True) for _, x in cols))
        L.append("  " + fit("时间与拍数（实测 / 预期），及其两窗之差", 40) + "".join(fit(MODE_CN[m], COL, right=True) for m in modes)
                 + "".join(fit(f"{a} − {b}", 20, right=True) for a, b in PAIRS[period]))
        for title, text, expected, measured, wanted in DIFFS:
            line = "  " + fit(title, 40)
            for _, x in cols:
                line += fit("—" if x is None else f"{text(x)} / {expected(x)}", COL, right=True)
            for a, b in PAIRS[period]:
                both = got.get(f"s63-{a}-P{period}-r1"), got.get(f"s63-{b}-P{period}-r1")
                line += fit("—" if None in both else f"{measured(both[0]) - measured(both[1]):+.2f} / {wanted(both[0]) - wanted(both[1]):+.2f}", 20, right=True)
            L.append(line)
        L.append(f"  （差的两列：实测之差 / 冻结表预期之差；{'；'.join(f'{a} − {b} = {MODE_CN[a]} 对 {MODE_CN[b]}' for a, b in PAIRS[period])}。"
                 "按决策表，同预算下追加不改变首个动作所在的拍时，首个动作时间不变（190 ms）；把刷新从 4 拍缩到 3 拍时提前一个周期（200 ms）。）")
        number += 1
    # 3. a row a window
    L.append("")
    L.append(f"{number}. 每窗一行（按预算与窗口顺序）")
    L.append("  " + fit("窗口", 20) + fit("检查", 6) + fit("周期", 6) + fit("k", 12) + fit("首拍E%", 8) + fit("首拍J%", 8) + fit("全E%", 8) + fit("全J%", 8) + fit("完成%", 7)
             + fit("KV就绪 中位/p99", 18) + fit("首个动作 中位/p99", 18) + fit("追加/刷新", 10) + fit("首拍余量E/J 最小", 18) + fit("全周期余量E/J 最小", 20))
    for r in out:
        L.append("  " + fit(r["window"], 20) + fit(r["check"], 6) + fit(str(r["periods"]), 6) + fit(r["k"], 12) + fit(f"{r['first_tick_expert_rate']:.1f}", 8)
                 + fit(f"{r['first_tick_joint_rate']:.1f}", 8) + fit(f"{r['periods_expert_rate']:.2f}", 8) + fit(f"{r['periods_joint_rate']:.2f}", 8) + fit(f"{r['completion_rate']:.1f}", 7)
                 + fit(f"{r['kv_ready_median']} / {r['kv_ready_p99']}", 18) + fit(f"{r['first_action_median']} / {r['first_action_p99']}", 18) + fit(r["appended_per_refresh_median"], 10)
                 + fit(f"{r['first_tick_expert_margin_min']} / {r['first_tick_joint_margin_min']}", 18) + fit(f"{r['all_expert_margin_min']} / {r['all_joint_margin_min']}", 20))
    number += 1
    # 4. the append's own cost as measured
    L.append("")
    L.append(f"{number}. 追加的开销（实测；决策表里的 h = 1 ms = 规则 + 发射 + 通知，在 gap 里）")
    L.append("  " + fit("窗口", 20) + fit("追加层数", 10) + fit("周期数", 8) + fit("gap 中位/p99/max（ms）", 26, True)
             + fit("host 中位/p99/max（ms）", 26, True) + fit("双方完成 中位/p99（ms）", 22, True) + fit("追加后主指标 中位/p99（ms）", 26, True))
    for r in out:
        x = got[r["window"]]
        if not x["cost"]:
            L.append("  " + fit(r["window"], 20) + fit("—", 10) + fit("0", 8) + "（没有追加）")
            continue
        for count, c in x["cost"].items():
            L.append("  " + fit(r["window"], 20) + fit(str(count), 10) + fit(str(c["n"]), 8) + fit(three(c["gap"]), 26, True)
                     + fit(three(c["host"]), 26, True) + fit(med_p99(c["both"]), 22, True) + fit(med_p99(c["joint"]), 26, True))
    number += 1
    # 5. the granularity reading: this batch's plan periods beside Step 6.1's block graphs at the same budget
    L.append("")
    L.append(f"{number}. 粒度读数：原计划的几种周期（单层图组合，无追加的拍）对 Step 6.1 同预算的四拍计划（块图，SigLIP+1 | 6 | 6 | 5）")
    for period in GROUPS:
        old = step61(period)
        if old is None:
            continue
        L.append(f"  {period} ms，{S61[period]}（块图）：" + "；".join(f"{k} {v['median']:.2f}（n = {v['n']}）" for k, v in old["kinds"].items())
                 + f"；k {old['k']['median']:g}，违约 {old['violations']}，KV 就绪 {med(old['kv_ready'])}，首次消费 {med(old['t_consume'])} ms（Step 6.1 没有记首个动作）")
        for w in on.windows():
            x = got.get(w["window"])
            if x is None or float(w["budget_ms"]) != period:
                continue
            L.append(f"    {w['window']}：" + "；".join(f"{k} 周期 {v['cycle']:.2f}（n = {v['n_clean']}），Expert {v['expert']:.2f}" for k, v in x["figures"]["kinds"].items() if v["cycle"]))
    L.append("  （同层数的拍：块图的 pg1 / pg2 是 6 层一块，这里的 pg2+…+pg7 是 6 个单层图依次执行；两者之差 = 组合粒度的代价。）")
    return "\n".join(L) + "\n", out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default=str(HERE), type=pathlib.Path)
    args = parser.parse_args()
    text, rows = table(args.folder)
    (args.folder / "on_table.txt").write_text(text)
    if rows:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(args.folder / "on_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
