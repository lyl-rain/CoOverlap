#!/usr/bin/env python3
"""The fixed conditions of the k = 3 windows (results/20261214-k3-feasibility; the user's "第一步：验证 k=3 是否可行"
of 2026-12-14): the M3 set (pi05/m3.py) with its three split-dependent rows changed — the split 2,8,8 (SigLIP + 2 |
8 | 8 PaliGemma layers), k = 3 and the work of one refresh (18 layers, 3 Expert jobs, 30 denoise steps) — and what a
k = 3 window is read for beside them. m3.py itself is not edited: its module constants SPLIT, K and WORK are set here
before its own `arguments` and `check` run, so everything else (the board, the checkpoint and its precision, the 561
layout, ten Expert steps a period as one graph, two KV versions, the clocks, the plan's rows on every period, the
witness of each quota) is read by m3's code. The options carry --plan 2,1,1: the first period of a refresh takes
siglip and pg0, the second pg1, the third pg2.

    k3.py arguments --plan FILE [--period 185] [--unlocked]
    k3.py check DIR --plan FILE [--period 185] [--untimed]
    k3.py table

What `check` adds to m3's rows (both must hold):
  周期组成              every counted period's sub-blocks are --plan 2,1,1's, by the period's place in the refresh cycle
  预热段                the lead-in is a whole number of plan cycles and its periods are the plan's cycle too: the tool indexes
                        the plan by (the period's index - the lead-in) modulo k and takes the next sub-blocks of the
                        scratch refresh, so a lead-in that is not a multiple of k runs the plan a phase off — with
                        --plan 2,1,1 and a lead-in of 8: siglip | pg0 | pg1+pg2, a 16-layer period of ~289 ms — and
                        hands the counted periods the backlog that makes (found 2026-12-14 in this batch's first run)
  查: 各周期的 GPU 工作量  a period's GPU cycle by events (period_response_ms - wake_late_ms, median) against what the
                        board measured for the same kind of period where it did — pg1 at 3/5: V6_L8_q3
                        (results/20261214-v6-prospective, n = 30); SigLIP + pg0 at 2/6: the 500 first periods of
                        results/20261212-lifecycle/lv-fixed-P185 — within -1...+6 ms (the budget sweep's gate), the Expert
                        job within +-5 % of the same reference. SigLIP + pg0 at 3/5 and pg2 (the 8 layers from layer
                        10) were never measured: their figures are shown beside the frozen model's prediction (out of
                        k3_predictions_frozen.csv in this folder), not judged.
"""
import argparse
import csv
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
for CANDIDATE in (HERE / "code" / "pi05", HERE / "pi05", HERE.parent.parent / "pi05"):
    # this file in the batch folder beside a frozen copy; this file itself in a frozen copy; the batch folder in the
    # live tree with no frozen copy (the tests)
    if (CANDIDATE / "m3.py").exists():
        sys.path.insert(0, str(CANDIDATE))
        break
import m3  # noqa: E402

SPLIT, PERIODS = [2, 8, 8], [2, 1, 1]
BLOCKS = ["siglip"] + [f"pg{i}" for i in range(len(SPLIT))]
LAYERS = dict(zip(BLOCKS, [0] + SPLIT))
m3.SPLIT, m3.K = SPLIT, len(PERIODS)                 # the three rows that change; m3's own code reads them
m3.WORK = {"layers": sum(SPLIT), "expert_jobs": len(PERIODS), "denoise_steps": len(PERIODS) * m3.STEPS}
CYCLE, at = [], 0                                    # the sub-blocks of each period of a refresh, in plan order
for take in PERIODS:
    CYCLE.append(BLOCKS[at:at + take])
    at += take
PERIOD_MS = 185
REFERENCE = {   # a period's GPU work as the board measured it: (the cycle by events, the Expert job), ms
    ("pg1", 3): (183.895, 183.895, "V6_L8_q3 of results/20261214-v6-prospective, n = 30"),
    ("siglip+pg0", 2): (172.68, 172.67, "the first periods of results/20261212-lifecycle/lv-fixed-P185, n = 500"),
}
GATE_MS = (-1.0, 6.0)     # the cycle's median against its reference, as results/20261214-budget-sweep's sweep_check.py
GATE_EXPERT = 0.05        # the Expert job's median against its reference
NOTE = ("the M3 set with the split 2,8,8, k = 3 and the work of a refresh (18 layers, 3 Expert jobs, 30 steps) in place of "
        "M3's k = 8 split; --plan 2,1,1")


def quantile(values, q):
    s = sorted(values)
    pos = q * (len(s) - 1)
    low = int(pos)
    return s[low] + (s[min(low + 1, len(s) - 1)] - s[low]) * (pos - low)


def arguments(plan, period_ms=PERIOD_MS, locked=True):
    """The replay_run.py options of a k = 3 window: m3's select options (the split as set above) and --plan."""
    return m3.arguments(m3.PLAN_MODE, period_ms, locked=locked, plan=plan) + ["--plan", ",".join(str(n) for n in PERIODS)]


def frozen_predictions(folder=HERE):
    """{model: {period: joint}} from the frozen predictions beside this script; {} when they are not there."""
    path = pathlib.Path(folder) / "k3_predictions_frozen.csv"
    out = {}
    if not path.exists():
        return out
    for r in csv.DictReader(open(path)):
        if r["plan"] in ("C", "D") and r["joint_pred_ms"]:
            out.setdefault(r["model"], {})[r["plan"], int(r["period"])] = float(r["joint_pred_ms"])
    return out


def periods_of(folder):
    """The counted periods' rows, in the order the tool wrote them."""
    rows = []
    for name in sorted(pathlib.Path(folder).glob("periods_P*.csv")):
        rows += list(csv.DictReader(open(name)))
    return rows


def check(folder, plan, period_ms=PERIOD_MS, untimed=False):
    """Read a window back -> (rows, failed) in m3.check's form: m3's rows, then this batch's."""
    folder = pathlib.Path(folder)
    rows, failed = m3.check(folder, m3.PLAN_MODE, period_ms, untimed=untimed, plan=plan)
    n_m3 = len(rows)                                     # m3's rows; the ones added below are this batch's
    summary = json.load(open(folder / "summary_replay.json"))
    run = list(summary["runs"].values())[0] if summary["runs"] else {}
    wanted = m3.plan_of(plan)
    quota = {e["block"]: e["vlm_tpcs"] for e in wanted}
    plan_name = "C" if quota["siglip"] == 3 else "D"     # the two plans of this batch differ in the first period only
    periods = periods_of(folder)

    def row(what, fixed, read, ok, must=True):
        rows.append((len(rows) + 1, what, fixed, read, bool(ok), must))

    # every counted period's sub-blocks are --plan 2,1,1's, by its place in the refresh cycle
    off = []
    for r in periods:
        i = int(r["period"])
        names = CYCLE[i % len(CYCLE)]
        if r["blocks"] != "+".join(names) or (r.get("execution"), r.get("vlm_tpcs"), r.get("expert_tpcs")) != (
                "co-run", str(quota[names[0]]), str(m3.BOARD["tpcs"] - quota[names[0]])):
            off.append(f"#{i}: {r['blocks']} ran {r.get('execution')} {r.get('vlm_tpcs')}/{r.get('expert_tpcs')}, the plan "
                       f"has {'+'.join(names)} at {quota[names[0]]}/{m3.BOARD['tpcs'] - quota[names[0]]}")
    row("周期组成", "每个刷新 3 个周期: " + " | ".join("+".join(n) for n in CYCLE) + "（--plan 2,1,1），共跑周期 = 计划的周期数",
        f"{len(periods)} 个计费周期（摘要 {run.get('periods', '—')}），偏离 {len(off)} 个" + (f": {off[:2]}" if off else ""),
        not off and len(periods) > 0 and len(periods) == run.get("periods"))

    # the lead-in: whole plan cycles, in the plan's own phase (the counted periods start with no backlog of its making)
    lead = []
    for path in sorted(folder.glob("leadin_P*.csv")):
        lead += list(csv.DictReader(open(path)))
    off = [f"#{r['period']}: {r['blocks']}" for r in lead if r["blocks"] != "+".join(CYCLE[int(r["period"]) % len(CYCLE)])]
    row("预热段（lead-in）", "整数个计划周期（lead-in 是 k = 3 的倍数），每个周期的子块 = 计划的循环",
        f"{len(lead)} 个周期（{len(lead) % len(CYCLE)} mod {len(CYCLE)}）: " + " | ".join(r["blocks"] for r in lead)
        + (f"；偏离 {len(off)} 个: {off[:3]}" if off else ""), len(lead) % len(CYCLE) == 0 and not off)

    # a period's GPU work against what the board measured for its kind, where it did
    pred = frozen_predictions()
    selected = "M1a-abs"
    text, bad, kinds = [], [], {}
    for names in CYCLE:
        kind = "+".join(names)
        mine = [r for r in periods if r["blocks"] == kind]
        if not mine:
            bad.append(f"{kind}: 没有这样的周期")
            continue
        cycle = [float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in mine]
        expert = [float(r["expert_ms"]) for r in mine]
        vlm = [float(r["vlm_span_ms"]) for r in mine]
        c50, e50 = quantile(cycle, 0.5), quantile(expert, 0.5)
        kinds[kind] = {"n": len(mine), "cycle": c50, "cycle_p95": quantile(cycle, 0.95), "cycle_p99": quantile(cycle, 0.99),
                       "expert": e50, "vlm": quantile(vlm, 0.5)}
        ref = REFERENCE.get((kind, quota[names[0]]))
        line = (f"{kind} @{quota[names[0]]}/{m3.BOARD['tpcs'] - quota[names[0]]}: 周期 {c50:.2f}（p95 {quantile(cycle, 0.95):.2f}，"
                f"p99 {quantile(cycle, 0.99):.2f}），Expert {e50:.2f}，VLM {quantile(vlm, 0.5):.2f} ms，n = {len(mine)}")
        if ref:
            ok = ref[0] + GATE_MS[0] <= c50 <= ref[0] + GATE_MS[1] and abs(e50 - ref[1]) <= GATE_EXPERT * ref[1]
            line += f"；参照 {ref[0]:.2f}（{ref[2]}）: {c50 - ref[0]:+.2f} ms，Expert {e50 - ref[1]:+.2f}"
            if not ok:
                bad.append(f"{kind}: 周期 {c50:.2f} 对参照 {ref[0]:.2f}（门槛 {GATE_MS[0]:g}…+{GATE_MS[1]:g} ms），"
                           f"Expert {e50:.2f} 对 {ref[1]:.2f}（±{GATE_EXPERT:.0%}）")
        else:
            p = pred.get(selected, {}).get((plan_name, CYCLE.index(names) + 1))
            line += "；这一种周期没有实测参照" + (f"，冻结预测 {p:.2f}（{selected}）: {c50 - p:+.2f} ms" if p else "")
        text.append(line)
    row("查: 各周期的 GPU 工作量", "有实测参照的周期（pg1 @3/5，SigLIP+pg0 @2/6）: 周期中位数在参照 -1…+6 ms 内，Expert 在 ±5 % 内",
        "；".join(text) or "未记录", not bad and bool(periods))
    return rows, failed + [r for r in rows[n_m3:] if not r[4] and r[5]], kinds


def render(rows, failed, folder, period_ms, plan):
    text = m3.render(rows, failed, folder, m3.PLAN_MODE, period_ms, plan=plan)
    return text.replace("M3 fixed conditions — ", f"k = 3 fixed conditions ({NOTE}) — ", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("arguments")
    one.add_argument("--plan", type=pathlib.Path, required=True)
    one.add_argument("--period", type=float, default=PERIOD_MS)
    one.add_argument("--unlocked", action="store_true", help="a smoke without the lock: no --expect-clocks")
    two = sub.add_parser("check")
    two.add_argument("folder", type=pathlib.Path)
    two.add_argument("--plan", type=pathlib.Path, required=True)
    two.add_argument("--period", type=float, default=PERIOD_MS)
    two.add_argument("--untimed", action="store_true", help="a smoke run without the lock: frequencies shown, not judged")
    sub.add_parser("table")
    args = parser.parse_args()
    if args.command == "arguments":
        print(" ".join(arguments(args.plan, args.period, locked=not args.unlocked)))
    elif args.command == "table":
        print(m3.table())
    else:
        rows, failed, _ = check(args.folder, args.plan, args.period, untimed=args.untimed)
        print(render(rows, failed, args.folder, args.period, args.plan))
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
