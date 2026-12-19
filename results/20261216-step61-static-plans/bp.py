#!/usr/bin/env python3
"""Step 6.1's fixed conditions, options and check (results/20261216-step61-static-plans; the user's "Step 6.1：验证
静态模型规划" of 2026-12-16): pi05/m3.py's set — the board, the checkpoint and its precision, the 561 layout, ten
Expert steps a period as one graph, two KV versions, the clocks, the plan's rows on every period, the witness of
each quota — with its three split-dependent rows set per plan, and what a window of this batch is read for beside
them. m3.py itself is not edited: its module constants SPLIT, K and WORK are set here before its own `arguments`
and `check` run. The plans, the windows and the predictions come from the files bp_predict.py froze before the
board (bp_plans.csv, bp_windows_frozen.csv, bp_predictions_frozen.csv); a plan file whose sha256 is not the frozen
one is refused, so a window is never started on a plan that was edited.

    bp.py arguments --plan NAME [--period 185] [--unlocked]      the replay_run.py options of a window of that plan
    bp.py check DIR --plan NAME [--period 185] [--untimed]       a window read back
    bp.py plans / bp.py windows                                   the tables as text

The six plans (all co-run rows, VLM TPCs / Expert TPCs per sub-block):
    k4_ref     SigLIP+2 | 6 | 6 | 4   at 2/6 throughout            the baseline of 180 and 185 ms
    k4_tail3   SigLIP+2 | 6 | 6 | 4   the last period at 3/5       the last-period quota change (Step 5.3's A3 at 180)
    s200_A2    SigLIP+6 | 10 | 2      at 3/5 throughout            Step 5.3's A2 at 200 ms: one quota for the refresh
    s200_A3    SigLIP+6 | 10 | 2      the last period at 4/4       Step 5.3's A3 at 200 ms: a quota a period
    k3_D       SigLIP+2 | 8 | 8       at 2/6, 3/5, 3/5             the three-period plan of 190-192 ms
    k2_33      SigLIP+7 | 11          at 3/5 throughout            the two-period plan of 214-216 ms

What `check` adds to m3's rows (the first two and the judged part of the third must hold):
  周期组成              every counted period's sub-blocks are its plan's --plan's, by the period's place in the refresh cycle
  预热段（lead-in）      the lead-in is a whole number of plan cycles and its periods are the plan's cycle too: the tool indexes
                        the plan by (the period's index - the lead-in) modulo k, so a lead-in that is not a multiple of k
                        runs the plan a phase off and hands the counted periods a backlog (2026-12-14, k = 3 with 8)
  查: 各周期的 GPU 工作量  a period's cycle by events (period_response_ms - wake_late_ms, median) and its Expert job
                        against what the board measured for the same kind of period where it did — SigLIP+2 @2/6, 6 layers
                        @2/6, 4 layers @2/6, 8 layers @3/5 — within -2...+6 ms and +-5 % (judged);
                        4 layers @3/5 beside the pair cell of 2026-12-14 (another harness: shown, not judged); the
                        other kinds beside the frozen predictions (shown, not judged — this batch tests them)
  查: Expert 任务的尾    per kind of period, the Expert job's p99 over its median at most 15 ms (a window beside
                        another job shows a long tail there; the clean windows' are 1.5-3 ms)
"""
import argparse
import csv
import hashlib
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

TABLES = (HERE, HERE / "code")            # the batch folder, or the frozen copy beside this script
MODELS = ("Full-72/abs", "five-max")      # what the kinds are shown beside: the paper's fit, the five fits' maximum
# what the board measured for a kind of period: (the cycle by events, the Expert job), ms — a period's GPU cycle is
# the Expert's end in each of these (the Expert job ends last). The keys: (PaliGemma layers, SigLIP in the period, VLM TPCs)
REFERENCE = {
    (2, True, 2): (173.368, 173.367, True, "the first periods of results/20261212-lifecycle/lv-fixed-P185 (172.675), "
                  "lv-fixed-P180 (173.974) and results/20261214-k3-feasibility-l9/k3-D-190 (173.456), n = 500/500/100: their mean"),
    (6, False, 2): (170.404, 170.402, True, "the 6-layer periods of lv-fixed-P185 (170.005, 170.030) and lv-fixed-P180 "
                   "(170.778, 170.802), n = 500 each: their mean"),
    (4, False, 2): (163.802, 163.800, True, "the 4-layer periods of lv-fixed-P185 (163.507) and lv-fixed-P180 (164.096), "
                    "n = 500 each: their mean"),
    (8, False, 3): (184.090, 184.088, True, "the 8-layer periods of k3-D-190 (184.184, 184.093) and k3-C-190 (184.071, "
                    "184.011), n = 100 each: their mean"),
    (4, False, 3): (172.42, 172.42, False, "the pair cell L4_q3 of results/20261214-fixed-cells (n = 30, pair_run.py, the "
                    "Expert job as ten step graphs): another harness, shown and not judged"),
}
GATE_MS = (-2.0, 6.0)      # a judged kind's cycle median against its reference
GATE_EXPERT = 0.05         # its Expert job's median against the reference's
GATE_TAIL = 15.0           # a kind's Expert job: p99 over median
NOTE = "the M3 set with the split, k and the work of a refresh set per plan (bp_plans.csv); every window a plan's replay"
_cache = {}


def table(name):
    for base in TABLES:
        if (base / name).exists():
            return base / name
    raise SystemExit(f"{name} is beside neither this script nor its frozen copy")


def plans():
    if not _cache:
        for r in csv.DictReader(open(table("bp_plans.csv"))):
            _cache[r["plan"]] = dict(file=r["file"], sha256=r["sha256"], split=[int(x) for x in r["split"].split(",")],
                                     takes=[int(x) for x in r["takes"].split(",")], k=int(r["k"]), lead_in=int(r["lead_in"]),
                                     expert=(int(r["expert_lo"]), int(r["expert_hi"])))
    return _cache


def windows():
    return list(csv.DictReader(open(table("bp_windows_frozen.csv"))))


def plan_file(name, bases=TABLES):
    """The plan's file, where it is (the batch folder or the frozen copy) — refused unless it is the frozen bytes."""
    for base in bases:
        path = base / plans()[name]["file"]
        if path.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != plans()[name]["sha256"]:
                raise SystemExit(f"{path} is sha256 {digest}, not the frozen {plans()[name]['sha256']}: not running on it")
            return path
    raise SystemExit(f"the plan of {name} is beside neither this script nor its frozen copy: {plans()[name]['file']}")


def blocks_of(name):
    return ["siglip"] + [f"pg{i}" for i in range(len(plans()[name]["split"]))]


def cycle_of(name):
    """The sub-blocks of each period of a refresh, in plan order."""
    blocks, at = blocks_of(name), []
    pos = 0
    for take in plans()[name]["takes"]:
        at.append(blocks[pos:pos + take])
        pos += take
    return at


def set_up(name):
    """m3's three split-dependent rows as this plan's -> the plan."""
    one = plans()[name]
    m3.SPLIT, m3.K = one["split"], one["k"]
    m3.WORK = {"layers": sum(one["split"]), "expert_jobs": one["k"], "denoise_steps": one["k"] * m3.STEPS}
    return one


def kind_of(names, split):
    """A period's kind: (its PaliGemma layers, whether it carries SigLIP)."""
    return sum(split[int(n[2:])] for n in names if n != "siglip"), names[0] == "siglip"


def arguments(name, period_ms, locked=True):
    """The replay_run.py options of a window of plan `name` at P = period_ms: m3's select options under the plan's
    split, and --plan."""
    one = set_up(name)
    file = plan_file(name)
    return m3.arguments(m3.PLAN_MODE, period_ms, locked=locked, plan=file) + ["--plan", ",".join(str(t) for t in one["takes"])]


def predictions(name):
    """{(tick): {model: (E, J, U)}} from the frozen predictions beside this script; {} when they are not there."""
    path = table("bp_predictions_frozen.csv")
    out = {}
    for r in csv.DictReader(open(path)):
        if r["plan"] == name:
            out.setdefault(int(r["tick"]), {})[r["model"]] = (float(r["E"]), float(r["J"]), float(r["U"]))
    return out


def periods_of(folder):
    """The counted periods' rows, in the order the tool wrote them."""
    rows = []
    for name in sorted(pathlib.Path(folder).glob("periods_P*.csv")):
        rows += list(csv.DictReader(open(name)))
    return rows


def quantile(values, q):
    s = sorted(values)
    pos = q * (len(s) - 1)
    low = int(pos)
    return s[low] + (s[min(low + 1, len(s) - 1)] - s[low]) * (pos - low)


def check(folder, name, period_ms, untimed=False):
    """Read a window back -> (rows, failed, kinds) in m3.check's form: m3's rows, then this batch's."""
    folder = pathlib.Path(folder)
    one = set_up(name)
    file = plan_file(name)
    rows, failed = m3.check(folder, m3.PLAN_MODE, period_ms, untimed=untimed, plan=file)
    n_m3 = len(rows)
    summary = json.load(open(folder / "summary_replay.json"))
    run = list(summary["runs"].values())[0] if summary["runs"] else {}
    wanted = m3.plan_of(file)
    quota = {e["block"]: e["vlm_tpcs"] for e in wanted}
    cycle, split, k = cycle_of(name), one["split"], one["k"]
    periods = periods_of(folder)
    pred = predictions(name)

    def row(what, fixed, read, ok, must=True):
        rows.append((len(rows) + 1, what, fixed, read, bool(ok), must))

    # every counted period's sub-blocks are its plan's, by its place in the refresh cycle
    off = []
    for r in periods:
        i = int(r["period"])
        names = cycle[i % k]
        if r["blocks"] != "+".join(names) or (r.get("execution"), r.get("vlm_tpcs"), r.get("expert_tpcs")) != (
                "co-run", str(quota[names[0]]), str(m3.BOARD["tpcs"] - quota[names[0]])):
            off.append(f"#{i}: {r['blocks']} ran {r.get('execution')} {r.get('vlm_tpcs')}/{r.get('expert_tpcs')}, the plan "
                       f"has {'+'.join(names)} at {quota[names[0]]}/{m3.BOARD['tpcs'] - quota[names[0]]}")
    row("周期组成", f"每个刷新 {k} 个周期: " + " | ".join("+".join(n) for n in cycle) + f"（--plan {','.join(map(str, one['takes']))}），共跑周期 = 计划的周期数",
        f"{len(periods)} 个计费周期（摘要 {run.get('periods', '—')}），偏离 {len(off)} 个" + (f": {off[:2]}" if off else ""),
        not off and len(periods) > 0 and len(periods) == run.get("periods"))

    # the lead-in: whole plan cycles, in the plan's own phase
    lead = []
    for path in sorted(folder.glob("leadin_P*.csv")):
        lead += list(csv.DictReader(open(path)))
    off = [f"#{r['period']}: {r['blocks']}" for r in lead if r["blocks"] != "+".join(cycle[int(r["period"]) % k])]
    row("预热段（lead-in）", f"整数个计划周期（lead-in 是 k = {k} 的倍数），每个周期的子块 = 计划的循环",
        f"{len(lead)} 个周期（{len(lead) % k} mod {k}）: " + " | ".join(r["blocks"] for r in lead)
        + (f"；偏离 {len(off)} 个: {off[:3]}" if off else ""), len(lead) % k == 0 and not off)

    # a period's GPU work: against what the board measured for its kind where it did, beside the prediction elsewhere
    text, bad, kinds, tail_bad = [], [], {}, []
    release = 0.094   # a period's release -> its start event (Step 5.3's overhead table); the model's times start at the release
    for names in cycle:
        kind_text = "+".join(names)
        mine = [r for r in periods if r["blocks"] == kind_text]
        if not mine:
            bad.append(f"{kind_text}: 没有这样的周期")
            continue
        cyc = [float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in mine]
        expert = [float(r["expert_ms"]) for r in mine]
        vlm = [float(r["vlm_span_ms"]) for r in mine]
        c50, e50 = quantile(cyc, 0.5), quantile(expert, 0.5)
        layers, sig = kind_of(names, split)
        q = quota[names[0]]
        tail = quantile(expert, 0.99) - e50
        kinds[kind_text] = {"n": len(mine), "cycle": c50, "cycle_p95": quantile(cyc, 0.95), "cycle_p99": quantile(cyc, 0.99),
                            "cycle_max": max(cyc), "expert": e50, "expert_p99": quantile(expert, 0.99), "expert_max": max(expert),
                            "vlm": quantile(vlm, 0.5), "tail": tail, "layers": layers, "siglip": sig, "q": q}
        line = (f"{kind_text} @{q}/{m3.BOARD['tpcs'] - q}: 周期 {c50:.2f}（p99 {quantile(cyc, 0.99):.2f}），Expert {e50:.2f}"
                f"（p99 {quantile(expert, 0.99):.2f}），VLM {quantile(vlm, 0.5):.2f} ms，n = {len(mine)}")
        ref = REFERENCE.get((layers, sig, q))
        if ref:
            ok = ref[0] + GATE_MS[0] <= c50 <= ref[0] + GATE_MS[1] and abs(e50 - ref[1]) <= GATE_EXPERT * ref[1]
            line += (f"；参照 {ref[0]:.2f}（{'实测均值' if ref[2] else '仅对照，不计'}）: {c50 - ref[0]:+.2f} ms，Expert {e50 - ref[1]:+.2f}"
                     if ref[2] else f"；对照 {ref[0]:.2f}（{ref[3][:70]}）: {c50 - ref[0]:+.2f} ms，Expert {e50 - ref[1]:+.2f}")
            if ref[2] and not ok:
                bad.append(f"{kind_text}: 周期 {c50:.2f} 对参照 {ref[0]:.2f}（门槛 {GATE_MS[0]:g}…+{GATE_MS[1]:g} ms），"
                           f"Expert {e50:.2f} 对 {ref[1]:.2f}（±{GATE_EXPERT:.0%}）")
        p = pred.get(cycle.index(names) + 1, {})
        if p:
            for model in MODELS:
                e, j, u = p[model]
                line += f"；{model} 预测 周期 {j - release:.2f} / Expert {e - release:.2f} / VLM {u - release - 0.496:.2f}"
        text.append(line)
        if tail > GATE_TAIL:
            tail_bad.append(f"{kind_text}: Expert p99 比中位数高 {tail:.1f} ms")
    row("查: 各周期的 GPU 工作量", "有实测参照的周期（SigLIP+2 @2/6，6 层 @2/6，4 层 @2/6，8 层 @3/5）: 周期中位数在参照 -2…+6 ms 内，Expert 在 ±5 % 内",
        "；".join(text) or "未记录", not bad and bool(periods))
    row("查: Expert 任务的尾", f"每种周期的 Expert 任务：p99 比中位数至多高 {GATE_TAIL:g} ms",
        "；".join(f"{k_}: +{v['tail']:.2f} ms" for k_, v in kinds.items()) or "未记录", not tail_bad and bool(periods))
    return rows, failed + [r for r in rows[n_m3:] if not r[4] and r[5]], kinds


def render(rows, failed, folder, period_ms, name):
    text = m3.render(rows, failed, folder, m3.PLAN_MODE, period_ms, plan=plan_file(name))
    return text.replace("M3 fixed conditions — ", f"Step 6.1 fixed conditions ({NOTE}) — ", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("arguments")
    one.add_argument("--plan", required=True)
    one.add_argument("--period", type=float, required=True)
    one.add_argument("--unlocked", action="store_true", help="a smoke without the lock: no --expect-clocks")
    two = sub.add_parser("check")
    two.add_argument("folder", type=pathlib.Path)
    two.add_argument("--plan", required=True)
    two.add_argument("--period", type=float, required=True)
    two.add_argument("--untimed", action="store_true", help="a smoke run without the lock: frequencies shown, not judged")
    sub.add_parser("plans")
    sub.add_parser("windows")
    sub.add_parser("window-list", help="the windows as the driver reads them: name plan budget refreshes lead-in lo hi")
    three = sub.add_parser("gate", help="the Expert-time gate of the warm-up for a plan, as --expect-expert-ms takes it: lo,hi")
    three.add_argument("--plan", required=True)
    four = sub.add_parser("lead-in", help="the lead-in of a plan (a multiple of k)")
    four.add_argument("--plan", required=True)
    args = parser.parse_args()
    if args.command == "arguments":
        print(" ".join(arguments(args.plan, args.period, locked=not args.unlocked)))
    elif args.command == "plans":
        for name, one_plan in plans().items():
            print(f"{name:9s} {one_plan['file']:20s} split {one_plan['split']} takes {one_plan['takes']} k {one_plan['k']} "
                  f"lead-in {one_plan['lead_in']} Expert gate {one_plan['expert']}")
    elif args.command == "windows":
        for w in windows():
            print(f"{w['window']:24s} {w['plan']:9s} P = {w['budget_ms']} ms, {w['refreshes']} refreshes, lead-in {w['lead_in']}, "
                  f"Expert gate {w['expert_lo']}-{w['expert_hi']} ms")
    elif args.command == "window-list":     # what the driver reads: name plan budget refreshes lead-in expert_lo expert_hi
        for w in windows():
            print(w["window"], w["plan"], w["budget_ms"], w["refreshes"], w["lead_in"], w["expert_lo"], w["expert_hi"])
    elif args.command == "gate":       # as replay_run.py's --expect-expert-ms takes it: lo,hi
        print("%d,%d" % plans()[args.plan]["expert"])
    elif args.command == "lead-in":
        print(plans()[args.plan]["lead_in"])
    else:
        rows, failed, _ = check(args.folder, args.plan, args.period, untimed=args.untimed)
        print(render(rows, failed, args.folder, args.period, args.plan))
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
