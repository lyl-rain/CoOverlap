#!/usr/bin/env python3
"""The figures of the plan batch (results/20261213-m3-select) across its windows — what the user asked to see
(2026-12-13): per sub-block the predicted and the measured; the period's and the Expert's p50 / p95 / p99; what a
refresh adds up to and when its KV is published; what the plan lookup and the quota switch cost; and the three
comparisons the step names, paired by round, with the range between windows. Zero and negative results stay in.

A scheme's windows are its plan-<scheme>-P<period>-r<n> folders that passed. A round is one window of every scheme
with the same n, and the driver rotated the order every round (round 1 S, F, SEL-1, SEL-2; round 2 F, SEL-1, SEL-2,
S; round 3 SEL-1, SEL-2, S, F), so a comparison per round pairs windows that ran in one stretch.
  measured   period_response_wall_ms, the main mark (release -> the host's completion notice), and the other marks of
             the periods' and the refreshes' CSV — the raw per-period data every window keeps
  quantiles  p50 / p95 / p99 by linear interpolation; over the periods of a scheme's windows pooled, and beside them
             the range the windows' own p50s span
  predicted  the joint medians of the grid's cells the plan selects (pi05/plan_selector.py's rule at 1 ms)
The references of section 4 are windows that ran one execution for a whole refresh under the same fixed conditions:
the serial and the fixed mode of the M3 batch (results/20261213-m3-conditions) and the VLM 1-TPC window of the quota
sweep (results/20261213-m3-quota). What the figures say is the student's.

Usage: select_table.py <batch folder> [--grid results/20261213-pair-grid/pair_grid.csv] [--period 180] [--out DIR]
"""
import argparse
import csv
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "pi05"))
import plan_selector as selector  # noqa: E402

SCHEMES = ("S", "F", "SEL-1", "SEL-2")
MAIN = "period_response_wall_ms"
SIDES = ("serial", "2/6", "1/7")
REFERENCES = {   # a window of one execution for a whole refresh, under the same fixed conditions
    "serial": "results/20261213-m3-conditions/m3-serial-P180",
    "2/6": "results/20261213-m3-conditions/m3-fixed-P180",
    "1/7": "results/20261213-m3-quota/q1-fixed-P180",
}


def quantile(values, q):
    """Linear interpolation between the order statistics (numpy's default)."""
    s = sorted(values)
    pos = q * (len(s) - 1)
    low = int(pos)
    return s[low] + (s[min(low + 1, len(s) - 1)] - s[low]) * (pos - low)


def p3(values):
    return [quantile(values, q) for q in (0.5, 0.95, 0.99)] if values else [float("nan")] * 3


def trio(values, digits=2):
    return " / ".join(f"{v:.{digits}f}" for v in values)


def spread(values, digits=2):
    """The median of a scheme's windows' figures and the range they span: 'median (lo–hi)'."""
    if not values:
        return "—"
    lo, hi = min(values), max(values)
    return f"{statistics.median(values):.{digits}f}" + (f" ({lo:.{digits}f}–{hi:.{digits}f})" if hi - lo >= 0.5 * 10 ** (-digits) else f" ({lo:.{digits}f})")


def window(folder, period, blocks):
    """One window's raw rows and what is read together out of them. A period's side is its execution as the step's
    tables write it (serial, or VLM TPCs / Expert TPCs); a window of one mode has it from its summary."""
    summary = json.load(open(folder / "summary_replay.json"))
    co = summary["environment"].get("co_run") or {}
    rows = list(csv.DictReader(open(folder / f"periods_P{period:g}.csv")))
    refreshes = list(csv.DictReader(open(folder / f"refreshes_P{period:g}.csv")))
    default = f"{co['vlm_tpcs']}/{8 - co['vlm_tpcs']}" if co.get("vlm_tpcs") else "serial"   # a plan's windows carry each period's
    out = {"name": folder.name, "periods": len(rows), "side": {}, "by_block": {}, "refresh": {}}

    def bucket(store, key, row):
        one = store.setdefault(key, {"mark": [], "expert": [], "vlm": [], "cycle": [], "expert_response": [], "wake": [], "vlm_start": []})
        one["mark"].append(float(row[MAIN]))
        one["expert"].append(float(row["expert_ms"]))
        one["vlm"].append(float(row["vlm_ms"]))
        one["cycle"].append(float(row["period_response_ms"]) - float(row["wake_late_ms"]))   # the events' cycle, no lateness
        one["expert_response"].append(float(row["expert_response_ms"]))
        one["wake"].append(float(row["wake_late_ms"]))
        if row["vlm_start_ms"] != "":
            one["vlm_start"].append(float(row["vlm_start_ms"]))

    for row in rows:
        side = "serial" if row.get("execution") == "serial" else (
            f"{row['vlm_tpcs']}/{row['expert_tpcs']}" if row.get("execution") else default)
        bucket(out["side"], side, row)
        bucket(out["by_block"], row["block"], row)
        one = out["refresh"].setdefault(row["refresh"], {"mark": 0.0, "events": 0.0})
        one["mark"] += float(row[MAIN])
        one["events"] += float(row["period_response_ms"])
    out["refresh_mark"] = [one["mark"] for one in out["refresh"].values()]
    out["refresh_events"] = [one["events"] for one in out["refresh"].values()]
    out["t_publish"] = [float(r["t_publish_ms"]) for r in refreshes if r["t_publish_ms"] != ""]
    out["ready_end"] = [float(r["ready_wall_ms"]) for r in refreshes]
    out["violations"] = sum(r["on_time"] != "True" for r in rows)
    out["mismatches"] = sum(r["xt_ok"] != "True" for r in rows)
    out["all"] = [float(row[MAIN]) for row in rows]
    out["expert"] = [float(row["expert_ms"]) for row in rows]
    out["expert_response"] = [float(row["expert_response_ms"]) for row in rows]
    out["largest"] = max(out["all"])
    return out


def p50(values):
    return quantile(values, 0.5)


def sum_of_blocks(w, blocks):
    return sum(p50(w["by_block"][b]["mark"]) for b in blocks)


def load(batch, grid, period):
    """The grid's cells, the four plans with what they predict, the windows that passed (by round) and, when the
    batch lies under the results/ that holds them, the single-execution windows of section 4."""
    root = batch.resolve().parents[1]
    cells = selector.read_grid(grid)
    blocks = selector.order_of(cells)
    plans = {name: selector.select(cells, blocks, selector.SCHEMES[name][1], 1.0) for name in SCHEMES}
    predicted = {name: {b: cells[b, plans[name][b]]["joint_done_ms"] for b in blocks} for name in SCHEMES}
    published = {name: cells[blocks[-1], plans[name][blocks[-1]]]["joint_done_ms"] if plans[name][blocks[-1]] == "serial"
                 else cells[blocks[-1], plans[name][blocks[-1]]]["vlm_done_ms"] for name in SCHEMES}
    rounds = {}
    for name in SCHEMES:
        for folder in sorted(batch.glob(f"plan-{name}-P{period:g}-r*")):
            if folder.is_dir() and ".attempt" not in folder.name and folder.with_name(folder.name + ".passed").exists():
                rounds.setdefault(int(folder.name.rsplit("r", 1)[1]), {})[name] = window(folder, period, blocks)
    windows = {name: [r[name] for n, r in sorted(rounds.items()) if name in r] for name in SCHEMES}
    refs = {}
    for side, path in REFERENCES.items():
        if (root / path / "summary_replay.json").exists():
            refs[side] = window(root / path, period, blocks)
    return {"cells": cells, "blocks": blocks, "plans": plans, "predicted": predicted, "published": published,
            "rounds": rounds, "windows": windows, "refs": refs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch", type=pathlib.Path)
    ap.add_argument("--grid", type=pathlib.Path, default=pathlib.Path("results/20261213-pair-grid/pair_grid.csv"))
    ap.add_argument("--period", type=float, default=180.0)
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()
    cells, blocks, plans, predicted, published, rounds, windows, refs = (
        load(args.batch, args.grid, args.period)[key] for key in
        ("cells", "blocks", "plans", "predicted", "published", "rounds", "windows", "refs"))
    if not any(windows.values()):
        raise SystemExit(f"no passed window plan-<scheme>-P{args.period:g}-r<n> in {args.batch}")
    out = [f"the plan batch {args.batch}: {sum(len(w) for w in windows.values())} windows — "
           + ", ".join(f"{name} {len(w)}" for name, w in windows.items()) + f"; P = {args.period:g} ms; k = 8, one sub-block a period;"
           " the order rotated every round",
           "measured: the main mark period_response_wall_ms (release -> the host's completion notice) unless a line says otherwise;"
           " quantiles p50 / p95 / p99 by linear interpolation; (lo–hi) is the range of the windows' own figures; predicted:"
           " the grid's cells the plan selects (results/20261213-pair-grid, margin 1 ms)"]

    # ---- 1. per sub-block, predicted and measured --------------------------------------------------------------
    out += ["", "1. 逐子块：预测 / 实测 p50（主标记，ms；各窗口 p50 的中位数，括号内为窗口间范围）",
            f"{'block':7s} " + " ".join(f"{name:>30s}" for name in SCHEMES)]
    for b in blocks:
        out.append(f"{b:7s} " + " ".join(
            (f"{predicted[name][b]:7.1f} / {spread([p50(w['by_block'][b]['mark']) for w in windows[name]]):>21s}" if windows[name] else f"{'—':>30s}")
            for name in SCHEMES))
    out.append(f"{'Σ':7s} " + " ".join(
        (f"{sum(predicted[name].values()):7.1f} / {spread([sum_of_blocks(w, blocks) for w in windows[name]]):>21s}" if windows[name] else f"{'—':>30s}")
        for name in SCHEMES))

    # ---- 2. the period and the Expert: p50 / p95 / p99 -----------------------------------------------------------
    out += ["", "2. 周期响应与 Expert 的 p50 / p95 / p99（ms；各窗口的周期合并后的分位数；括号内为各窗口自己的 p50 的范围）",
            f"{'方案':8s} {'周期数':>6s} {'周期响应 p50/p95/p99':>26s} {'p50 的范围':>24s} {'Expert 任务 p50/p95/p99':>26s} "
            f"{'Expert 响应 p50/p95/p99':>26s} {'违约':>10s}"]
    for name in SCHEMES:
        ws = windows[name]
        if not ws:
            out.append(f"{name:8s} — no window")
            continue
        out.append(f"{name:8s} {sum(len(w['all']) for w in ws):6d} {trio(p3([v for w in ws for v in w['all']])):>26s} "
                   f"{spread([p50(w['all']) for w in ws]):>24s} {trio(p3([v for w in ws for v in w['expert']])):>26s} "
                   f"{trio(p3([v for w in ws for v in w['expert_response']])):>26s} "
                   f"{sum(w['violations'] for w in ws):5d}/{sum(w['periods'] for w in ws):<4d}")
    for what, label in (("mark", "主标记"), ("expert", "Expert 任务")):
        out.append(f"   逐子块的{label} p50 / p95 / p99（ms，各窗口合并）:")
        out.append(f"   {'block':7s} " + " ".join(f"{name:>26s}" for name in SCHEMES))
        for b in blocks:
            out.append(f"   {b:7s} " + " ".join(
                (f"{trio(p3([v for w in windows[name] for v in w['by_block'][b][what]])):>26s}" if windows[name] else f"{'—':>26s}")
                for name in SCHEMES))

    # ---- 3. a refresh: what it adds up to, and when its KV is published ----------------------------------------
    out += ["", "3. 每次刷新的累计执行耗时与 KV 发布时间（ms；每次刷新一个样本 = 它 8 个周期的主标记之和；分位数各窗口合并，"
           "括号内为各窗口 p50 的范围）",
            "   Σ周期响应 = 主标记之和；Σ事件口径响应 = 各周期 period_response_ms 之和（唤醒迟滞 + GPU 事件测得的周期时长）；"
            "KV 发布 = r_release → t_publish（§7.2）；预测 = 7·P + 末子块所在格的完成（串行格取 joint，共跑格取 VLM 的完成），不含宿主看到事件的那一段时间",
            f"{'方案':8s} {'Σ周期响应 p50/p95/p99':>28s} {'p50 的范围':>24s} {'Σ事件口径响应 p50':>18s} "
            f"{'KV 发布 p50/p95/p99':>26s} {'p50 的范围':>22s} {'预测':>8s} {'周期末就绪 p50':>15s}"]
    for name in SCHEMES:
        ws = windows[name]
        if not ws:
            continue
        out.append(f"{name:8s} {trio(p3([v for w in ws for v in w['refresh_mark']])):>28s} {spread([p50(w['refresh_mark']) for w in ws]):>24s} "
                   f"{spread([p50(w['refresh_events']) for w in ws], 1):>18s} {trio(p3([v for w in ws for v in w['t_publish']])):>26s} "
                   f"{spread([p50(w['t_publish']) for w in ws]):>22s} {7 * args.period + published[name]:8.1f} "
                   f"{spread([p50(w['ready_end']) for w in ws]):>15s}")

    # ---- 4. the lookup and the quota switch ---------------------------------------------------------------------
    out += ["", "4. 查表与配额切换的开销",
            "   查表在宿主上，落在 r_j → launch 这一段（唤醒迟滞）里；配额切换没有专门的宿主或 GPU 操作：各侧的图在捕获时带着自己的掩码，"
            "换配额就是启动另一组图。",
            "   4a. 宿主：唤醒迟滞，与 VLM 侧启动（周期起点事件 → 第一个子块启动；串行周期没有这一项），按执行分，p50 / p95 / p99，ms"]
    out.append(f"   {'方案':8s} {'执行':7s} {'周期数':>6s} {'唤醒迟滞 p50/p95/p99':>28s} {'VLM 侧启动 p50/p95/p99':>28s}")
    for name in SCHEMES:
        for side in SIDES:
            wake = [v for w in windows[name] if side in w["side"] for v in w["side"][side]["wake"]]
            start = [v for w in windows[name] if side in w["side"] for v in w["side"][side]["vlm_start"]]
            if wake:
                out.append(f"   {name:8s} {side:7s} {len(wake):6d} {trio(p3(wake), 3):>28s} {(trio(p3(start), 3) if start else '—'):>28s}")
    if refs:
        out.append("   对照：同一条件下的单执行窗口（整轮刷新一种执行）— 串行模式与 fixed 2/6 来自 results/20261213-m3-conditions，fixed 1/7 来自 results/20261213-m3-quota")
        out.append(f"   {'窗口':26s} {'执行':7s} {'周期数':>6s} {'唤醒迟滞 p50/p95/p99':>28s} {'VLM 侧启动 p50/p95/p99':>28s}")
        for side, w in refs.items():
            wake = [v for one in w["side"].values() for v in one["wake"]]
            start = [v for one in w["side"].values() for v in one["vlm_start"]]
            out.append(f"   {w['name']:26s} {side:7s} {len(wake):6d} {trio(p3(wake), 3):>28s} {(trio(p3(start), 3) if start else '—'):>28s}")
    cost = args.batch / "lookup_cost.txt"
    out.append("   4b. 微基准（lookup_cost.py，在板上、不锁频、无 GPU：真实的 SelectReplay.period 套在空操作的本体上，一段周期里查表与切换的宿主时间）:")
    out += ["      " + line.strip() for line in cost.read_text().splitlines()] if cost.exists() else ["      (未运行)"]
    out += ["   4c. 周期级：混合窗口里一个子块的 p50 减去单执行窗口里同一子块的 p50（ms；各混合窗口的中位数，括号内为范围）:"
            "周期时长 = period_response_ms − wake_late_ms（GPU 事件，不含唤醒迟滞），Expert 任务，VLM 自身，主标记",
            "       SEL-2 的 2 层块（1/7）对 fixed 1/7 窗口、其余（2/6）对 F；SEL-1 的串行块对 S、共跑块对 F；F 的各块对 fixed 2/6 窗口；S 的各块对串行模式窗口；"
            "「VLM 自身」是周期里 vlm_ms 的 p50 之差（串行周期：Expert 之后那一段）；主标记带着唤醒迟滞"]
    late_refs = [f"{refs[side]['name']}（{refs[side]['violations']} of {refs[side]['periods']} 个周期迟到）" for side in refs if refs[side]["violations"]]
    if late_refs:
        out.append("       注意：对照窗口 " + "、".join(late_refs) + "的主标记带着相邻周期的超时 — 那些行按前三列（GPU 事件）读，主标记一列不宜直接相减")
    out.append(f"   {'方案':8s} {'子块（对照）':24s} {'执行':7s} {'周期时长：混合 − 单执行':>22s} {'Expert：混合 − 单执行':>22s} "
               f"{'VLM 自身：混合 − 单执行':>22s} {'主标记：混合 − 单执行':>22s}")
    two_layer = [b for b in blocks if selector.kind_of(b, [3, 2] * 4) == "2层块"]
    others = [b for b in blocks if b not in two_layer]
    pairs = [("SEL-2", two_layer, None), ("SEL-2", others, "F"), ("SEL-1", list(two_layer), "S"),
             ("SEL-1", others, "F"), ("F", list(blocks), None), ("S", list(blocks), None)]
    for name, group, against in pairs:
        side = "serial" if plans[name][group[0]] == "serial" else f"{selector.quota_of(plans[name][group[0]])}/{8 - selector.quota_of(plans[name][group[0]])}"
        if not windows[name] or (against and not windows[against]) or (not against and side not in refs):
            continue
        base = windows[against] if against else [refs[side]]
        label = f"对 {against}" if against else "对单执行窗口"
        for b in group:
            single = statistics.median([p50(w["by_block"][b]["mark"]) for w in base])
            single_e = statistics.median([p50(w["by_block"][b]["expert"]) for w in base])
            single_v = statistics.median([p50(w["by_block"][b]["vlm"]) for w in base])
            single_c = statistics.median([p50(w["by_block"][b]["cycle"]) for w in base])
            out.append(f"   {name:8s} {b + '（' + label + '）':24s} {side:7s} "
                       f"{spread([p50(w['by_block'][b]['cycle']) - single_c for w in windows[name]]):>22s} "
                       f"{spread([p50(w['by_block'][b]['expert']) - single_e for w in windows[name]]):>22s} "
                       f"{spread([p50(w['by_block'][b]['vlm']) - single_v for w in windows[name]]):>22s} "
                       f"{spread([p50(w['by_block'][b]['mark']) - single for w in windows[name]]):>22s}")

    # ---- 5. the three comparisons, paired by round --------------------------------------------------------------
    def figure(w, what):
        if what == "Σ子块 p50":
            return sum_of_blocks(w, blocks)
        if what == "每次刷新累计 p50":
            return p50(w["refresh_mark"])
        if what == "周期末就绪 p50":
            return p50(w["ready_end"])
        return p50(w["t_publish"]) if w["t_publish"] else float("nan")

    out += ["", "5. 三轮配对比较与窗口间范围（ms；每轮 = 同一轮里先后跑的两个窗口之差；中位数与三轮的范围；预测 = 网格各格之和的差）"]
    for a, b in selector.COMPARISONS:
        if not windows[a] or not windows[b]:
            continue
        both = [(n, r) for n, r in sorted(rounds.items()) if a in r and b in r]
        out.append(f"   {a} − {b}（{a} {len(windows[a])} 窗口，{b} {len(windows[b])} 窗口，配对 {len(both)} 轮）: "
                   f"预测（Σ子块）{sum(predicted[a].values()) - sum(predicted[b].values()):+.1f}")
        for what in ("Σ子块 p50", "每次刷新累计 p50", "KV 发布 p50", "周期末就绪 p50"):
            per = [(n, figure(r[a], what) - figure(r[b], what)) for n, r in both]
            per = [(n, v) for n, v in per if v == v]
            if per:
                values = [v for _, v in per]
                out.append(f"      {what:14s} " + "   ".join(f"第{n}轮 {v:+7.1f}" for n, v in per)
                           + f"   中位数 {statistics.median(values):+7.1f}   范围 {min(values):+.1f}…{max(values):+.1f}")
        out.append(f"      {'违约':14s} {a} {sum(w['violations'] for w in windows[a])}，{b} {sum(w['violations'] for w in windows[b])}"
                   f"（各 {sum(w['periods'] for w in windows[a])} 个周期）")

    # ---- 6. every window ------------------------------------------------------------------------------------------
    out += ["", "6. 各窗口：违约，Σ子块 p50，最大周期，各执行的 Expert 任务 p50，读者校验错配",
            f"   {'window':22s} {'违约':>6s} {'Σ子块 p50':>10s} {'最大周期':>9s} " + " ".join(f"{'Expert ' + s:>13s}" for s in SIDES) + f" {'错配':>5s}"]
    for name in SCHEMES:
        for w in windows[name]:
            experts = " ".join((f"{p50(w['side'][s]['expert']):13.2f}" if s in w["side"] else f"{'—':>13s}") for s in SIDES)
            out.append(f"   {w['name']:22s} {w['violations']:6d} {sum_of_blocks(w, blocks):10.1f} {w['largest']:9.2f} {experts} {w['mismatches']:5d}")

    text = "\n".join(out) + "\n"
    print(text, end="")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "select_table.txt").write_text(text)


if __name__ == "__main__":
    main()
