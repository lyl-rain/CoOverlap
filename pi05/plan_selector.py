#!/usr/bin/env python3
"""The offline plan selector — the user's M3 step 5 (2026-12-13). From the measured pairing grid it takes, for each
VLM sub-block of a refresh, one execution — serial, or a co-run beside the Expert job under a partition of q TPCs
for the VLM — and writes the plan files pi05/replay_run.py runs (--co-run select --select-plan).

The schemes (the user's four, each a set of candidates every sub-block may take):
  S       串行        serial for every sub-block
  F       固定分区    the co-run at VLM 2 / Expert 6 TPCs for every sub-block
  SEL-1   选择性执行  per sub-block, the better of serial and the co-run at 2/6
  SEL-2   选择性配额  per sub-block, the best of serial and the co-run at 1..7 TPCs
"Better" is the pairing grid's net gain of a cell — the serial joint's median less the cell's, the same sub-block,
the same window (results/20261213-pair-grid/pair_grid.csv). Where serial is a candidate it is the incumbent: a
co-run replaces it only when its gain exceeds --margin-ms, so a cell within the jitter of the measurements (p99 less
median is 0.4-1.3 ms in this grid) does not turn on a partition. Where it is not (F), the co-run of the largest gain
is taken whatever it is. Of two co-runs with the same gain the one with the smaller VLM quota. F against S, SEL-1
against F and SEL-2 against F are the three comparisons the step names.

What it predicts, and what it does not. A cell is one sub-block beside one Expert job; with k = 8 and one sub-block
a period (the M3 set) a refresh is eight such pairings in a row, so a plan's predicted response is the sum of its
cells' joint medians and its tightest period the largest of them. The replay adds what a pairing has not — the
wake-up after the release and the synchronize's return, 0.5-0.9 ms a period in the M3 controls of 2026-12-13 — so
the absolute figure is not the replay's; the differences between the schemes are what a replay is to confirm, and
--windows prints measured windows beside the prediction. The reading of any of it is the student's.

Usage:
    plan_selector.py --grid results/20261213-pair-grid/pair_grid.csv [--schemes S,F,SEL-1,SEL-2] [--margin-ms 1.0]
                     [--period-ms 180] [--block-layers 3,2,3,2,3,2,3] [--out-dir DIR]
                     [--windows S=<window folder> ...]        (measured figures beside the predicted ones)
--out-dir writes plan_<scheme>.csv, the files the replay tool takes, and selector.txt, what is printed.
"""
import argparse
import csv
import json
import pathlib
import statistics
import unicodedata

MAIN_MARK = "period_response_wall_ms"
QUOTAS = [1, 2, 3, 4, 5, 6, 7]
MARGINS = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]   # what the margin's influence on the choice is shown at
SCHEMES = {
    "S": ("S  串行", ["serial"]),
    "F": ("F  固定分区", ["co-run:2"]),
    "SEL-1": ("SEL-1 选择性执行", ["serial", "co-run:2"]),
    "SEL-2": ("SEL-2 选择性配额", ["serial"] + [f"co-run:{q}" for q in QUOTAS]),
}
COMPARISONS = [("F", "S"), ("SEL-1", "F"), ("SEL-2", "F")]


def wide(text):
    """A text's columns in a terminal: East Asian wide characters take two."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def pad(text, width, right=False):
    """A table cell: `text` in `width` columns, the padding on the right (or the left, right-aligned)."""
    fill = " " * max(0, width - wide(text))
    return fill + text if right else text + fill


def quota_of(entry):
    """The VLM's TPCs of a co-run entry; None for serial."""
    return int(entry.split(":")[1]) if entry.startswith("co-run:") else None


def label(entry, tpcs=8):
    """An entry as the tables write it: serial, or the VLM's TPCs / the Expert's."""
    q = quota_of(entry)
    return "serial" if q is None else f"{q}/{tpcs - q}"


def read_grid(path):
    """The pairing grid's table -> {(block, entry): cell}. entry is "serial" or "co-run:q"; a cell is its row with
    the figures as floats. dual and the cells not measured are left out: neither is a candidate."""
    cells = {}
    for row in csv.DictReader(open(path)):
        if row["mode"] == "dual" or row["n"] in ("", "0"):
            continue
        entry = "serial" if row["mode"] == "serial" else f"co-run:{row['vlm_tpcs']}"
        cells[row["block_id"], entry] = {key: value if key in ("block_id", "mode", "expert_tpcs", "window") else float(value)
                                         for key, value in row.items()}
    return cells


def kind_of(block, block_layers):
    """SigLIP, or a PaliGemma block by its layers (3层块, 2层块)."""
    return "SigLIP" if block == "siglip" else f"{block_layers[int(block[2:])]}层块"


def order_of(cells):
    """The sub-blocks the grid holds, in chain order (SigLIP, then pg0, pg1, ...)."""
    return sorted({block for block, _ in cells}, key=lambda b: (b != "siglip", int(b[2:]) if b.startswith("pg") else 0))


def gain_of(cells, block, entry):
    """A cell's net gain: the serial joint's median less the cell's."""
    return cells[block, "serial"]["joint_done_ms"] - cells[block, entry]["joint_done_ms"]


def select(cells, blocks, candidates, margin):
    """{block: entry} for every sub-block under one scheme. Only candidates the grid measured are candidates; a
    sub-block left with none is an error, not a silent serial."""
    plan = {}
    for block in blocks:
        known = [entry for entry in candidates if (block, entry) in cells]
        if not known:
            raise SystemExit(f"{block}: none of the scheme's candidates {candidates} is measured in the grid")
        co_runs = sorted((entry for entry in known if quota_of(entry) is not None),
                         key=lambda entry: (-gain_of(cells, block, entry), quota_of(entry)))
        if "serial" in known:
            plan[block] = co_runs[0] if co_runs and gain_of(cells, block, co_runs[0]) > margin else "serial"
        else:
            plan[block] = co_runs[0]
    return plan


def figures(plan, cells):
    """A plan's rows: per sub-block its cell's joint median and p99 and the gain against serial; then the totals —
    the sum of the joint medians, the largest, and the sum of the gains."""
    rows = []
    for block, entry in plan.items():
        cell = cells[block, entry]
        rows.append({"block": block, "entry": entry, "joint_ms": cell["joint_done_ms"],
                     "p99_ms": cell["joint_done_ms_p99"], "gain_ms": gain_of(cells, block, entry)})
    return {"rows": rows, "sum_ms": sum(r["joint_ms"] for r in rows), "max_ms": max(r["joint_ms"] for r in rows),
            "gain_ms": sum(r["gain_ms"] for r in rows)}


def plan_text(name, plan, margin, source):
    """The plan file the replay tool takes: a comment header, the column line, then block, execution, vlm_tpcs,
    expert_tpcs — one row per sub-block, in chain order. The header carries what the plan was selected on."""
    lines = [f"# plan_selector.py: {name}; margin {margin:g} ms; from {source}",
             "# execution serial: the Expert job on all TPCs, then the sub-block on all TPCs;"
             " co-run: the sub-block on vlm_tpcs (the lowest), the Expert job on expert_tpcs (the rest)",
             "block,execution,vlm_tpcs,expert_tpcs"]
    for block, entry in plan.items():
        q = quota_of(entry)
        lines.append(f"{block},{'serial' if q is None else 'co-run'},8,8" if q is None
                     else f"{block},co-run,{q},{8 - q}")
    return "\n".join(lines) + "\n"


def measured(folder, period_ms, blocks):
    """A replay window's figures: per sub-block the main mark's median and p99 (the periods of one sub-block) and
    the Expert job's median, the violations, and the two ready readings (§7.2's t_publish; the period's end)."""
    summary = json.load(open(pathlib.Path(folder) / "summary_replay.json"))
    run = summary["runs"][f"P={period_ms:g}"]
    by_block = run["by_block"]
    life = run.get("lifecycle") or {}
    return {"folder": str(folder), "periods": run["periods"], "violations": run["period_violations"],
            "block": {b: {"median": by_block[b][MAIN_MARK]["median"], "p99": by_block[b][MAIN_MARK]["p99"],
                          "expert": by_block[b]["expert_ms"]["median"]} for b in blocks if b in by_block},
            "ready_72": life.get("refresh_t_publish_ms", {}).get("median"), "ready_end": run["ready_wall_ms"]["median"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", type=pathlib.Path, required=True, help="pair_grid.csv of the pairing grid")
    ap.add_argument("--schemes", default=",".join(SCHEMES), help="the schemes to select, by name")
    ap.add_argument("--margin-ms", type=float, default=1.0,
                    help="a co-run replaces serial only when its net gain exceeds this (my default, 1.0: about the"
                         " cells' p99-median spread in this grid; the user's to set)")
    ap.add_argument("--period-ms", type=float, default=180.0, help="the budget P the slack is read against")
    ap.add_argument("--block-layers", default="3,2,3,2,3,2,3", help="the split the grid's sub-blocks come from")
    ap.add_argument("--out-dir", type=pathlib.Path, help="write plan_<scheme>.csv and selector.txt here")
    ap.add_argument("--windows", action="append", default=[], metavar="NAME=FOLDER",
                    help="a measured window of that scheme: its figures beside the prediction (several allowed)")
    args = ap.parse_args()

    names = [s for s in args.schemes.split(",") if s]
    unknown = [s for s in names if s not in SCHEMES]
    if unknown:
        raise SystemExit(f"scheme(s) {unknown}: one of {', '.join(SCHEMES)}")
    layers = [int(x) for x in args.block_layers.split(",")]
    cells = read_grid(args.grid)
    blocks = order_of(cells)
    plans = {name: select(cells, blocks, SCHEMES[name][1], args.margin_ms) for name in names}
    stats = {name: figures(plan, cells) for name, plan in plans.items()}
    windows = {}
    for item in args.windows:
        name, _, folder = item.partition("=")
        if name not in plans or not folder:
            raise SystemExit(f"--windows {item}: NAME is one of the selected schemes {names}, then '=FOLDER'")
        windows.setdefault(name, []).append(measured(folder, args.period_ms, blocks))   # several windows of one scheme: a line each
    kinds = sorted({kind_of(b, layers) for b in blocks if b != "siglip"}, reverse=True)

    out = [f"plan_selector — the pairing grid {args.grid} ({len(cells)} cells); margin {args.margin_ms:g} ms;"
           f" P = {args.period_ms:g} ms; one sub-block a period",
           "net gain against serial, ms of the joint completion's median (the same sub-block, the same window):"
           " a co-run is taken where its gain is the largest of the scheme's candidates and above the margin",
           "", "1. 每个子块的各格：相对串行的净收益（q = VLM 的 TPC 数，Expert 用其余的）",
           f"{'block':7s} {'kind':7s} " + " ".join(f"{'q' + str(q):>8s}" for q in QUOTAS) + "  " + pad("serial", 8, True) + " " + pad("p99", 6, True)]
    for block in blocks:
        gains = [gain_of(cells, block, f"co-run:{q}") if (block, f"co-run:{q}") in cells else None for q in QUOTAS]
        serial = cells[block, "serial"]
        out.append(f"{block:7s} {pad(kind_of(block, layers), 9)} "
                   + " ".join(f"{'—' if g is None else f'{g:+8.2f}'}" for g in gains)
                   + f"  {serial['joint_done_ms']:8.2f} {serial['joint_done_ms_p99']:6.2f}")

    out += ["", "2. 各方案为每个子块选到的执行（执行 该格 joint 中位数 ms）",
            f"{'block':7s} {pad('kind', 9)} " + " ".join(pad(name, 15, True) for name in names)]
    for block in blocks:
        out.append(f"{block:7s} {pad(kind_of(block, layers), 9)} "
                   + " ".join(f"{label(plans[name][block]) + ' ' + format(cells[block, plans[name][block]]['joint_done_ms'], '.1f'):>15s}"
                              for name in names))

    out += ["", "3. 按方案汇总（预测 = 所选各格 joint 中位数之和；余量 = P − 其中最大的一格）",
            pad("方案", 20) + pad("SigLIP", 7, True) + " " + " ".join(pad(k, 7, True) for k in kinds)
            + pad("Σ响应 预测", 10, True) + pad("相对 S", 8, True) + pad("最大周期", 8, True) + pad("余量", 6, True)]
    base = stats["S"]["sum_ms"] if "S" in stats else stats[names[0]]["sum_ms"]
    for name in names:
        one, per_kind = stats[name], {}
        for block, entry in plans[name].items():
            per_kind.setdefault(kind_of(block, layers), []).append(label(entry))
        cell = {kind: ("/".join(dict.fromkeys(v)) if len(set(v)) > 1 else v[0]) for kind, v in per_kind.items()}
        out.append(pad(SCHEMES[name][0], 20) + pad(cell.get('SigLIP', '—'), 7, True)
                   + " ".join(pad(cell.get(kind, '—'), 7, True) for kind in kinds)
                   + f" {one['sum_ms']:10.1f} {one['sum_ms'] - base:+8.1f} {one['max_ms']:8.1f} {args.period_ms - one['max_ms']:6.1f}")
    out += ["对比，预测的 Σ响应之差（ms）: "
            + "；".join(f"{a} − {b} {stats[a]['sum_ms'] - stats[b]['sum_ms']:+.1f}" for a, b in COMPARISONS
                       if a in stats and b in stats)]

    sensitive = [name for name in names if len(SCHEMES[name][1]) > 1]
    if sensitive:
        out += ["", "4. 余量阈值的影响（各阈值下选到的执行；S 与 F 不随它变）",
                pad("方案", 20) + f" {'block':7s} " + " ".join(pad(f"{m:g}", 7, True) for m in MARGINS)]
        for name in sensitive:
            at = {margin: select(cells, blocks, SCHEMES[name][1], margin) for margin in MARGINS}
            for block in blocks:
                out.append(pad(SCHEMES[name][0], 20) + f" {block:7s} " + " ".join(pad(label(at[m][block]), 7, True) for m in MARGINS))

    if windows:
        out += ["", f"5. 实测窗口对预测（实测 = 主标记 {MAIN_MARK} 的逐子块中位数；一个方案给了几个窗口就各占一行，"
                "方案之间的差与逐子块的差取各窗口的中位数）",
                f"{'方案':8s} {'窗口':34s} " + pad("预测Σ", 8, True) + pad("实测Σ", 8, True) + pad("差", 7, True)
                + pad("预测最大", 10, True) + pad("实测最大", 10, True) + pad("违约", 6, True) + pad("周期数", 8, True)
                + pad("§7.2就绪", 10, True) + pad("周期末就绪", 12, True)]
        whole = [name for name in windows if all(all(block in w["block"] for block in blocks) for w in windows[name])]
        for name, ws in windows.items():
            if name not in whole:
                out.append(f"{name:8s} — a window's periods do not name every sub-block of the grid")
                continue
            one = stats[name]
            for w in ws:
                name_of = pathlib.Path(w["folder"]).name
                total = sum(w["block"][b]["median"] for b in blocks)
                largest = max(w["block"][b]["median"] for b in blocks)
                ready = lambda v: "—" if v is None else f"{v:.2f}"   # noqa: E731
                out.append(f"{name:8s} {name_of:34s} {one['sum_ms']:8.1f} {total:8.1f} {total - one['sum_ms']:+7.1f} "
                           f"{one['max_ms']:10.1f} {largest:10.1f} {w['violations']:6d} {w['periods']:8d} "
                           f"{ready(w['ready_72']):>10s} {ready(w['ready_end']):>12s}")
        totals = {name: statistics.median(sum(w["block"][blk]["median"] for blk in blocks) for w in windows[name]) for name in whole}
        if len(whole) > 1:
            out += ["对比，Σ响应之差（ms）: 预测 "
                    + "；".join(f"{a} − {b} {stats[a]['sum_ms'] - stats[b]['sum_ms']:+.1f}" for a, b in COMPARISONS
                               if a in whole and b in whole)]
            out.append("                       实测 " + "；".join(f"{a} − {b} {totals[a] - totals[b]:+.1f}"
                                                        for a, b in COMPARISONS if a in whole and b in whole))
        out += ["逐子块，实测 − 预测（ms；回放比配对多出唤醒与完成通知）:"]
        for name in whole:
            out.append(f"  {name:8s} " + "  ".join(
                f"{blk} {statistics.median(w['block'][blk]['median'] for w in windows[name]) - cells[blk, plans[name][blk]]['joint_done_ms']:+.2f}"
                for blk in blocks))

    text = "\n".join(out) + "\n"
    print(text, end="")
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, plan in plans.items():
            (args.out_dir / f"plan_{name}.csv").write_text(
                plan_text(SCHEMES[name][0], plan, args.margin_ms, args.grid))
        (args.out_dir / "selector.txt").write_text(text)
        print(f"wrote {args.out_dir}: " + ", ".join(f"plan_{name}.csv" for name in plans) + ", selector.txt")


if __name__ == "__main__":
    main()
