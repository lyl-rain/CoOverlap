#!/usr/bin/env python3
"""One sweep window's check (the budget sweep, results/20261214-budget-sweep): what must hold for the window to
enter the batch's tables, and what its backlog did — printed, not judged, because at a budget under a scheme's own
cost the periods queue and that queuing is what the window measures.

Gates (exit 1 when one fails):
  per sub-block, the GPU events' cycle (period_response_ms − wake_late_ms, median) within −1…+6 ms of the plan
    entry's joint median in the pairing grid — the GPU work a period does must be its cell's, whatever the budget
    queues on top of it; the wall main mark is NOT gated (at a tight budget it carries the backlog by design);
  per sub-block, the Expert job (GPU events, median) within ±5 % of the cell's expert_done_ms;
  no counted period's Expert job above 1.08× its own sub-block's median.
Reported, never a gate: violations of P and the longest run of consecutive ones; the backlog (wake_late_ms: the
max, the end = the median of the last 8 counted periods, the slope = least squares over the counted periods, ms a
period) with the deficit the scheme's refresh at 180 ms predicts (its per-refresh sum / 8 − P, from the plan
batch's windows); t_publish (p50 / p95 / p99 and its slope per refresh); busy_ms p50; the same quantiles of the
wall main mark, for the record.

Usage: sweep_check.py <window folder> <plan file> <pair_grid.csv> [--m3 PATH]
"""
import argparse
import csv
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))


def plan_of(path):
    return {row.split(",")[0]: (row.split(",")[1], int(row.split(",")[2]), int(row.split(",")[3]))
            for row in pathlib.Path(path).read_text().splitlines() if row and not row.startswith(("#", "block"))}


def cells_of(grid):
    cells = {}
    for row in csv.DictReader(open(grid)):
        if row["mode"] == "dual":
            continue
        entry = "serial" if row["mode"] == "serial" else f"co-run:{row['vlm_tpcs']}"
        cells[row["block_id"], entry] = {k: v if k in ("block_id", "mode", "expert_tpcs", "window") else float(v)
                                         for k, v in row.items()}
    return cells


def entry_name(entry):
    return "serial" if entry[0] == "serial" else f"co-run:{entry[1]}"


def quantile(values, q):
    s = sorted(values)
    pos = q * (len(s) - 1)
    low = int(pos)
    return s[low] + (s[min(low + 1, len(s) - 1)] - s[low]) * (pos - low)


def slope(values):
    """least squares of the values against their index, per step."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx, my = (n - 1) / 2, statistics.fmean(values)
    return sum((x - mx) * (y - my) for x, y in zip(xs, values)) / sum((x - mx) ** 2 for x in xs)


def longest_run(flags):
    best = run = 0
    for one in flags:
        run = run + 1 if one else 0
        best = max(best, run)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("plan", type=pathlib.Path)
    ap.add_argument("grid", type=pathlib.Path)
    ap.add_argument("--m3", type=pathlib.Path, help="pi05/m3.py, whose plan reader is checked against this file's")
    args = ap.parse_args()
    plan = plan_of(args.plan)
    if args.m3:
        ns = {}
        exec(compile(pathlib.Path(args.m3).read_text(), str(args.m3), "exec"), ns)
        theirs = ns["plan_of"](args.plan)
        if theirs != [dict(block=b, execution=e[0], vlm_tpcs=e[1], expert_tpcs=e[2]) for b, e in plan.items()]:
            raise SystemExit(f"sweep_check: this file's reading of {args.plan} differs from m3.py's: {theirs}")
    cells = cells_of(args.grid)
    summary = json.load(open(args.folder / "summary_replay.json"))
    period = float(list(summary["runs"])[0].replace("P=", ""))
    rows = list(csv.DictReader(open(args.folder / f"periods_P{period:g}.csv")))
    refreshes = list(csv.DictReader(open(args.folder / f"refreshes_P{period:g}.csv")))
    blocks = [row["block"] for row in rows]
    seen = []
    for b in blocks:
        if b not in seen:
            seen.append(b)
    if seen != [e for e in plan if e in seen] or not set(seen) <= set(plan):
        raise SystemExit(f"sweep_check: the window's sub-blocks {seen} are not the plan's {list(plan)}")

    print(f"against the grid {args.grid}, per sub-block (the GPU events' cycle = period_response_ms − wake_late_ms, median ms):")
    failed = []
    for b in seen:
        one = [r for r in rows if r["block"] == b]
        entry = plan[b]
        cell = cells[b, entry_name(entry)]
        cycle = statistics.median(float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in one)
        expert = statistics.median(float(r["expert_ms"]) for r in one)
        worst = max(float(r["expert_ms"]) for r in one)
        line = (f"  {b:7s} {'/'.join(map(str, entry[1:])):>7s} n {len(one):4d}  cycle {cycle:7.2f} (cell {cell['joint_done_ms']:.2f}, "
                f"{cycle - cell['joint_done_ms']:+.2f})  Expert {expert:7.2f} (cell {cell['expert_done_ms']:.2f}, "
                f"{(expert - cell['expert_done_ms']) / cell['expert_done_ms'] * 100:+.2f} %, max {worst:.2f} = {worst / expert:.3f}×)")
        bad = []
        if not -1.0 <= cycle - cell["joint_done_ms"] <= 6.0:
            bad.append(f"cycle off the cell by {cycle - cell['joint_done_ms']:+.2f} ms")
        if abs(expert - cell["expert_done_ms"]) > 0.05 * cell["expert_done_ms"]:
            bad.append(f"Expert off the cell by {(expert - cell['expert_done_ms']) / cell['expert_done_ms'] * 100:+.2f} %")
        if worst > 1.08 * expert:
            bad.append(f"a period's Expert at {worst / expert:.3f}× the median")
        print(line + ("  FAIL: " + "; ".join(bad) if bad else ""))
        failed += [f"{b}: {message}" for message in bad]

    wall = [float(r["period_response_wall_ms"]) for r in rows]
    late = [float(r["wake_late_ms"]) for r in rows]
    viol = [r["period_response_wall_ms"] != "" and float(r["period_response_wall_ms"]) > period for r in rows]
    publish = sorted(float(r["t_publish_ms"]) for r in refreshes if r.get("t_publish_ms") not in ("", None))
    busy = [float(r["busy_ms"]) for r in refreshes if r.get("busy_ms") not in ("", None)]
    print("the window's own reading:")
    print(f"  P = {period:g} ms, {len(rows)} counted periods, {len(refreshes)} refreshes; the wall main mark "
          f"p50 {quantile(wall, .5):.2f} / p95 {quantile(wall, .95):.2f} / p99 {quantile(wall, .99):.2f} ms")
    print(f"  violations of P: {sum(viol)} of {len(rows)} ({sum(viol) / len(rows) * 100:.2f} %); the longest run of consecutive "
          f"violations {longest_run(viol)}")
    print(f"  the backlog, wake_late_ms: max {max(late):.2f}, end (median of the last 8) "
          f"{quantile(late[-8:], .5):.2f}, slope {slope(late) * 1000:+.0f} ns a period (p50 {quantile(late, .5):.2f}, "
          f"p99 {quantile(late, .99):.2f})")
    if publish:
        print(f"  KV published, release → t_publish: p50 {quantile(publish, .5):.2f} / p95 {quantile(publish, .95):.2f} / "
              f"p99 {quantile(publish, .99):.2f} ms, slope {slope(publish):+.2f} ms a refresh"
              + (f"; busy_ms p50 {quantile(busy, .5):.1f}" if busy else ""))
    if failed:
        print(f"select check FAILED: {len(failed)}")
        for one in failed:
            print(f"  {one}")
        sys.exit(1)
    print("select check passed: the GPU work a period does is its plan entry's cell, at this budget too")


if __name__ == "__main__":
    main()
