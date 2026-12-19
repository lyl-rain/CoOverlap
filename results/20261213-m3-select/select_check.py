#!/usr/bin/env python3
"""What a window of the plan batch (results/20261213-m3-select) computed, checked from its own files. Two readings:

  the fixed conditions   m3.py check, the plan's three rows among them (the plan the tool recorded against the file
                         the batch names, every period as its sub-block's entry, the witness of each quota)
  the grid it was        per sub-block, the Expert job's time in the window beside what the pairing grid measured
  selected on            for its plan entry — serial 137.8 ms, VLM 2 TPCs 160.6-161.0, VLM 1 TPC 152.3-155.2
                         (2026-12-13) — so a period that ran another way than its entry says shows here; the main
                         mark beside the cell's joint completion (the wake-up and the notice after the last event
                         come on top: 0.5-0.9 ms in the M3 controls); no period far above its entry's Expert time,
                         which is what another job on the board looks like.

Prints the scheme's figures — the sum of the per-sub-block medians, the tightest period, the violations, the two
ready readings — and exits 1 when something is not as the batch measures. What the figures say is the student's.

Usage: select_check.py <run folder> <plan file> <pair_grid.csv> [--period 180] [--untimed] [--m3 PATH]
                                                                        (a smoke runs unlocked: times shown, not judged;
                                                                         --m3: the m3.py to read with — a batch's frozen copy)
"""
import argparse
import csv
import importlib.util
import json
import pathlib
import sys

def m3_from(argv):
    """The m3.py to read the window with: --m3 on the command line, else the tree's (two folders above this script's
    batch folder); a batch names its frozen copy."""
    path = pathlib.Path(argv[argv.index("--m3") + 1]) if "--m3" in argv else pathlib.Path(__file__).resolve().parents[2] / "pi05" / "m3.py"
    spec = importlib.util.spec_from_file_location("m3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


m3, M3_PATH = m3_from(sys.argv)

EXPERT_TOLERANCE = 0.05     # a sub-block's Expert job, median, against its plan entry's cell
NOTICE_RANGE = (-1.0, 6.0)  # the main mark less the cell's joint, ms: the wake-up and the notice, not another way of running
OUTLIER = 1.08              # no period's Expert job above this multiple of its entry's cell in a clean window

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("folder", type=pathlib.Path)
parser.add_argument("plan", type=pathlib.Path)
parser.add_argument("grid", type=pathlib.Path)
parser.add_argument("--period", type=float, default=m3.PERIOD)
parser.add_argument("--untimed", action="store_true")
parser.add_argument("--m3", type=pathlib.Path, default=M3_PATH, help="the m3.py to read the window with")
args = parser.parse_args()

rows, failed = m3.check(args.folder, "select", args.period, untimed=args.untimed, plan=args.plan)
print(m3.render(rows, failed, args.folder, "select", args.period, plan=args.plan))
problems = []

cells = {}
for row in csv.DictReader(open(args.grid)):
    if row["mode"] == "dual":
        continue
    cells[row["block_id"], "serial" if row["mode"] == "serial" else f"co-run:{row['vlm_tpcs']}"] = row

plan = {e["block"]: e for e in m3.plan_of(args.plan)}
summary = json.load(open(args.folder / "summary_replay.json"))
run = summary["runs"][f"P={args.period:g}"]
life = run.get("lifecycle") or {}
print(f"against the grid {args.grid.name}, per sub-block (median ms):")
total, largest = 0.0, 0.0
for block, entry in plan.items():
    one = run["by_block"][block]
    cell = cells[block, "serial" if entry["execution"] == "serial" else f"co-run:{entry['vlm_tpcs']}"]
    expert, mark = one["expert_ms"]["median"], one["period_response_wall_ms"]["median"]
    top = one["expert_ms"]["max"]
    total, largest = total + mark, max(largest, mark)
    name = "serial" if entry["execution"] == "serial" else f"co-run {entry['vlm_tpcs']}/{entry['expert_tpcs']}"
    print(f"  {block:7s} {name:11s} Expert {expert:6.1f} (grid {float(cell['expert_done_ms']):6.1f}, max {top:6.1f}); "
          f"main mark {mark:6.2f} (grid joint {float(cell['joint_done_ms']):6.2f}, {mark - float(cell['joint_done_ms']):+.2f}); "
          f"violations {one['violations']}")
    if args.untimed:
        continue
    if abs(expert / float(cell["expert_done_ms"]) - 1) > EXPERT_TOLERANCE:
        problems.append(f"{block}: the Expert job took {expert:.1f} ms, the grid has {float(cell['expert_done_ms']):.1f} "
                        f"for its plan entry {name}: not the way this window's periods were to run")
    if not NOTICE_RANGE[0] <= mark - float(cell["joint_done_ms"]) <= NOTICE_RANGE[1]:
        problems.append(f"{block}: the main mark {mark:.2f} is {mark - float(cell['joint_done_ms']):+.2f} from the grid's joint "
                        f"{float(cell['joint_done_ms']):.2f}: outside {NOTICE_RANGE}")
    if top > OUTLIER * float(cell["expert_done_ms"]):
        problems.append(f"{block}: a period with the Expert job at {top:.1f} ms, above {OUTLIER} x its entry's "
                        f"{float(cell['expert_done_ms']):.1f}: another job's load in the window")
warm = (run.get("warm_up") or {}).get("by_execution") or {}
print(f"the scheme's figures: the per-sub-block medians of the main mark add up to {total:.1f} ms; the largest is "
      f"{largest:.2f} (slack {args.period - largest:.2f}); violations {run['period_violations']} of {run['periods']}; "
      f"§7.2 ready median {(life.get('refresh_t_publish_ms') or {}).get('median', float('nan')):.2f}, the period's end "
      f"{run['ready_wall_ms']['median']:.2f} ms; the warm-up's Expert job by execution: "
      + ", ".join(f"{k} {v['median']:.1f}" for k, v in warm.items()))
if problems:
    print("  SELECT CHECK FAILED: " + "; ".join(problems))
    sys.exit(1)
print(f"  select check passed: {len(plan)} sub-blocks as their plan entries, the window within {EXPERT_TOLERANCE:.0%} of "
      f"the grid's Expert times")
