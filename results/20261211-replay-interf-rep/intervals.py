#!/usr/bin/env python3
"""The deliverable of the repeats batch (results/20261211-replay-interf-rep): every loaded cell's interval over its
three windows — the original batch's one plus the two repeats — for route_page_material.txt and the record.

For each cell (s1 / s2 / c3 × camera / mem × 180 / 185): per window the ready median (the refreshes'
ready_wall_ms, median over a window), the response max (the main mark's maximum over the counted periods) and the
violation rate (the share of periods past P); the cell's interval is the least and the most of each figure over its
windows. The windows are named <cell>-r1 (the original batch's), -r2 and -r3 (the repeats').

Usage: intervals.py <original batch folder> <repeats batch folder> --out intervals.txt
Exit 1 when a window is missing or its checks did not pass; the table is written all the same."""
import argparse
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "pi05"))
import replay_table as rt  # noqa: E402

CONFIGS = {"s1": ("serial", None, (3, 2, 3, 2, 3, 2, 3), (1,), None),
           "s2": ("serial", None, (4, 4, 4, 4, 2), (1,), None),
           "c3": ("fixed", 2, (2, 6, 6, 4), (2, 1, 1, 1), None)}
LOADS = ("camera", "mem")
BUDGETS = (180, 185)
NAME = "{config}-{load}-P{budget}{rep}"


def read_window(folder):
    """(ready median ms, response max ms, violation rate, n periods) of one window folder."""
    runs = rt.read(folder)
    if len(runs) != 1:
        raise SystemExit(f"{folder}: expected one run, found {len(runs)}")
    run = runs[0]
    ready = [float(r["ready_wall_ms"]) for r in run["refresh"]]
    values = [row[rt.MAIN] for row in run["rows"]]
    late = sum(row["on_time"] != "True" for row in run["rows"])
    return (statistics.median(ready) if ready else float("nan"), max(values), late / len(values), len(values))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("original", type=pathlib.Path)
    p.add_argument("repeats", type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    args = p.parse_args()

    lines = ["Every loaded cell over its three windows — the original batch's (…-r1) and this batch's two repeats",
             "(…-r2, -r3). ready med = the refreshes' ready_wall_ms, median over the window; resp max = the main",
             "mark's maximum over the counted periods; rate = the share of periods past P. The interval is the",
             "least and the most of the figure over the three windows.", ""]
    missing = []
    for load in LOADS:
        for budget in BUDGETS:
            for config in CONFIGS:
                cell, windows = [], []
                for rep, folder in (("-r1", args.original), ("-r2", args.repeats), ("-r3", args.repeats)):
                    # the original batch's windows carry no -r1; only the repeats are suffixed
                    path = folder / (NAME.format(config=config, load=load, budget=budget, rep=rep)
                                     if rep != "-r1" else f"{config}-{load}-P{budget}")
                    if not (path / "summary_replay.json").exists():
                        missing.append(path)
                        continue
                    ready, top, rate, n = read_window(path)
                    cell.append((ready, top, rate))
                    windows.append(f"{rep.strip('-')} {ready:.2f}/{top:.2f}/{rate:.2%}")
                if len(cell) == 3:
                    lines.append(f"  {config}-{load}, P = {budget:g} ms   "
                                 f"ready med {' / '.join(f'{c[0]:.2f}' for c in cell)}"
                                 f"  interval [{min(c[0] for c in cell):.2f}, {max(c[0] for c in cell):.2f}]")
                    lines.append(f"      resp max  {' / '.join(f'{c[1]:.2f}' for c in cell)}"
                                 f"  interval [{min(c[1] for c in cell):.2f}, {max(c[1] for c in cell):.2f}]")
                    lines.append(f"      rate      {' / '.join(f'{c[2]:.2%}' for c in cell)}"
                                 f"  interval [{min(c[2] for c in cell):.2%}, {max(c[2] for c in cell):.2%}]"
                                 f"   ({' / '.join(str(w) for w in windows)})")
                elif cell:
                    lines.append(f"  {config}-{load}, P = {budget:g} ms   only {len(cell)} window(s): "
                                 + " / ".join(windows))
    lines.append("")
    if missing:
        lines.append("missing windows: " + ", ".join(str(m) for m in missing))
    lines.append("The cpu cells stand at their one window of the original batch (the user's default: cpu is near")
    lines.append("no load); the clean cells' three windows are in results/20261210-replay-2budget (s1) and")
    lines.append("results/20261210-replay-corun (s2, c3).")
    args.out.write_text("\n".join(lines))
    print(f"wrote {args.out} ({len(missing)} window(s) missing)")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
