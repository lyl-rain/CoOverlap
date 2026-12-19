#!/usr/bin/env python3
"""The period response's distribution, window by window (task book §2.1 days 5-7: "周期分布"; the week-1 figure
beside 图 3, whose formal version is a later stage): for every configuration under a load at a budget, the histogram
of the period response — the main mark, period_response_wall_ms, the release r_j to the host's completion
notification of both pieces — and its ECDF, the deadline P drawn and the region past it shaded. One panel per
configuration × load, the windows of a cell overlaid, so the three clean windows of the baseline batch show their
spread in one panel. Numbers as measured, nothing fitted.

Usage: plot_period_distribution.py <window folder>... --out BASE --budget P
A window folder is one of pi05/replay_run.py (summary_replay.json, periods_P*.csv); windows at other budgets are
ignored. Writes BASE.png, BASE.pdf and BASE.txt (every panel's figures, per window)."""
import argparse
import pathlib
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import replay_table as rt  # noqa: E402
import plot_replay_loads as prl  # noqa: E402  (the loads' keys, labels and colours)

DEADLINE = "#c0392b"


def config_name(config):
    """A configuration as one line: rt.short plus the k the plan makes."""
    return f"{rt.short(config)}, k = {rt.periods_a_refresh(config)}"


def panel(ax, cell, budget, first_column, last_column, bottom_row):
    """One configuration × load: the windows' histograms (left axis) and ECDFs (right axis), the deadline and the
    region past it."""
    config, load, runs = cell["config"], cell["load"], cell["runs"]
    values = [row[rt.MAIN] for run in runs for row in run["rows"]]
    color = prl.load_color(load)
    ax.axvspan(budget, cell["xmax"], color=DEADLINE, alpha=0.06, zorder=0)
    bins = np.arange(cell["xmin"], cell["xmax"] + 0.5, 0.5)
    for run in runs:
        ax.hist([row[rt.MAIN] for row in run["rows"]], bins=bins, histtype="stepfilled",
                facecolor=color, alpha=0.10 + 0.25 / len(runs), edgecolor=color, linewidth=0.9, zorder=2)
    axv = ax.twinx()
    for run in runs:
        x = np.sort([row[rt.MAIN] for row in run["rows"]])
        axv.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color="black",
                 linewidth=0.8 if len(runs) > 1 else 1.3, alpha=0.9 if len(runs) > 1 else 1.0, zorder=4)
    ax.axvline(budget, color=DEADLINE, linestyle="--", linewidth=1.0, zorder=3)
    if first_column:
        # the deadline's name, left of its line; in axes coordinates (a blended-transform text makes
        # constrained_layout give up)
        xf = (budget - cell["xmin"]) / (cell["xmax"] - cell["xmin"])
        ax.text(xf - 0.015, 0.97, f"deadline P = {budget:g}", ha="right", va="top", fontsize=6.0,
                color=DEADLINE, transform=ax.transAxes)
    late = [sum(row["on_time"] != "True" for row in run["rows"]) for run in runs]
    n = [len(run["rows"]) for run in runs]
    figures = rt.figures(values)
    ax.text(0.02, 0.965, f"{sum(late)}/{sum(n)} late" + (f" over {len(runs)} windows" if len(runs) > 1 else ""),
            transform=ax.transAxes, ha="left", va="top", fontsize=6.4,
            color=DEADLINE if sum(late) else "#555555", fontweight="bold" if sum(late) else "normal")
    ax.text(0.02, 0.885, f"median {figures['median']:.1f} · p99 {figures['p99']:.1f} · max {figures['max']:.1f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.9, color="#333333")
    ax.set_title(f"{config_name(config)}\n{prl.load_label(cell['text'])}", fontsize=6.3, color="black", pad=3)
    ax.set_xlim(cell["xmin"], cell["xmax"])
    ax.set_ylim(bottom=0)
    axv.set_ylim(0, 1.04)
    axv.set_yticks([0, 0.5, 1.0])
    axv.tick_params(labelsize=5.5, length=2)
    ax.tick_params(labelsize=6.0, length=2)
    if not last_column:
        axv.set_yticklabels([])
    else:
        axv.set_ylabel("ECDF", fontsize=6.0)
    if not bottom_row:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("period response, ms — release r_j to the host's notification, both pieces", fontsize=6.2)
    if first_column:
        ax.set_ylabel("periods", fontsize=6.2)


def bounds(all_values, budget):
    """The figure's common x range: every response and the deadline inside it."""
    lo = min(all_values)
    hi = max(all_values)
    return min(lo, budget) - 3.0, max(hi, budget) + 0.06 * max(hi - lo, 1.0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--budget", type=float, required=True, help="the deadline P of the figure, ms")
    args = p.parse_args()

    runs = [run for folder in args.folders for run in rt.read(folder) if run["period"] == args.budget]
    if not runs:
        raise SystemExit(f"no window at P = {args.budget:g} among the folders given")
    for run in runs:
        # the configuration without the interference (the load is a grouping axis of its own, as in the other figure)
        run["config4"] = rt.configuration(run)[:4]

    loads = sorted({prl.load_key(run["interference"]) for run in runs},
                   key=lambda l: ({"none": 0, "cpu": 1, "camera": 2, "mem": 3}.get(l, 4), l))
    configs = sorted({run["config4"] for run in runs}, key=lambda c: rt.order_key(c + (None,)))
    all_values = [row[rt.MAIN] for run in runs for row in run["rows"]]
    xmin, xmax = bounds(all_values, args.budget)
    cells = []
    for load in loads:
        for config in configs:
            group = [run for run in runs if prl.load_key(run["interference"]) == load and run["config4"] == config]
            if group:
                cells.append({"load": load, "config": config, "runs": group,
                              "text": next(run["interference"] for run in group), "budget": args.budget,
                              "xmin": xmin, "xmax": xmax})
    missing = len(loads) * len(configs) - len(cells)
    rows, cols = len(loads), len(configs)

    plt.rcParams.update({"font.size": 8})
    figure, axes = plt.subplots(rows, cols, figsize=(max(9.0, cols * 5.1), max(4.8, rows * 2.75)),
                                squeeze=False, layout="constrained")
    for cell in cells:
        i, j = loads.index(cell["load"]), configs.index(cell["config"])
        panel(axes[i][j], cell, args.budget, first_column=j == 0, last_column=j == cols - 1, bottom_row=i == rows - 1)
    for i in range(rows):
        for j in range(cols):
            if all(cell["load"] != loads[i] or cell["config"] != configs[j] for cell in cells):
                axes[i][j].axis("off")

    env = runs[0]["environment"]
    names = "; ".join(prl.load_label(next(run["interference"] for run in runs if prl.load_key(run["interference"]) == load))
                      for load in loads if load != "none") or "no load"
    figure.suptitle(f"π0.5 period replay on the AGX Orin, locked clocks, {env['token_layout']} layout, "
                    f"Expert job of {env['expert_steps']} steps\nperiod response at P = {args.budget:g} ms "
                    f"(task book §2.1 days 5–7) — {len(runs)} window(s), {len(cells)} panel(s)"
                    + (f", {missing} empty cell(s)" if missing else "") + f"; loads: {names}", fontsize=10.0)
    handles = [Patch(facecolor=prl.load_color(load), label=prl.load_label(cell["text"]))
               for load, cell in ((load, next(c for c in cells if c["load"] == load)) for load in loads)]
    figure.legend(handles=handles, loc="outside lower center", ncol=min(4, len(handles)), fontsize=7.5, frameon=False)
    base = args.out.with_suffix("")
    figure.savefig(f"{base}.png", dpi=150)
    figure.savefig(f"{base}.pdf")

    lines = [f"P = {args.budget:g} ms — the period response ({rt.MAIN}), window by window", ""]
    for cell in cells:
        lines.append(f"  {config_name(cell['config'])}  |  {prl.load_label(cell['text'])}")
        values = [row[rt.MAIN] for run in cell["runs"] for row in run["rows"]]
        f = rt.figures(values)
        late = sum(sum(row["on_time"] != "True" for row in run["rows"]) for run in cell["runs"])
        lines.append(f"    n {len(values)}; late {late} ({late / len(values):.2%}); "
                     f"min {f['min']:.2f} median {f['median']:.2f} p99 {f['p99']:.2f} p999 {f['p999']:.2f} max {f['max']:.2f}; "
                     f"slack min {args.budget - f['max']:.2f} ms against P")
        for run in cell["runs"]:
            g = rt.figures([row[rt.MAIN] for row in run["rows"]])
            n_late = sum(row["on_time"] != "True" for row in run["rows"])
            kinds = {}
            for row in run["rows"]:
                kinds.setdefault(row["blocks"], []).append(row[rt.MAIN])
            worst = max(kinds, key=lambda k: statistics.median(kinds[k]))
            w = rt.figures(kinds[worst])
            lines.append(f"      {run['window']}: late {n_late}/{len(run['rows'])}, median {g['median']:.2f} "
                         f"p99 {g['p99']:.2f} max {g['max']:.2f}; slowest kind {worst} "
                         f"({len(kinds[worst])} periods, median {w['median']:.2f} max {w['max']:.2f})")
    lines.append("")
    pathlib.Path(f"{base}.txt").write_text("\n".join(lines))
    print(f"wrote {base}.png / .pdf / .txt — {len(cells)} panel(s) at P = {args.budget:g}")


if __name__ == "__main__":
    main()
