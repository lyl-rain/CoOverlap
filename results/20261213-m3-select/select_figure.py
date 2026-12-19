#!/usr/bin/env python3
"""The plan batch's two figures, from the windows and the readings select_table.py reads (they share its load), so a
figure and a line of the table never disagree.

  figure_plan_blocks.png    a column a scheme. Above: per sub-block the measured p50 (a bar: the median of the
                            windows' p50s, whiskers = the range of the windows' own p50s) and the grid's prediction
                            (a black tick), P for a dashed line, the sub-block's execution under its name. Below:
                            the period's response pooled over the windows — the p50 for the bar, p95 and p99 for the
                            markers — on the same scale.
  figure_plan_refresh.png   left: what one refresh adds up to (the sum of its 8 periods' main mark), refresh by
                            refresh, one line a window, in the order the driver ran them (round by round, the order
                            rotated); right: the three comparisons the step names, per round (a bar) against the
                            prediction (a tick).

Zero and negative results are drawn as they are. What the figures say is the student's.
Run with a Python that has matplotlib (on this Mac: ~/miniforge3/envs/pytorch/bin/python).

Usage: select_figure.py <batch folder> [--grid results/20261213-pair-grid/pair_grid.csv] [--period 180] [--out DIR]
"""
import argparse
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import select_table as table  # noqa: E402

selector = table.selector
SCHEMES = table.SCHEMES
COLORS = {"S": "#8c8c8c", "F": "#1f77b4", "SEL-1": "#2ca02c", "SEL-2": "#d62728"}
NAMES = {"S": "S  serial", "F": "F  fixed 2/6", "SEL-1": "SEL-1  selective execution", "SEL-2": "SEL-2  selective quota"}
ROUNDS = ["-", "--", ":"]   # a round's line style, by round number


def side_of(entry):
    return "serial" if entry == "serial" else f"{selector.quota_of(entry)}/{8 - selector.quota_of(entry)}"


def blocks_figure(data, period, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    blocks, windows, plans, predicted = data["blocks"], data["windows"], data["plans"], data["predicted"]
    fig, axes = plt.subplots(2, len(SCHEMES), figsize=(5.6 * len(SCHEMES) + 1.2, 8.8))
    xs = list(range(len(blocks)))
    for col, name in enumerate(SCHEMES):
        ws, top, bottom = windows[name], axes[0][col], axes[1][col]
        measured = None
        if ws:
            marks = [[table.p50(w["by_block"][b]["mark"]) for w in ws] for b in blocks]
            mid = [statistics.median(m) for m in marks]
            top.bar(xs, mid, width=0.62, color=COLORS[name])
            top.errorbar(xs, mid, yerr=[[m - min(v) for m, v in zip(mid, marks)], [max(v) - m for m, v in zip(mid, marks)]],
                         fmt="none", ecolor="black", capsize=4, lw=1.2)
            pooled = [table.p3([v for w in ws for v in w["by_block"][b]["mark"]]) for b in blocks]
            bottom.bar(xs, [p[0] for p in pooled], width=0.62, color=COLORS[name], alpha=0.45)
            for x, p in zip(xs, pooled):
                bottom.plot([x, x], [p[0], p[2]], color="black", lw=0.8)
            bottom.plot(xs, [p[1] for p in pooled], linestyle="none", marker="^", markerfacecolor="none", markeredgecolor="black",
                        ms=7.5, label="p95")
            bottom.plot(xs, [p[2] for p in pooled], linestyle="none", marker="o", color="black", ms=5, label="p99")
            measured = statistics.median([table.sum_of_blocks(w, blocks) for w in ws])
        top.plot(xs, [predicted[name][b] for b in blocks], linestyle="none", marker="_", color="black", markersize=17,
                 markeredgewidth=2.2, zorder=4)
        for ax in (top, bottom):
            ax.axhline(period, color="#b22222", linestyle="--", lw=0.9)
            ax.set_ylim(135.0, period + 6)
            ax.set_xlim(-0.7, len(blocks) - 0.3)
            ax.grid(axis="y", lw=0.3, alpha=0.6)
            ax.tick_params(axis="y", labelsize=9)
        top.set_xticks(xs)
        top.set_xticklabels([f"{b}\n{side_of(plans[name][b])}" for b in blocks], fontsize=8.5)
        top.set_title(f"{NAMES[name]}\nΣ over a refresh: predicted {sum(predicted[name].values()):.1f} ms"
                      + (f", measured {measured:.1f} ms" if measured is not None else " — no window passed"), fontsize=10.5)
        bottom.set_xticks(xs)
        bottom.set_xticklabels(blocks, fontsize=9)
        bottom.set_title("the period pooled over the windows: p50 (bar), p95 (triangle), p99 (circle)", fontsize=9.5)
    axes[0][0].set_ylabel("ms, release → completion noticed")
    axes[1][0].set_ylabel("ms")
    handles = [Line2D([], [], color="#555555", lw=9, label="measured p50 (the median of the windows'; whiskers: their range)"),
               Line2D([], [], color="black", marker="_", linestyle="none", markersize=17, markeredgewidth=2.2,
                      label="predicted (the grid's joint median)"),
               Line2D([], [], color="#b22222", linestyle="--", label=f"P = {period:g} ms")]
    fig.suptitle("The plan batch — per sub-block, predicted and measured; the y axis starts at 135 ms", fontsize=13, y=0.985)
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.subplots_adjust(left=0.05, right=0.995, top=0.845, bottom=0.075, wspace=0.1, hspace=0.5)
    path = out / "figure_plan_blocks.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def refresh_figure(data, period, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    blocks, rounds, windows = data["blocks"], data["rounds"], data["windows"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(20, 6.8), gridspec_kw={"width_ratios": [2.5, 1]})
    everything = [v for ws in windows.values() for w in ws for v in w["refresh_mark"]]
    if everything:
        refreshes = max(len(w["refresh_mark"]) for ws in windows.values() for w in ws)
        gap = max(3, refreshes // 12)
        numbers = sorted(rounds)
        for n, one in sorted(rounds.items()):
            order = [SCHEMES[(n - 1 + i) % len(SCHEMES)] for i in range(len(SCHEMES))]   # the driver's rotation
            start = numbers.index(n) * (refreshes + gap)
            for s in order:
                if s not in one:
                    continue
                y = one[s]["refresh_mark"]
                left.plot([start + i for i in range(len(y))], y, color=COLORS[s], linestyle=ROUNDS[(n - 1) % len(ROUNDS)], lw=0.9)
            left.text(start + (len(one[s]["refresh_mark"]) - 1) / 2, 0.987, f"round {n}: " + " → ".join(order),
                      transform=left.get_xaxis_transform(), ha="center", va="top", fontsize=9.5)   # in the margin above the lines
            if n != numbers[-1]:
                left.axvline(start + refreshes + gap / 2, color="#999999", lw=0.8)
        low, high = min(everything), max(everything)
        left.set_ylim(low - (high - low) * 0.1 - 0.5, high + (high - low) * 0.3 + 0.5)
        left.set_xlim(-refreshes * 0.03, len(numbers) * (refreshes + gap) - gap + refreshes * 0.03)
        left.set_xlabel("refresh (each refresh = 8 periods = one line of k = 8)", fontsize=10)
        left.set_ylabel("ms — the sum of a refresh's 8 periods' main mark", fontsize=10)
    comparisons = [pair for pair in selector.COMPARISONS if windows[pair[0]] and windows[pair[1]]]
    width = 0.26
    paired = [[(n, table.sum_of_blocks(one[a], blocks) - table.sum_of_blocks(one[b], blocks))
               for n, one in sorted(rounds.items()) if a in one and b in one] for a, b in comparisons]
    predictions = [sum(data["predicted"][a].values()) - sum(data["predicted"][b].values()) for a, b in comparisons]
    span = max([abs(v) for pairs in paired for _, v in pairs] + [abs(p) for p in predictions] + [1]) * 1.45
    for c, pairs in enumerate(paired):
        for j, (n, value) in enumerate(pairs):
            x = c + (j - (len(pairs) - 1) / 2) * width
            right.bar(x, value, width=width * 0.92, color=plt.cm.Blues(0.38 + 0.24 * j))
            right.text(x, value + (0.025 if value >= 0 else -0.025) * span, f"{value:+.1f}\nr{n}", ha="center",
                       va="bottom" if value >= 0 else "top", fontsize=9)
        right.plot(c, predictions[c], marker="_", color="black", markersize=34, markeredgewidth=2.4, zorder=5)
    right.axhline(0, color="black", lw=0.8)
    right.set_ylim(-span, span)
    right.set_xticks(range(len(comparisons)))
    right.set_xticklabels([f"{a} − {b}" for a, b in comparisons], fontsize=11)
    right.set_ylabel("ms — Σ of the per-block p50s, one window less another", fontsize=10)
    right.set_title("the three comparisons per round (a bar, its round under the value)\nagainst the prediction (the black tick)",
                    fontsize=10.5)
    right.grid(axis="y", lw=0.3, alpha=0.6)
    left.set_title("what a refresh adds up to, window by window — in the order the driver ran them (the line style is the round)",
                   fontsize=10.5)
    left.grid(axis="y", lw=0.3, alpha=0.6)
    handles = [Line2D([], [], color=COLORS[s], lw=2.5, label=NAMES[s]) for s in SCHEMES if windows[s]]
    handles += [Line2D([], [], color="#555555", lw=1.2, linestyle=ROUNDS[j], label=f"round {j + 1}") for j in range(3)]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.055, right=0.99, top=0.8, bottom=0.1, wspace=0.17)
    path = out / "figure_plan_refresh.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch", type=pathlib.Path)
    ap.add_argument("--grid", type=pathlib.Path, default=pathlib.Path("results/20261213-pair-grid/pair_grid.csv"))
    ap.add_argument("--period", type=float, default=180.0)
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()
    data = table.load(args.batch, args.grid, args.period)
    if not any(data["windows"].values()):
        raise SystemExit(f"no passed window plan-<scheme>-P{args.period:g}-r<n> in {args.batch}")
    out = args.out or args.batch
    out.mkdir(parents=True, exist_ok=True)
    for path in (blocks_figure(data, args.period, out), refresh_figure(data, args.period, out)):
        print(path)


if __name__ == "__main__":
    main()
