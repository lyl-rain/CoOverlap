#!/usr/bin/env python3
"""The offline budget sweep — phase 1 of the user's step 6 (2026-12-13), entirely local: from the plan batch's
24000 counted periods (12 windows of 2000 at P = 180), the miss rate of every scheme at a budget D swept over
158–179 ms — Miss(D) = #(C_j > D) / N on the main mark, the periods of a scheme's windows pooled (6000 a scheme).

This is an extrapolation, and its direction is known: the periods were measured under a release clock of 180 ms,
where nothing queues behind a late period except S's 20 overruns. At a tighter D the late periods would delay the
periods behind them (backlog), which this curve does not model — so it is a lower bound on the real miss rate, the
more so the further D sits under a scheme's own tail, and the board round measures the real thing. What the curves
say is the student's.

Printed beside it: the serial distribution's quantiles (the user's reading of 2.1, checked), the budget where the
four schemes differ most and the stretch where they stay wide apart, and the nine candidate points' rows.

Usage: miss_curve.py [<batch folder>] [--period 180] [--from 158] [--to 179] [--step 0.5] [--out DIR]
"""
import argparse
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import select_table as table  # noqa: E402

selector = table.selector
SCHEMES = table.SCHEMES
MAIN = table.MAIN
CANDIDATES = [158.0, 160.0, 162.0, 165.0, 167.0, 168.0, 169.0, 172.0, 179.0]


def pooled(batch, period):
    """Every scheme's counted periods of the main mark, its windows' pooled."""
    out = {}
    for name in SCHEMES:
        values = []
        for folder in sorted(batch.glob(f"plan-{name}-P{period:g}-r*")):
            if folder.is_dir() and ".attempt" not in folder.name and folder.with_name(folder.name + ".passed").exists():
                values += [float(row[MAIN]) for row in csv.DictReader(open(folder / f"periods_P{period:g}.csv"))]
        out[name] = values
    return out


def quantiles(values):
    return [table.quantile(values, q) for q in (0.2, 0.5, 0.8, 0.95, 0.99)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch", type=pathlib.Path, nargs="?", default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--period", type=float, default=180.0)
    ap.add_argument("--from", type=float, dest="low", default=158.0)
    ap.add_argument("--to", type=float, dest="high", default=179.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()
    data = pooled(args.batch, args.period)
    counts = {name: len(v) for name, v in data.items()}
    if not all(counts[name] for name in SCHEMES):
        raise SystemExit(f"a scheme has no passed window in {args.batch}: {counts}")
    budgets = []
    value = args.low
    while value <= args.high + 1e-9:
        budgets.append(round(value, 3))
        value += args.step
    miss = {name: [sum(v > d for v in data[name]) / counts[name] for d in budgets] for name in SCHEMES}
    spread = [max(miss[n][i] for n in SCHEMES) - min(miss[n][i] for n in SCHEMES) for i in range(len(budgets))]
    top = max(spread)
    wide = [i for i, s in enumerate(spread) if s >= 0.8 * top]
    region = (budgets[wide[0]], budgets[wide[-1]]) if wide else (None, None)
    best = spread.index(top)

    s_q = quantiles(data["S"])
    out = [f"the offline budget sweep from {args.batch} (P = {args.period:g} ms there): {counts['S']} periods a scheme"
           f" ({len(SCHEMES)} schemes, {sum(counts.values())} in all), the main mark {MAIN}; Miss(D) = #(C_j > D) / N",
           "a lower bound on the real miss rate: measured under a release clock of 180 ms, so the backlog a tighter"
           " budget would build is not in these numbers (the board round measures it)",
           "",
           f"2.1 的核对 — 串行 6000 个周期的分位数 p20 / p50 / p80 / p95 / p99: "
           f"{' / '.join(f'{q:.2f}' for q in s_q)} ms（用户读的: 158.21 / 167.61 / 168.61 / 178.74 / 179.57）",
           f"四条曲线差得最大的一个点: D = {budgets[best]:g} ms（spread {top * 100:.1f} 个百分点）; "
           f"差距始终 ≥ 80 % 峰值的预算段: {region[0]:g}–{region[1]:g} ms",
           "",
           f"{'D (ms)':>7s} {'S':>8s} {'F':>8s} {'SEL-1':>8s} {'SEL-2':>8s} {'spread':>8s} {'SEL-2−F':>8s} {'SEL-1−F':>8s} {'F−S':>8s}   候选",
           "".join(f"{d:7.1f} " + " ".join(f"{miss[n][i] * 100:7.2f}%" for n in SCHEMES)
                   + f" {spread[i] * 100:7.2f} " + " ".join(f"{(miss[a][i] - miss[b][i]) * 100:+7.2f} "
                                                            for a, b in (("SEL-2", "F"), ("SEL-1", "F"), ("F", "S")))
                   + ("  ←" if budgets[i] in CANDIDATES else "") + "\n" for i, d in enumerate(budgets))]
    out.append("候选点的行:")
    for d in CANDIDATES:
        i = budgets.index(d) if d in budgets else min(range(len(budgets)), key=lambda j: abs(budgets[j] - d))
        out.append(f"  D = {d:g}: " + "  ".join(f"{n} {miss[n][i] * 100:6.2f}%" for n in SCHEMES) + f"   spread {spread[i] * 100:6.2f} pp")
    text = "\n".join(out) + "\n"
    print(text, end="")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "miss_table.txt").write_text(text)
        figure(budgets, miss, spread, region, args.out)


def figure(budgets, miss, spread, region, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, (left, right) = plt.subplots(1, 2, figsize=(19.5, 7))
    colors = {"S": "#8c8c8c", "F": "#1f77b4", "SEL-1": "#2ca02c", "SEL-2": "#d62728"}
    names = {"S": "S  serial", "F": "F  fixed 2/6", "SEL-1": "SEL-1  selective execution", "SEL-2": "SEL-2  selective quota"}
    for n in SCHEMES:
        left.plot(budgets, [m * 100 for m in miss[n]], color=colors[n], lw=2, marker=".", ms=5, label=names[n])
    left.axvspan(region[0], region[1], color="#ffd700", alpha=0.18, label=f"the schemes stay ≥ 80 % of the widest gap: {region[0]:g}–{region[1]:g} ms")
    left.set_yscale("log")
    left.set_ylim(0.05, 120)
    left.set_yticks([0.1, 0.5, 1, 2, 5, 10, 25, 50, 75, 100],
                    ["0.1", "0.5", "1", "2", "5", "10", "25", "50", "75", "100"])
    left.set_xlim(budgets[0] - 0.4, budgets[-1] + 0.4)
    left.set_xticks(range(158, 180, 2))
    left.grid(axis="both", lw=0.3, alpha=0.6, which="both")
    left.set_xlabel("budget D (ms) — the period's release deadline", fontsize=10.5)
    left.set_ylabel("Miss(D), % of the scheme's 6000 periods (log scale)", fontsize=10.5)
    left.set_title("Miss(D) = #(C_j > D) / N — the offline sweep over the plan batch's 24000 periods\n"
                   "(measured at P = 180; a lower bound on the real rate — no backlog modelled)", fontsize=10.5)
    for pair, color in ((("SEL-2", "F"), "#d62728"), (("SEL-1", "F"), "#2ca02c"), (("F", "S"), "#1f77b4")):
        right.plot(budgets, [(miss[pair[0]][i] - miss[pair[1]][i]) * 100 for i in range(len(budgets))],
                   color=color, lw=2, marker=".", ms=5, label=f"{pair[0]} − {pair[1]}")
    right.axhline(0, color="black", lw=0.8)
    right.set_xlim(budgets[0] - 0.4, budgets[-1] + 0.4)
    right.set_xticks(range(158, 180, 2))
    right.grid(axis="both", lw=0.3, alpha=0.6)
    right.set_xlabel("budget D (ms)", fontsize=10.5)
    right.set_ylabel("percentage points of the periods", fontsize=10.5)
    right.set_title("the gaps the step asks about, in miss-rate points", fontsize=10.5)
    handles = [Line2D([], [], color=colors[n], lw=2, label=names[n]) for n in SCHEMES]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("The offline budget sweep — phase 1 of the step: where do the four schemes come apart", y=1.045, fontsize=13)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.1, wspace=0.16)
    path = out / "figure_miss_curves.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
