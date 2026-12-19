"""Render the four prediction-only Step 5.3 figures as PNG and PDF."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8d99aa", "axes.labelcolor": "#17263a", "xtick.color": "#40526a",
    "ytick.color": "#40526a", "text.color": "#17263a", "pdf.fonttype": 42, "savefig.facecolor": "white",
})
METHODS = ("REF", "A0", "A1", "A2", "A3", "A4", "A5")
STYLES = {
    "REF": ("#596477", (0, (2, 2))), "A0": ("#a95b23", "-"), "A1": ("#466eb4", "-"),
    "A2": ("#1a8673", "--"), "A3": ("#273f74", "-"), "A4": ("#8753aa", "-."),
    "A5": ("#854e79", ":"), "A3 / A4 / A5": ("#273f74", "-"),
}
SCOPES = {"all": "All generated candidates", "measured": "Candidates with matching board measurements"}
QUOTAS = {1: "#a1c7da", 2: "#81a8d3", 3: "#3969a8", 4: "#2b887a", 5: "#abcfad",
          6: "#986da7", 7: "#e1b9a6", 8: "#e8b780"}


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, folder, name):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=230)
    plt.close(fig)


def style(axis):
    axis.grid(axis="y", color="#e1e7ef", linewidth=0.7)
    axis.set_axisbelow(True)


def paired_curves(data, folder, field, name, title, y_label):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharex=True, sharey=True)
    for axis, (scope, label) in zip(axes, SCOPES.items()):
        curves = {}
        for method in METHODS:
            curve = sorted((float(r["budget_ms"]), round(float(r[field]), 8) if r[field] else None)
                           for r in data.values() if r["scope"] == scope and r["strategy"] == method)
            curves.setdefault(tuple(curve), []).append(method)
        for curve, methods in curves.items():
            names = " / ".join(methods)
            color, ls = STYLES.get(names, STYLES[methods[0]])
            xs, ys = zip(*curve)
            y = [float("nan") if v is None else v for v in ys]
            axis.plot(xs, y, color=color, ls=ls, linewidth=2.0, label=names,
                      drawstyle="steps-post" if field == "k" else "default")
        axis.set_xlim(150, 220)
        axis.set_xticks([150, 160, 170, 180, 190, 200, 210, 220])
        if field == "k":
            axis.set_yticks(range(2, 9))
        axis.set_title(label, loc="left", y=1.21, fontsize=10.5, weight="bold")
        axis.set_xlabel("Period budget (ms)")
        axis.legend(loc="lower left", bbox_to_anchor=(0, 1.015), borderaxespad=0,
                    ncol=3, frameon=False, handlelength=1.9, columnspacing=1.2, fontsize=8)
        style(axis)
    axes[0].set_ylabel(y_label)
    fig.suptitle(title, x=0.075, ha="left", fontsize=16, weight="bold")
    fig.text(0.075, 0.036, "Offline predictions  ·  Full budget scan with local 0.1 ms refinement  ·  Overlapping methods share a line.",
             color="#40526a", fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.978, bottom=0.15, top=0.73, wspace=0.13)
    save(fig, folder, name)


def plan_map(data, folder):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11.8, 7.0))
    used = set()
    used_modes = set()
    evidence_hatches = ("///", "...")
    for axis, (scope, label) in zip(axes, SCOPES.items()):
        rs = [r for r in data if r["strategy"] == "A5" and r["scope"] == scope and r["feasible"] == "True"]
        if not rs:
            continue
        by_p = {int(r["budget_ms"]): r for r in rs}
        cycles = max(int(r["k"]) for r in rs)
        first, last = min(by_p), max(by_p)
        for j in range(cycles):
            previous = None
            left = first
            for budget in range(first, last + 2):
                item = None
                if budget in by_p and int(by_p[budget]["k"]) > j:
                    r = by_p[budget]
                    parts = r["partition"].split(" | ")
                    mode = r["modes"].split("|")[j]
                    quota = int(r["vlm_tpc"].split("|")[j])
                    item = parts[j], mode, quota
                if previous is not None and item != previous:
                    part, mode, q = previous
                    used.add(q)
                    used_modes.add(mode)
                    hatch = {"Fixed-stepwise": evidence_hatches[0], "Return-stepwise": evidence_hatches[1]}.get(mode)
                    axis.add_patch(Rectangle((left, j + 0.55), budget - left, 0.9, facecolor=QUOTAS[q],
                                             linewidth=0.45, edgecolor="white", hatch=hatch))
                    if budget - left >= (5 if "Sig" in part else 2):
                        color = "white" if q in (3, 4, 6) else "#17263a"
                        axis.text((left + min(budget, 220.4)) / 2, j + 1, part, ha="center", va="center",
                                  color=color, fontsize=7.7)
                if item != previous:
                    previous, left = item, budget
        axis.set_ylim(cycles + 0.55, 0.45)
        axis.set_yticks(range(1, cycles + 1))
        axis.set_ylabel("Period in refresh")
        axis.set_title(label, loc="left", fontsize=10.5, weight="bold", pad=6)
    axes[-1].set_xlim(150, 220.4)
    axes[-1].set_xticks(range(150, 221, 10))
    axes[-1].set_xlabel("Period budget (ms)")
    fig.suptitle("How the A5 refresh plan changes with budget", x=0.075, y=0.966, ha="left", fontsize=16, weight="bold")
    keys = [Patch(color=QUOTAS[q], label=f"{q}/{8-q} TPC" if q < 8 else "Serial · 8 then 8")
            for q in sorted(used)]
    keys += [Patch(facecolor="white", edgecolor="#35455b", hatch=hatch, label=mode)
             for mode, hatch in zip(("Fixed-stepwise", "Return-stepwise"), evidence_hatches) if mode in used_modes]
    if keys:
        fig.legend(handles=keys, loc="lower left", bbox_to_anchor=(0.073, 0.034), ncol=min(6, len(keys)), frameon=False)
    fig.text(0.075, 0.103, "Integer budget scan. Labels give the PG layer count or SigLIP + PG count. All intervals are in the scan CSV.",
             color="#40526a", fontsize=8.7)
    fig.subplots_adjust(left=0.075, right=0.974, bottom=0.20, top=0.86, hspace=0.37)
    save(fig, folder, "fig3_plan_by_budget")


def margin_curves(data, folder):
    budgets = sorted({int(r["budget_ms"]) for r in data})
    colors = ("#466eb4", "#8753aa", "#1a8673", "#a95b23")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)
    for field, axis, label, ylabel in (
        ("pg_layers_within_3_cycles", axes[0], "Work completed in three periods", "Reachable PG layers"),
        ("publish_ms", axes[1], "Full refresh at its optimal period count", "Release to KV publication (ms)"),
    ):
        for p, color in zip(budgets, colors):
            for scope, ls, marker in (("all", "-", "o"), ("measured", "--", "s")):
                curve = sorted((int(r["margin_ms"]), float(r[field]) if r[field] else math.nan)
                               for r in data if r["strategy"] == "A5" and r["scope"] == scope and int(r["budget_ms"]) == p)
                x, y = zip(*curve)
                axis.plot(x, y, color=color, ls=ls, marker=marker, linewidth=1.7, markersize=4,
                          markerfacecolor="white" if scope == "measured" else color)
        axis.set_title(label, loc="left", fontsize=10.5, weight="bold", pad=9)
        axis.set_ylabel(ylabel)
        axis.set_xlabel("Safety margin (ms)")
        axis.set_xticks(range(7))
        style(axis)
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].axhline(18, color="#aeb7c4", linewidth=0.8, zorder=0)
    fig.suptitle("A5 safety margin, feasible work and publication time", x=0.075, y=0.966, ha="left", fontsize=16, weight="bold")
    budget_keys = [Line2D([], [], color=c, label=f"P = {p} ms", linewidth=2) for p, c in zip(budgets, colors)]
    scope_keys = [Line2D([], [], color="#35455b", ls=ls, label=label, linewidth=1.7) for ls, label in
                  (("-", "All candidates"), ("--", "Matching board measurements"))]
    fig.legend(handles=budget_keys + scope_keys, ncol=3, loc="lower left", bbox_to_anchor=(0.075, 0.022), frameon=False)
    fig.subplots_adjust(left=0.075, right=0.978, bottom=0.245, top=0.82, wspace=0.22)
    save(fig, folder, "fig4_margin_tradeoff")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    folder = args.results
    coarse = rows(folder / "budget_scan.csv")
    fine = rows(folder / "fine_scan.csv")
    combined = {(r["scope"], r["strategy"], float(r["budget_ms"])): r for r in coarse + fine}
    paired_curves(combined, folder, "k", "fig1_min_periods", "Minimum feasible periods per KV refresh", "Minimum periods (k)")
    paired_curves(combined, folder, "publish_ms", "fig2_publish_time", "Predicted KV publication from refresh release",
                  "Release to KV publication (ms)")
    plan_map(coarse, folder)
    margin_curves(rows(folder / "margin_scan.csv"), folder)


if __name__ == "__main__":
    main()
