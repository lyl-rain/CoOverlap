#!/usr/bin/env python3
"""Figures of Step 3 — calibration cost and generalization — from the records of the one held-out read.

Run:  ~/miniforge3/envs/pytorch/bin/python -W error::UserWarning plot_calib.py
Reads out/internal.csv, out/candidates.json and out/heldout/{configs,summary,solo}.csv: nothing is re-read, refitted or
selected here. Writes out/figures/*.png and out/figures/numbers.json (the values a text may quote).

Joint MAPE 'single' = the mean over the single-block levels V1, V2, V3, V6. Regret = SEL-2's, in measured ms, per block.
The largest underestimation in ms, on the single-block levels and on all eight levels (the chain in return mode dominates).
"""
import csv
import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

FAMS = ["tab", "lin", "abs"]
NAME = {"tab": "M1a-tab", "lin": "M1a-lin", "abs": "M1a-abs"}
COL = {"tab": "#4e79a7", "lin": "#f28e2b", "abs": "#2ca02c"}
INK, SUB, GREY, ALARM = "#111111", "#555555", "#9a9a9a", "#b22228"
LEV = ["V1", "V2", "V3", "V6", "2seg_fixed", "chain_fixed", "2seg_return", "chain_return"]
SINGLE = ["V1", "V2", "V3", "V6"]
AXES = [("units", "测量单元数"), ("gpu_s", "估算 GPU 校准时间 (s)"), ("real_s", "真实端到端校准时间 (s)，估计")]
UNITS_BINS = [(1, 12), (13, 24), (25, 36), (37, 48), (49, 60), (61, 72)]

plt.rcParams.update({
    "font.sans-serif": ["PingFang SC", "Hiragino Sans", "DejaVu Sans"], "axes.unicode_minus": False,
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
    "legend.fontsize": 12, "axes.edgecolor": "#777777", "axes.linewidth": 0.9, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": "#333333", "ytick.color": "#333333", "savefig.facecolor": "white", "figure.facecolor": "white",
})


def fnum(r, c):
    v = r.get(c, "")
    return None if v in ("", "None") else float(v)


# --------------------------------------------------------------------- records
allrows = list(csv.DictReader((OUT / "heldout/configs.csv").open()))    # every configuration, legal or not
cfgs = [r for r in allrows if r["legal"] == "True"]                      # the joint-legal ones: the cost landscape
for r in allrows:
    for a, _ in AXES:
        r[a] = float(r[a])
by_key = {r["key"]: r for r in cfgs}
full = {a: max(r[a] for r in cfgs) for a, _ in AXES}
fullrow = next(r for r in cfgs if r["full"] == "True")
cands = [c for c in json.loads((OUT / "candidates.json").read_text())["candidates"] if c["key"]]
mu_single, mu_all = {}, {}                                     # (key, model) -> the largest underestimation, ms
for r in csv.DictReader((OUT / "heldout/summary.csv").open()):
    if r["level"] in LEV:
        v, k = float(r["tj_max_under"]), (r["key"], r["model"])
        mu_all[k] = max(mu_all.get(k, 0.0), v)
        if r["level"] in SINGLE:
            mu_single[k] = max(mu_single.get(k, 0.0), v)


def bins_of(axis):
    if axis == "units":
        return [(float(lo), float(hi)) for lo, hi in UNITS_BINS]
    w = full[axis] / 6.0
    return [(w * i, w * (i + 1)) for i in range(6)]


def bin_index(axis, v):
    if axis == "units":
        return next((i for i, (lo, hi) in enumerate(UNITS_BINS) if lo <= v <= hi), None)
    return min(int(6.0 * v / full[axis]), 5)


def in_bin(axis, i, col):
    """The values of a column over the joint-legal configurations of a cost bin; None where there is no prediction."""
    vs = [fnum(r, col) for r in cfgs if bin_index(axis, r[axis]) == i]
    return [v for v in vs if v is not None], sum(v is None for v in vs)


def quant(vs):
    vs = [v for v in vs if v is not None]
    return (float(np.median(vs)), float(np.percentile(vs, 25)), float(np.percentile(vs, 75)), float(min(vs)), float(max(vs))) if vs else (None,) * 5


def xlab(axis, label):
    return f"{label}\n（完整校准 = {full[axis]:.0f}）" if axis != "real_s" else f"{label}\n（完整校准 = {full[axis]:.0f} s）"


NUM = {"full": {a: full[a] for a, _ in AXES}, "note": "all numbers are retrospective held-out reads; nothing was selected on them"}
rng = np.random.default_rng(3)


# --------------------------------------------------------------------- 1. cost - error
def fig_cost_error():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.9))
    NUM["cost_error"] = {}
    for ax, (axis, label) in zip(axes, AXES):
        have = [r for r in cfgs if all(fnum(r, f + "_single") is not None for f in FAMS)]
        xs = np.array([r[axis] for r in have], dtype=float)
        if axis == "units":
            xs = xs + rng.uniform(-0.35, 0.35, len(xs))
        ax.scatter(xs, [np.mean([fnum(r, f + "_single") for f in FAMS]) for r in have], s=5, color=GREY, alpha=0.35, linewidths=0, zorder=1)
        NUM["cost_error"][axis] = {}
        for fam in FAMS:
            cx, med, p25, p75 = [], [], [], []
            for i, (lo, hi) in enumerate(bins_of(axis)):
                vs, _ = in_bin(axis, i, fam + "_single")
                if not vs:
                    continue
                m, q1, q3, w1, w2 = quant(vs)
                cx.append((lo + hi) / 2 if axis != "units" else (lo + hi) / 2 + 0.5)
                med.append(m)
                p25.append(q1)
                p75.append(q3)
                NUM["cost_error"][axis].setdefault(fam, []).append({"bin": f"{lo:g}-{hi:g}", "n": len(vs), "median": round(m, 3), "p25": round(q1, 3),
                                                                   "p75": round(q3, 3), "best": round(w1, 3), "worst": round(w2, 3)})
            ax.fill_between(cx, p25, p75, color=COL[fam], alpha=0.17, linewidth=0, zorder=2)
            ax.plot(cx, med, color=COL[fam], marker="o", markersize=5.5, linewidth=2.6, zorder=3)
            ax.scatter([full[axis]], [fnum(fullrow, fam + "_single")], marker="D", s=75, color=COL[fam], edgecolor="black", linewidth=0.8, zorder=6)
        for c in cands:
            r = by_key[c["key"]]
            ax.scatter([r[axis]] * 3, [fnum(r, f + "_single") for f in FAMS], marker="*", s=170, color="white", edgecolor="black", linewidth=0.7, zorder=5)
        ax.set_yscale("log")
        ax.set_ylim(0.3, 45)
        ax.set_yticks([0.5, 1, 2, 5, 10, 20, 40])
        ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "40"])
        ax.set_xlabel(xlab(axis, label))
        ax.set_title({"units": "按测量单元数", "gpu_s": "按估算 GPU 时间", "real_s": "按真实端到端时间"}[axis])
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("留出联合 MAPE (%)：V1、V2、V3、V6 的均值")
    handles = [Line2D([], [], color=COL[f], marker="o", markersize=5.5, linewidth=2.6, label=NAME[f]) for f in FAMS]
    handles += [Line2D([], [], color=GREY, marker="o", markersize=5, linestyle="none", alpha=0.6, label="每种配置（三个模型的均值）"),
                Line2D([], [], color="black", marker="*", markerfacecolor="white", markersize=13, linestyle="none", label="内部验证选出的候选"),
                Line2D([], [], color=COL["tab"], marker="D", markeredgecolor="black", markersize=8, linestyle="none", label="完整校准（72 个单元）")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("校准成本 — 留出预测误差：线 = 该档全部合法配置的中位数，带 = P25–P75（2890 种有预测的联合配置；回顾性评价）", y=0.995)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(FIG / "fig1_cost_error.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------- 2. cost - regret
def fig_cost_regret():
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.4))
    NUM["cost_regret"] = {}
    for col, (axis, label) in enumerate(AXES):
        top, bot = axes[0, col], axes[1, col]
        edges = bins_of(axis)
        NUM["cost_regret"][axis] = {}
        for fam in FAMS:
            cx, zero, mean_r, max_r = [], [], [], []
            for i, (lo, hi) in enumerate(edges):
                vs, _ = in_bin(axis, i, fam + "_regret")
                if not vs:
                    continue
                hits, _ = in_bin(axis, i, fam + "_sel2")
                cx.append((lo + hi) / 2)
                zero.append(100.0 * sum(h == 8 for h in hits) / len(hits))
                mean_r.append(float(np.mean(vs)))
                max_r.append(max(vs))
                NUM["cost_regret"][axis].setdefault(fam, []).append({"bin": f"{lo:g}-{hi:g}", "n": len(vs), "zero_regret_pct": round(zero[-1], 1),
                                                                     "mean": round(mean_r[-1], 3), "max": round(max_r[-1], 3)})
            top.plot(cx, zero, color=COL[fam], marker="o", markersize=5.5, linewidth=2.6, label=NAME[fam])
            w = (edges[1][0] - edges[0][0]) / 8.0
            bot.bar(np.array(cx) + (FAMS.index(fam) - 1) * w, max_r, width=w * 0.9, color=COL[fam], alpha=0.85, linewidth=0)
            bot.plot(cx, mean_r, color=COL[fam], marker="o", markersize=5, linewidth=2.0, linestyle="--", label=NAME[fam])
        for ax in (top, bot):
            ax.set_xlabel(xlab(axis, label))
            ax.grid(axis="y", color="#e3e3e3", linewidth=0.8)
            ax.set_axisbelow(True)
        top.set_ylim(0, 104)
        top.set_title({"units": "按测量单元数", "gpu_s": "按估算 GPU 时间", "real_s": "按真实端到端时间"}[axis])
        bot.set_ylim(0, 10.5)
    axes[0, 0].set_ylabel("SEL-2 选择 8/8 全对的配置比例 (%)")
    axes[1, 0].set_ylabel("SEL-2 Regret（实测 ms / 块）")
    fig.legend(handles=[Line2D([], [], color=COL[f], marker="o", markersize=5.5, linewidth=2.6, label=NAME[f]) for f in FAMS]
               + [Line2D([], [], color="#444444", linewidth=8, alpha=0.85, label="下排柱：该档最差的配置"), Line2D([], [], color="#444444", marker="o", markersize=5, linewidth=2.0, linestyle="--", label="下排虚线：该档均值")],
               loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("校准成本 — 决策质量（上：八个决策块全对的配置比例；下：Regret；回顾性评价）", y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(FIG / "fig2_cost_regret.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------- 3. cost - the largest underestimation
def fig_cost_maxunder():
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.4))
    NUM["cost_max_under"] = {}
    for col, (axis, label) in enumerate(AXES):
        NUM["cost_max_under"][axis] = {}
        for row, (src, title, ylab) in enumerate(((mu_single, "单块的四个层级 V1、V2、V3、V6", "最大低估 (ms)"),
                                                  (mu_all, "全部八个层级（含整链归还）", "最大低估 (ms)"))):
            ax = axes[row, col]
            for fam in FAMS:
                cx, med, worst = [], [], []
                for i, (lo, hi) in enumerate(bins_of(axis)):
                    vs = [src[r["key"], fam] for r in cfgs if bin_index(axis, r[axis]) == i and (r["key"], fam) in src]
                    if not vs:
                        continue
                    cx.append((lo + hi) / 2)
                    med.append(float(np.median(vs)))
                    worst.append(max(vs))
                    NUM["cost_max_under"][axis].setdefault(fam, {}).setdefault("single" if row == 0 else "all", []).append(
                        {"bin": f"{lo:g}-{hi:g}", "n": len(vs), "median": round(med[-1], 2), "worst": round(worst[-1], 2)})
                ax.plot(cx, med, color=COL[fam], marker="o", markersize=5.5, linewidth=2.6, label=NAME[fam])
                ax.plot(cx, worst, color=COL[fam], marker="x", markersize=7, linewidth=1.2, linestyle=":", alpha=0.9)
                ax.scatter([full[axis]], [src[fullrow["key"], fam]], marker="D", s=75, color=COL[fam], edgecolor="black", linewidth=0.8, zorder=6)
            ax.set_xlabel(xlab(axis, label))
            ax.set_ylabel(ylab)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#e3e3e3", linewidth=0.8)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title({"units": "按测量单元数", "gpu_s": "按估算 GPU 时间", "real_s": "按真实端到端时间"}[axis] + f"\n{title}")
            else:
                ax.text(0.98, 0.05, title, transform=ax.transAxes, fontsize=12.5, color=SUB, va="bottom", ha="right")
    fig.legend(handles=[Line2D([], [], color=COL[f], marker="o", markersize=5.5, linewidth=2.6, label=NAME[f]) for f in FAMS]
               + [Line2D([], [], color="#444444", marker="x", markersize=7, linewidth=1.2, linestyle=":", label="× 与点线：该档最差的配置"),
                  Line2D([], [], color=COL["tab"], marker="D", markeredgecolor="black", markersize=8, linestyle="none", label="完整校准（72 个单元）")],
               loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("校准成本 — 最大低估误差：线 = 中位数，× = 最差（低估 = 实测 − 预测；回顾性评价）", y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(FIG / "fig3_cost_maxunder.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------- 4. the three one-factor experiments
def tagged(tag):
    return [r for r in allrows if tag in r["tags"].split("+")]


CAT = {"one 2-layer": "1 个两层块", "one 3-layer": "1 个三层块", "one of each": "两类各 1 个", "full": "完整 5 个 PG 块"}


def boxpanel(ax, groups, values, xticks, title, unit_note, colour_by_model=True, log=True):
    w = 0.26
    for fi, fam in enumerate(FAMS):
        pos, data = [], []
        for gi, g in enumerate(groups):
            vs = [v for v in values(gi, fam) if v is not None]
            if vs:
                pos.append(gi + (fi - 1) * w)
                data.append(vs)
        if not data:
            continue
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=True, whis=1.5, manage_ticks=False,
                        medianprops={"color": "black", "linewidth": 1.6}, whiskerprops={"color": "#555555", "linewidth": 1.0},
                        capprops={"color": "#555555", "linewidth": 1.0}, flierprops={"marker": ".", "markersize": 3.5, "markerfacecolor": COL[fam],
                                                                                    "markeredgecolor": COL[fam], "alpha": 0.6})
        for patch in bp["boxes"]:
            patch.set_facecolor(COL[fam])
            patch.set_alpha(0.75)
            patch.set_edgecolor("#444444")
            patch.set_linewidth(0.8)
    if log:
        ax.set_yscale("log")
        ax.set_yticks([0.3, 0.5, 1, 2, 5, 10, 20])
        ax.set_yticklabels(["0.3", "0.5", "1", "2", "5", "10", "20"])
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(xticks, fontsize=11)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_title(title)
    ax.grid(axis="y", color="#e3e3e3", linewidth=0.8)
    ax.set_axisbelow(True)
    if unit_note:
        ax.text(0.02, 0.03, unit_note, transform=ax.transAxes, fontsize=11.5, color=SUB, va="bottom")


def fig_e3_e4_e5():
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 6.6))
    NUM["e3"], NUM["e4"], NUM["e5"] = {}, {}, {}
    full_v = [fnum(fullrow, f + "_single") for f in FAMS]
    for ax in axes:
        for v in full_v:
            ax.axhline(v, color=GREY, linewidth=0.9, linestyle="--", zorder=0)
        ax.set_ylim(0.25, 25)
        ax.set_ylabel("留出联合 MAPE (%)：V1、V2、V3、V6 的均值")
    # E3
    rows = tagged("E3")
    groups = [3, 4, 5, 6]
    ticks = []
    for n in groups:
        cs = [r for r in rows if int(r["nS"]) == n]
        k = sum(r["solo_ok"] == "False" for r in cs)
        ticks.append(f"|S| = {n}\n{float(cs[0]['units']):.0f} 单元\n{len(cs)} 种" + (f"\n{k} 种无预测" if k else ""))
    boxpanel(axes[0], groups, lambda gi, fam: [fnum(r, fam + "_single") for r in rows if int(r["nS"]) == groups[gi]], ticks, "E3 独占配额子集（配对与子块完整）", None)
    for n in groups:
        cs = [r for r in rows if int(r["nS"]) == n and all(fnum(r, f + "_single") is not None for f in FAMS)]
        NUM["e3"][n] = {fam: [round(x, 3) if x is not None else None for x in quant([fnum(r, fam + "_single") for r in cs])] for fam in FAMS}
        NUM["e3"][n]["n"], NUM["e3"][n]["no_prediction"] = len(cs), sum(r["solo_ok"] == "False" for r in rows if int(r["nS"]) == n)
    # E4
    rows = tagged("E4")
    groups = [1, 2, 3, 4, 5]
    ticks = []
    for n in groups:
        cs = [r for r in rows if int(r["nP"]) == n]
        k = sum(r["fit_abs"] == "no" for r in cs)
        ticks.append(f"|P| = {n}\n{float(cs[0]['units']):.0f} 单元\n" + (f"{len(cs)} 种，仅 tab" if k == len(cs) else (f"{len(cs)} 种，{k} 种仅 tab" if k else f"{len(cs)} 种")))
    boxpanel(axes[1], groups, lambda gi, fam: [fnum(r, fam + "_single") for r in rows if int(r["nP"]) == groups[gi]], ticks, "E4 配对配额子集（独占与子块完整）", None)
    for n in groups:
        NUM["e4"][n] = {fam: [round(x, 3) if x is not None else None for x in quant([fnum(r, fam + "_single") for r in rows if int(r["nP"]) == n])] for fam in FAMS}
    # E5
    rows = tagged("E5")
    groups = list(CAT)
    boxpanel(axes[2], groups, lambda gi, fam: [fnum(r, fam + "_single") for r in rows if r["block_category"] == groups[gi]],
             [f"{CAT[g]}\n{float(rows_units(g)):.0f} 单元\n{sum(r['block_category'] == g for r in rows)} 种" for g in groups], "E5 子块集合（配额完整，SigLIP 始终保留）", None)
    for g in groups:
        cs = [r for r in rows if r["block_category"] == g]
        NUM["e5"][g] = {fam: [round(x, 3) if x is not None else None for x in quant([fnum(r, fam + "_single") for r in cs])] for fam in FAMS}
        NUM["e5"][g]["units"], NUM["e5"][g]["n"] = cs[0]["units"], len(cs)
    fig.legend(handles=[Line2D([], [], color=COL[f], linewidth=8, alpha=0.75, label=NAME[f]) for f in FAMS]
               + [Line2D([], [], color=GREY, linewidth=0.9, linestyle="--", label="完整校准（72 个单元）的各模型值")], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("三个单因素实验：留出预测误差随校准子集的变化（箱 = P25–P75，须 = 1.5 IQR；回顾性评价）", y=0.995)
    fig.tight_layout(rect=(0, 0.055, 1, 0.95))
    fig.savefig(FIG / "fig4_e3_e4_e5.png", dpi=200)
    plt.close(fig)


def rows_units(category):
    return next(r["units"] for r in tagged("E5") if r["block_category"] == category)


# --------------------------------------------------------------------- 5. E3's solo curves on the held-out solo rows
def fig_e3_solo():
    solo = {}
    for r in csv.DictReader((OUT / "heldout/solo.csv").open()):
        solo[r["key"], r["level"], r["cls"]] = r
    rows = [r for r in csv.DictReader((OUT / "internal.csv").open()) if "E3" in r["tags"].split("+")]
    specs = [("expert", "V1s", "Expert", "3、5 TPC"), ("sig", "V1s", "SigLIP", "3、5 TPC"), ("pg", "V2s", "PG（每层）", "pg5/pg6，1–8 TPC")]
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.6))
    NUM["e3_solo"] = {}
    for ax, (cls, lev, name, note) in zip(axes, specs):
        have = [r for r in rows if (r["key"], lev, cls) in solo]
        fv = float(solo[fullrow["key"], lev, cls]["mape"])
        ax.axhline(fv, color=ALARM, linewidth=1.2, linestyle="--", zorder=0)
        groups = [3, 4, 5]
        data = [[float(solo[r["key"], lev, cls]["mape"]) for r in have if int(r["nS"]) == n] for n in groups]
        bp = ax.boxplot(data, positions=range(3), widths=0.5, patch_artist=True, showfliers=True, whis=1.5, medianprops={"color": "black", "linewidth": 1.6},
                        whiskerprops={"color": "#555555"}, capprops={"color": "#555555"}, flierprops={"marker": ".", "markersize": 4, "markerfacecolor": "#4e79a7", "markeredgecolor": "#4e79a7"})
        for patch in bp["boxes"]:
            patch.set_facecolor("#9ecae1")
            patch.set_edgecolor("#444444")
        under = max(float(solo[r["key"], l, cls]["max_under"]) for r in have for l, _ in (("V1s", 0), ("V2s", 0), ("V3s", 0)) if (r["key"], l, cls) in solo)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"|S| = {n}\n{len(d)} 种" for n, d in zip(groups, data)])
        ax.set_title(f"{name}：{note}")
        ax.text(0.02, 0.96, f"留出独占行上最大低估 {under:.2f} ms/单元\n完整校准（6 个配额）本身 {fv:.2f} %", transform=ax.transAxes, va="top", fontsize=12, color=SUB)
        ax.set_ylabel("留出独占时间 MAPE (%)")
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.8)
        ax.set_axisbelow(True)
        NUM["e3_solo"][cls] = {"full_mape": fv, "worst_max_under": under, "by_nS": {str(n): [round(x, 3) for x in quant(d)] for n, d in zip(groups, data)}}
    fig.suptitle("E3：只用 3–5 个配额拟合的 A2 曲线，在留出独占行上的误差（37 种曲线合理的子集；回顾性评价）", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "fig5_e3_solo_curves.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------- 6. the candidates, level by level
def fig_candidates():
    """The five candidates and the full configuration, level by level; beside every heat map an axis of its own carries the decisions."""
    list_ = cands + [{"bin": "ref", "key": fullrow["key"], "units": fullrow["units"]}]
    cols = LEV + ["single"]
    share = lambda c: float(c["units"]) / full["units"]  # noqa: E731
    ylabels = [("完整校准" if c["bin"] == "ref" else f"候选 {float(c['units']):.0f} 单元（{100 * share(c):.0f}%）")
               + "\n" + "  ".join(f"{k}{by_key[c['key']][k]}" for k in ("S", "P")) + "  B" + by_key[c["key"]]["B"].replace("pg", "").replace(",", "") for c in list_]
    fig = plt.figure(figsize=(19.4, 6.4))
    gs = fig.add_gridspec(1, 6, width_ratios=[3, 1.2, 3, 1.2, 3, 1.2], wspace=0.05)
    NUM["candidates"] = {}
    for m, fam in enumerate(FAMS):
        ax, tx = fig.add_subplot(gs[0, 2 * m]), fig.add_subplot(gs[0, 2 * m + 1])
        mat = np.array([[fnum(by_key[c["key"]], fam + "_" + lev) for lev in cols] for c in list_], dtype=float)
        NUM["candidates"][fam] = {str(c["units"]): [round(float(v), 3) for v in row] for c, row in zip(list_, mat)}
        ax.imshow(mat, cmap="YlOrRd", norm=LogNorm(vmin=0.15, vmax=20), aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(list_)))
        ax.set_yticklabels(ylabels if m == 0 else [""] * len(list_), fontsize=12)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(["V1", "V2", "V3", "V6", "两块\n固定", "整链\n固定", "两块\n归还", "整链\n归还", "single"], fontsize=11.5)
        ax.tick_params(length=0)
        ax.set_title(f"{NAME[fam]}：联合 MAPE (%)")
        tx.set_xlim(0, 2)
        tx.set_ylim(len(list_) - 0.5, -0.5)
        tx.axis("off")
        tx.set_title("SEL-2 / Regret ms")
        for i, c in enumerate(list_):
            d = by_key[c["key"]]
            for j in range(len(cols)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=11, color="black" if mat[i, j] < 8 else "white")
            bad = d[fam + "_sel2"] != "8" or fnum(d, fam + "_regret") > 0.5
            tx.text(0.5, i, f"{d[fam + '_sel2']}/8", ha="center", va="center", fontsize=12.5, color=ALARM if bad else INK, fontweight="semibold" if bad else "normal")
            tx.text(1.5, i, f"{fnum(d, fam + '_regret'):.2f} / {fnum(d, fam + '_regret_max'):.2f}", ha="center", va="center", fontsize=12.5, color=ALARM if bad else INK,
                    fontweight="semibold" if bad else "normal")
    fig.suptitle("内部验证选出的候选与完整校准：各留出层级上的误差（候选在读留出集之前由内部验证选定；回顾性评价）\n"
                 "SEL-2 = 八个决策块中模型选择与实测规则一致的数量；Regret = 均值 / 最大（实测 ms）；红色 = 有一块选错", y=0.985)
    fig.subplots_adjust(left=0.145, right=0.975, top=0.8, bottom=0.11)
    NUM["candidate_rows"] = ylabels
    fig.savefig(FIG / "fig6_candidates.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------- 7. the three cost axes against each other
def fig_cost_axes():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.6))
    pairs = [("units", "gpu_s"), ("units", "real_s"), ("gpu_s", "real_s")]
    labels = dict(AXES)
    for ax, (a, b) in zip(axes, pairs):
        ax.scatter([r[a] for r in cfgs], [r[b] for r in cfgs], s=6, color=GREY, alpha=0.4, linewidths=0)
        ax.plot([0, full[a]], [0, full[b]], color=ALARM, linewidth=1.2, linestyle="--", zorder=0)
        for c in cands:
            r = by_key[c["key"]]
            ax.scatter([r[a]], [r[b]], marker="*", s=190, color="white", edgecolor="black", linewidth=0.7, zorder=5)
        ax.scatter([full[a]], [full[b]], marker="D", s=80, color="#4e79a7", edgecolor="black", linewidth=0.8, zorder=6)
        ax.set_xlabel(f"{labels[a]}（完整校准 = {full[a]:.0f}）")
        ax.set_ylabel(f"{labels[b]}（完整校准 = {full[b]:.0f}）")
        ax.grid(color="#e3e3e3", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_title("单元数 与 估算 GPU 时间")
    axes[1].set_title("单元数 与 真实端到端时间")
    axes[2].set_title("估算 GPU 时间 与 真实端到端时间")
    lo = min(r["real_s"] for r in cfgs)
    axes[1].text(0.97, 0.04, f"虚线 = 与单元数成正比\n最便宜的合法配置仍需 {lo:.0f} s：\n每个窗口的固定开销（独占 42.3 s，配对 106.1 s）\n与单元数无关", transform=axes[1].transAxes,
                 va="bottom", ha="right", fontsize=12, color=SUB)
    axes[2].legend(handles=[Line2D([], [], color=GREY, marker="o", markersize=5, linestyle="none", alpha=0.6, label="每种合法配置"),
                            Line2D([], [], color="black", marker="*", markerfacecolor="white", markersize=13, linestyle="none", label="内部验证选出的候选"),
                            Line2D([], [], color="#4e79a7", marker="D", markeredgecolor="black", markersize=8, linestyle="none", label="完整校准")],
                   loc="lower right", frameon=False)
    n_bad = sum(r["solo_ok"] == "False" for r in cfgs)
    fig.suptitle(f"三条成本轴：{len(cfgs)} 种联合合法配置（其中 {n_bad} 种的 A2 曲线不合理、无预测，图中仍计成本）", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "fig7_cost_axes.png", dpi=200)
    plt.close(fig)
    NUM["cost_axes"] = {"min_real_s_legal": lo, "min_units_legal": min(r["units"] for r in cfgs), "min_gpu_s_legal": min(r["gpu_s"] for r in cfgs)}


if __name__ == "__main__":
    fig_cost_error()
    fig_cost_regret()
    fig_cost_maxunder()
    fig_e3_e4_e5()
    fig_e3_solo()
    fig_candidates()
    fig_cost_axes()
    (FIG / "numbers.json").write_text(json.dumps(NUM, indent=1, ensure_ascii=False) + "\n")
    print("written", sorted(p.name for p in FIG.glob("*.png")))
