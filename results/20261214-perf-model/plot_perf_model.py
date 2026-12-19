#!/usr/bin/env python3
"""Figures of the performance-model record (results/20261214-perf-model/out/figures): colour PNG + PDF from the saved
CSV/JSON records only — nothing here fits or selects anything.

    ~/miniforge3/envs/pytorch/bin/python -W error::UserWarning plot_perf_model.py

fig1 独占曲线: the measured solo points (train quotas filled, held-out hollow) and the three forms + the roofline
fig2 留出格: predicted against measured joint completion, V1 / V2 / V3, one colour per model
fig3 决策: each sub-block's measured joints over serial and the co-run quotas, the selected model's prediction, the plans' sums
fig4 系统级: the replay windows' mean service demand and t_publish, predicted against measured
fig5 训练留一 vs 留出: joint MAPE of every model on the train quotas left out one by one and on V1–V3
fig6 V6 盲测: only once out/v6/v6_results.csv exists (after the board's measurement)
"""
import csv
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import perf_models as pm  # noqa: E402

OUT = HERE / "out"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams["font.family"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10
COLORS = {"M0a": "#9467bd", "M0b": "#8c564b", "M1a-abs": "#d62728", "M1a-lin": "#ff7f0e", "M1a-tab": "#e377c2", "M1b": "#2ca02c", "M2": "#1f77b4"}
MARK = {"M0a": "s", "M0b": "v", "M1a-abs": "o", "M1a-lin": "^", "M1a-tab": "D", "M1b": "P", "M2": "X"}
MODELS = list(COLORS)
SCHEME_COLORS = {"S": "#6e6e6e", "F": "#1f77b4", "SEL-1": "#2ca02c", "SEL-2": "#d62728", "Return": "#9467bd", "Dual": "#aaaaaa"}
params = json.loads((OUT / "model_params.json").read_text())
selrec = json.loads((OUT / "model_selection.json").read_text())
SEL = selrec["m1a_selected"]
LEVELS = ["V1", "V2", "V3"]
LEVEL_TITLE = {"V1": "V1 未见配额 (3、5 TPC)", "V2": "V2 未见层位置 (pg5、pg6)", "V3": "V3 未见粒度 (4–7 层)"}


def read(name):
    with open(OUT / name, newline="") as f:
        return list(csv.DictReader(f))


def f(x):
    return float(x)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=150)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def fig1():
    ds = HERE.parent / "20261214-perf-model-dataset"
    rows = list(csv.DictReader(open(ds / "solo_observations.csv")))
    cls_of = {"expert": "expert", "SigLIP": "sig", "PG_2L": "pg", "PG_3L": "pg", "PG_6L": "pg"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    for ax, cls, title in zip(axes, ("expert", "sig", "pg"), ("Expert（每步）", "SigLIP", "PaliGemma（每层）")):
        for r in rows:
            if cls_of[r["block_kind"] if r["component"] == "vlm" else "expert"] != cls:
                continue
            t = f(r["solo_ms_p50"]) / (int(r["layers"]) if cls == "pg" else 1)
            role = r["split_role"]
            if role == "train_core":
                ax.plot(int(r["tpcs"]), t, "o", ms=7, mfc="#222222", mec="#222222")
            elif role == "val_unseen_quota":
                ax.plot(int(r["tpcs"]), t, "o", ms=8, mfc="white", mec="#1f77b4", mew=1.8)
            elif role == "val_k8_unseen_block":
                ax.plot(int(r["tpcs"]), t, "s", ms=7, mfc="white", mec="#2ca02c", mew=1.8)
            else:
                ax.plot(int(r["tpcs"]), t, "x", ms=7, color="#d62728", mew=1.8)
        qs = [1 + 0.05 * i for i in range(141)]
        a2 = params["all_solo_forms"]["A2"][cls]
        a1 = params["all_solo_forms"]["A1"][cls]
        ax.plot(qs, [a2[0] / q + a2[1] + a2[2] / q ** 2 for q in qs], color="#d62728", lw=2.2, label="A2（选中）a/q + b + c/q²")
        ax.plot(qs, [a1[0] / q + a1[1] for q in qs], color="#ff7f0e", lw=1.4, ls="--", label="A1  a/q + b")
        ax.plot(qs, [pm.ROOF8[cls] * 8 / q for q in qs], color="#9467bd", lw=1.4, ls=":", label="静态 Roofline  (8/q)·常数")
        ax.set_xscale("log", base=2)
        ax.set_xticks(range(1, 9))
        ax.set_xticklabels(str(q) for q in range(1, 9))
        ax.set_xlim(0.85, 8.8)
        ax.set_title(title)
        ax.set_xlabel("TPC 数 q")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("独占时间 (ms)")
    handles = [plt.Line2D([], [], marker="o", ls="", color="#222222", ms=7, label="训练配额（实测）"),
               plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#1f77b4", mew=1.8, ms=8, label="V1：q = 3、5（实测）"),
               plt.Line2D([], [], marker="s", ls="", mfc="white", mec="#2ca02c", mew=1.8, ms=7, label="V2：pg5、pg6（实测）"),
               plt.Line2D([], [], marker="x", ls="", color="#d62728", mew=1.8, ms=7, label="V3：6 层块（实测）")]
    axes[1].legend(handles=handles + axes[1].get_legend_handles_labels()[0],
                   labels=[h.get_label() for h in handles] + axes[1].get_legend_handles_labels()[1], fontsize=8.5, loc="upper right")
    save(fig, "fig1_solo_curves")


def fig2():
    rows = read("validation/cat1_pairs.csv")
    summ = read("validation/cat1_pair_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
    for ax, lv in zip(axes, LEVELS):
        g = [r for r in rows if r["level"] == lv and r["mode"] == "fixed"]
        xs = [f(r["tj"]) for r in g]
        lo, hi = min(xs), max(xs)
        if lv == "V2":
            lo, hi = 140, 560
        else:
            pad = 0.12 * (hi - lo)
            lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color="#555555", lw=1.0)
        for name in MODELS:
            gg = [r for r in g if r["model"] == name]
            ax.scatter([f(r["tj"]) for r in gg], [f(r["tj_pred"]) for r in gg], s=46, marker=MARK[name], color=COLORS[name],
                       edgecolors="black" if name == SEL else None, linewidths=1.4 if name == SEL else None,
                       label=name + ("（选中）" if name == SEL else ""), zorder=3 if name == SEL else 2, alpha=0.9)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        m = {r["model"]: r for r in summ if r["level"] == lv and r["subset"] == "co-run"}
        txt = "joint MAPE:\n" + "\n".join(f"{n} {f(m[n]['tj_mape']):.2f} %" for n in MODELS)
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.6,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.95))
        ax.set_title(f"{LEVEL_TITLE[lv]}   n = {len({r['id'] for r in g})} 格")
        ax.set_xlabel("实测 joint 中位数 (ms)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("预测 joint (ms)")
    axes[0].legend(fontsize=8.8, loc="lower right")
    save(fig, "fig2_heldout_pairs")


def fig3():
    dec = read("validation/cat2_decisions.csv")
    dsum = read("validation/cat2_summary.csv")
    blocks = ["siglip", "pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6"]
    meas = {r["block"]: r for r in dec if r["model"] == "measured"}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(17.5, 5.0), constrained_layout=True, width_ratios=[2.5, 1])
    step = 9.6
    for i, b in enumerate(blocks):
        r = meas[b]
        x0 = step * i
        js = [f(r[f"q{q}"]) for q in range(1, 8)]
        ax.plot([x0 + q for q in range(1, 8)], js, "-", color="#999999", lw=1.3, zorder=2)
        ax.scatter([x0 + q for q in range(1, 8)], js, s=26, color="#222222", zorder=3, label="实测（各配额）" if i == 0 else None)
        for name, ls, lw in ((SEL, "-", 1.8), ("M1a-tab", "--", 1.3)):
            m = next(x for x in dec if x["model"] == name and x["block"] == b)
            ax.plot([x0 + q for q in range(1, 8)], [f(m[f"q{q}"]) for q in range(1, 8)], ls, color=COLORS[name], lw=lw, zorder=4,
                    label=f"{name} 预测" if i == 0 else None)
        ax.plot([x0 + 0.5], [f(r["serial"])], "_", ms=22, mew=3, color="#6e6e6e", label="实测串行（该格左侧）" if i == 0 else None)
        ch = int(r["SEL-2"])
        ax.scatter([x0 + ch], [js[ch - 1]], s=170, facecolors="none", edgecolors="#d62728", linewidths=2.2, zorder=5,
                   label="实测 SEL-2 所选" if i == 0 else None)
    ax.set_xticks([step * i + 4 for i in range(8)])
    ax.set_xticklabels(["SigLIP", "pg0 (3层)", "pg1 (2层)", "pg2 (3层)", "pg3 (2层)", "pg4 (3层)", "pg5 (2层)", "pg6 (3层)"], fontsize=9.5)
    ax.set_xlim(0.0, step * 7 + 7.8)
    ax.set_ylim(140, 250)
    ax.set_ylabel("joint 中位数 (ms)")
    ax.set_title("每个子块：串行与 1–7 TPC 共执行的 joint（纵轴截到 250 ms）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5, frameon=False)
    s = {r["model"]: r for r in dsum if r["set"] == "all"}
    m = s["M1a-abs"]
    names = ["S", "Dual", "F", "SEL-1", "SEL-2"]
    measured = [f(m["S_sum_meas"]), f(m["meas_Dual_sum"]), f(m["F_sum_meas"]), f(s["M1a-abs"]["SEL-1_sum_meas"]) if False else None, f(m["meas_SEL2_sum"])]
    meas_all = {r["scheme"] + "|" + r["policy"]: r["demand_meas"] for r in []}
    # SEL-1's measured sum: the measured plan's own cells
    sel1 = sum(f(meas[b]["q2"] if meas[b]["SEL-1"] != "serial" else meas[b]["serial"]) for b in blocks)
    measured[3] = sel1
    xs = range(len(names))
    ax2.bar(xs, measured, color=[SCHEME_COLORS[n] for n in names], alpha=0.85, label="实测（所选各格之和，按方案着色）")
    pred = [f(m["S_sum_pred"]), None, f(m["F_sum_pred"]), f(m["SEL-1_sum_pred"]), f(m["SEL-2_sum_pred"])]
    ax2.scatter([x for x, p in zip(xs, pred) if p is not None], [p for p in pred if p is not None], marker="D", s=52, color="#222222",
                zorder=4, label=f"{SEL}（选中）预测")
    for x, v in zip(xs, measured):
        ax2.text(x, v + 1.5, f"{v:.1f}", ha="center", fontsize=8.8)
    ax2.set_xticks(list(xs))
    ax2.set_xticklabels(["S 串行", "Dual", "F 2/6", "SEL-1", "SEL-2"])
    ax2.set_ylim(1240, 1350)
    ax2.set_ylabel("一个刷新的 Σjoint (ms，8 个子块)")
    ax2.set_title("各方案的 Σjoint：实测与选中模型的预测（菱形）")
    ax2.grid(alpha=0.3, axis="y")
    ax2.legend(fontsize=8.6, loc="upper right")
    save(fig, "fig3_decisions")


def fig4():
    rows = read("validation/v5_replay.csv")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    g = [r for r in rows if r["model"] == SEL]
    for sch in ("S", "F", "SEL-1", "SEL-2", "Return"):
        gg = [r for r in g if r["scheme"] == sch]
        ax.scatter([f(r["demand_meas"]) for r in gg], [f(r["demand_pred"]) for r in gg], s=46, color=SCHEME_COLORS[sch],
                   label={"S": "S 串行", "F": "F 固定 2/6（含 1/7…7/1 配额扫描）", "SEL-1": "SEL-1", "SEL-2": "SEL-2", "Return": "Return 2/6"}[sch], zorder=3)
    lo, hi = 150, 175
    ax.plot([lo, hi], [lo, hi], color="#555555", lw=1.0)
    ax.axvline(160, color="#b22222", lw=1.0, ls="--")
    ax.axhline(160, color="#b22222", lw=1.0, ls="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    err = [f(r["demand_pred"]) - f(r["demand_meas"]) for r in g]
    ax.text(0.03, 0.97, f"{SEL}（选中）\n偏差 {sum(err) / len(err):+.2f} ms\n|误差| 最大 {max(abs(e) for e in err):.2f} ms\n虚线：D = 160 ms",
            transform=ax.transAxes, va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc"))
    ax.set_xlabel("实测：刷新忙时 / 子块数 (ms)")
    ax.set_ylabel("预测：所选各格 joint 之和 / 子块数 (ms)")
    out_of = [r for r in g if not 150 <= f(r["demand_meas"]) <= 175]
    ax.set_title(f"回放窗口的平均服务需求（{SEL}；图内 {len(g) - len(out_of)} 个窗口）")
    if out_of:
        ax.text(0.03, 0.60, f"另有 {len(out_of)} 个配额扫描窗口（5/3–7/1）在轴外，\n误差 {min(f(r['demand_pred']) - f(r['demand_meas']) for r in out_of):+.1f} … "
                f"{max(f(r['demand_pred']) - f(r['demand_meas']) for r in out_of):+.1f} ms\n同一方案的窗口预测值相同", transform=ax.transAxes, va="top", fontsize=8.6,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc"))
    ax.set_xlabel("实测：刷新忙时 / 子块数 (ms)")
    ax.set_ylabel("预测：所选各格 joint 之和 / 子块数 (ms)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.4, loc="lower right")
    b = [r for r in g if f(r["slope"]) <= 1.0]
    for sch in ("S", "F", "SEL-1", "SEL-2", "Return"):
        gg = [r for r in b if r["scheme"] == sch]
        ax2.scatter([f(r["tpub_meas"]) for r in gg], [f(r["tpub_pred"]) for r in gg], s=46, color=SCHEME_COLORS[sch], zorder=3)
    lo2, hi2 = 1190, 1450
    ax2.plot([lo2, hi2], [lo2, hi2], color="#555555", lw=1.0)
    ax2.set_xlim(lo2, hi2)
    ax2.set_ylim(lo2, hi2)
    ax2.set_aspect("equal")
    e2 = [f(r["tpub_pred"]) - f(r["tpub_meas"]) for r in b]
    ax2.text(0.03, 0.97, f"有界窗口 {len(b)} 个\nMAE {sum(abs(e) for e in e2) / len(e2):.2f} ms（{100 * sum(abs(e) for e in e2) / len(e2) / 1300:.2f} %）\n最大低估 {max(-e for e in e2):+.2f} ms",
             transform=ax2.transAxes, va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc"))
    ax2.set_xlabel("实测 §7.2 t_publish 中位数 (ms)")
    ax2.set_ylabel("预测 7P + 末块 T_V + 0.85 ms (ms)")
    ax2.set_title("完整 KV 发布时间（只画积压不增长的窗口）")
    ax2.grid(alpha=0.3)
    save(fig, "fig4_replay_windows")


def fig5():
    summ = read("validation/cat1_pair_summary.csv")
    names = ["M0b", "M1a-abs", "M1a-lin", "M1a-tab", "M1b", "M2"]
    cv = {n: selrec["stage_b_loqo"][n]["mapes"]["tj"] for n in names if n in selrec["stage_b_loqo"]}
    res = read("train_residuals.csv") if False else None
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    w = 0.2
    xs = range(len(names))
    train_fix = {n: next(r for r in summ if r["model"] == n and r["level"] == "train" and r["subset"] == "co-run")["tj_mape"] for n in names} \
        if any(r["level"] == "train" for r in summ) else {}
    series = [("训练配额留一（选择依据）", [cv.get(n) for n in names], "#222222")]
    for i, lv in enumerate(LEVELS):
        m = {r["model"]: r for r in summ if r["level"] == lv and r["subset"] == "co-run"}
        series.append(({"V1": "V1 未见配额", "V2": "V2 未见层位置", "V3": "V3 未见粒度"}[lv], [f(m[n]["tj_mape"]) if n in m else None for n in names],
                      ["#1f77b4", "#2ca02c", "#d62728"][i]))
    for i, (lab, vals, col) in enumerate(series):
        ax.bar([x + (i - 1.5) * w for x in xs], [v if v is not None else 0 for v in vals], width=w, color=col, label=lab, alpha=0.88)
        for x, v in zip(xs, vals):
            if v is not None:
                ax.text(x + (i - 1.5) * w, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, rotation=90)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([n + ("（选中）" if n == SEL else "") for n in names])
    ax.set_ylabel("joint MAPE (%)")
    ax.set_ylim(0, 16.5)
    ax.set_title("joint 的 MAPE：训练集按配额留一的交叉验证（选择依据）vs 三个留出层级")
    ax.text(0.5, 0.88, "各模型只在 train_core 上拟合；M0b 无 Stage B 参数，不参与选择", transform=ax.transAxes, ha="center", va="top", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc"))
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8.8, ncol=4, loc="upper center")
    save(fig, "fig5_train_cv_vs_heldout")


def fig6():
    path = OUT / "v6" / "v6_results.csv"
    if not path.exists():
        print("no out/v6/v6_results.csv yet: fig6 not drawn")
        return
    rows = list(csv.DictReader(open(path)))
    cfgs = []
    for r in rows:
        if r["config_id"] not in cfgs:
            cfgs.append(r["config_id"])
    meta = {c: next(r for r in rows if r["config_id"] == c) for c in cfgs}
    labels = [f"{meta[c]['layers']} 层\nVLM {meta[c]['vlm_tpcs']} / Expert {8 - int(meta[c]['vlm_tpcs'])}" for c in cfgs]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), constrained_layout=True, width_ratios=[1, 1.25])
    # left: the joint — the measured median with its p50 → p99 spread, and each model's frozen prediction
    for i, c in enumerate(cfgs):
        m = meta[c]
        ax.errorbar([i], [f(m["joint_meas"])], yerr=[[0.0], [f(m["joint_meas_p99"]) - f(m["joint_meas"])]], fmt="D", color="black", ms=9,
                    capsize=6, lw=1.6, zorder=5, label="实测 joint 中位数（须至 p99）" if i == 0 else None)
        for k, name in enumerate(MODELS):
            r = next(x for x in rows if x["config_id"] == c and x["model"] == name)
            ax.scatter([i + (k - 3) * 0.075], [f(r["joint_pred"])], marker=MARK[name], s=62, color=COLORS[name],
                       edgecolors="black" if name == SEL else None, linewidths=1.5 if name == SEL else None, zorder=6)
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlim(-0.6, len(cfgs) - 0.4)
    lo = min(f(meta[c]["joint_meas"]) for c in cfgs) - 12
    ax.set_ylim(lo, max(f(meta[c]["joint_meas"]) for c in cfgs) + 8)
    ax.set_ylabel("joint 完成时间 (ms)")
    ax.set_title("V6 盲测：joint 的预测（冻结在先）与实测")
    ax.grid(alpha=0.3, axis="y")
    hs = [plt.Line2D([], [], marker=MARK[n], ls="", color=COLORS[n], ms=9, mec="black" if n == SEL else None, mew=1.5,
                     label=n + ("（选中）" if n == SEL else "")) for n in MODELS]
    h0, l0 = ax.get_legend_handles_labels()
    ax.legend(handles=h0 + hs, fontsize=8.8, ncol=4, loc="upper left")
    # right: T_E and T_V of each cell — the measured pair as a black line, each model's pair as a coloured line
    for i, c in enumerate(cfgs):
        m = meta[c]
        ax2.plot([i - 0.06, i + 0.06], [f(m["te_meas"]), f(m["tv_meas"])], "-", color="black", lw=3.0, zorder=4,
                 label="实测：T_E — T_V" if i == 0 else None)
        ax2.scatter([i - 0.06], [f(m["te_meas"])], marker="D", color="black", s=46, zorder=5)
        ax2.scatter([i + 0.06], [f(m["tv_meas"])], marker="D", facecolors="white", edgecolors="black", linewidths=1.5, s=46, zorder=5)
        for k, name in enumerate(MODELS):
            r = next(x for x in rows if x["config_id"] == c and x["model"] == name)
            dx = (k - 3) * 0.052
            ax2.plot([i - 0.045 + dx, i + 0.045 + dx], [f(r["te_pred"]), f(r["tv_pred"])], "-", color=COLORS[name], lw=1.5, marker=MARK[name],
                     ms=6.5, alpha=0.95, zorder=3)
    ax2.set_xticks(range(len(cfgs)))
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_xlim(-0.6, len(cfgs) - 0.4)
    ax2.set_ylim(110, 222)
    ax2.set_ylabel("完成时间 (ms)")
    ax2.set_title("同上：Expert 完成 T_E 与 VLM 完成 T_V（实心 = T_E，空心 = T_V；彩色为各模型的预测）")
    ax2.grid(alpha=0.3, axis="y")
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(handles=h2[:1], fontsize=9, loc="upper left")
    save(fig, "fig6_v6_blind")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
