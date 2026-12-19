#!/usr/bin/env python3
"""The figures of the k = 3 short test (results/20261214-k3-feasibility), from the tables k3_table.py wrote and the
windows' per-period rows. One question a figure:

    k3_fig_periods   the main mark of every counted period, window by window, against the budget — do the periods
                     keep up, and where do they cross the line?
    k3_fig_slack     per kind of period, the slack left to the deadline (p50 and p99) — which period kind sits closest?
    k3_fig_refresh   the complete refresh time (t_publish) beside the user's table: serial k = 8, serial k = 6,
                     fixed k = 4, and k = 3 under C and D at 185 and 190 ms
    k3_fig_model     the frozen model's prediction against the replay, per kind of period and plan (M1a-abs, the
                     selected form, with M1a-lin, M1a-tab and M1b)

    ~/miniforge3/envs/pytorch/bin/python -W error::UserWarning plot_k3.py [batch folder]
"""
import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
FOLDER = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
plt.rcParams["font.family"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10
PLAN = {"C": "#1f77b4", "D": "#d62728"}                       # scheme C blue, scheme D red
MODEL = {"M1a-abs": "#d62728", "M1a-lin": "#ff7f0e", "M1a-tab": "#e377c2", "M1b": "#2ca02c"}
GREY, AMBER = "#6e6e6e", "#ffbf00"
KIND_LABEL = {"siglip+pg0": "SigLIP + 2 层", "pg1": "8 层（第 2–9 层）", "pg2": "8 层（第 10–17 层）"}
ORDER = [("C", 185), ("D", 185), ("D", 190), ("C", 190)]


def save(fig, name):
    fig.savefig(FOLDER / f"{name}.png", dpi=150)
    fig.savefig(FOLDER / f"{name}.pdf")
    plt.close(fig)
    print("wrote", FOLDER / f"{name}.png")


def rows(name):
    path = FOLDER / name
    return list(csv.DictReader(open(path))) if path.exists() else []


def fig_periods(windows):
    have = [w for w in windows]
    if not have:
        return
    fig, axes = plt.subplots(1, len(have), figsize=(3.6 * len(have), 3.6), sharey=True, squeeze=False)
    for ax, w in zip(axes[0], have):
        plan, budget = w["plan"], int(w["budget_ms"])
        periods = []
        for path in sorted(FOLDER.glob(f'{w["window"]}/periods_P*.csv')):
            periods += list(csv.DictReader(open(path)))
        x = [float(r["release_ms"]) / 1000.0 for r in periods]
        y = [float(r["period_response_wall_ms"]) for r in periods]
        ax.axhline(budget, color=GREY, lw=1.0, ls="--")
        ax.plot(x, y, ".", ms=3, color=PLAN[plan])
        late = [float(r["wake_late_ms"]) for r in periods]
        if max(late) > 1.0:      # a backlog of more than a ms: the periods' response with it added
            ax.plot(x, [a + b for a, b in zip(y, late)], ".", ms=3, color=AMBER, label="加上积压后的响应")
            ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.set_title(f'方案 {plan}，P = {budget} ms\n违约 {w["violations"]} / {w["periods"]}（{float(w["violation_pct"]):.1f} %）；自身超时 {w.get("viol_own", "—")} 个',
                     fontsize=8.5)      # 自身超时 = a period launched on time that still ran over; the rest of the violations were launched late
        ax.set_xlabel("时间（s，自第一个计费周期的释放起）")
        ax.set_ylim(budget - 14, max(budget + 14, 1.02 * max(a + b for a, b in zip(y, late))))
    axes[0][0].set_ylabel("每周期响应时间（ms，主指标）")
    fig.suptitle("k = 3：每个计费周期的响应时间与预算线（虚线）", fontsize=11)
    fig.tight_layout()
    save(fig, "k3_fig_periods")


def fig_slack(kinds):
    if not kinds:
        return
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    labels = list(KIND_LABEL)
    width = 0.8 / len(ORDER)
    for i, (plan, budget) in enumerate(ORDER):
        mine = [k for k in kinds if k["plan"] == plan and int(k["budget_ms"]) == budget]
        if not mine:
            continue
        xs, p50, p99 = [], [], []
        for k in mine:
            xs.append(labels.index(k["kind"]) + (i - (len(ORDER) - 1) / 2) * width)
            p50.append(budget - float(k["wall_p50_ms"]))
            p99.append(budget - float(k["wall_p99_ms"]))
        ax.bar(xs, p50, width=width * 0.92, color=PLAN[plan], alpha=0.35 if budget == 190 else 1.0, label=f"方案 {plan}，P = {budget} ms")
        ax.plot(xs, p99, "_", color="black", ms=14, mew=2)
        for x, v in zip(xs, p50):
            shown = 0.0 if abs(v) < 0.05 else v
            ax.text(x, v + (0.4 if v >= 0 else -0.4), f"{shown:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([KIND_LABEL[k] for k in labels])
    ax.set_ylabel("离截止的余量（ms）：预算 − 响应时间")
    ax.set_title("k = 3：各类周期的余量（柱 = p50，黑色短横 = p99；柱上的数字 = p50 余量）", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(axis="y", color="#e6e6e6")
    fig.tight_layout()
    save(fig, "k3_fig_slack")


def fig_refresh(windows):
    if not windows:
        return
    base = [("串行 k = 8", 1462.92, ""), ("优化串行 k = 6", 1083.10, ""), ("固定分区 2/6\nk = 4（方案 A）", 668.07, "")]
    have = {(w["plan"], int(w["budget_ms"])) for w in windows}
    bars = list(base)
    for plan, budget in ORDER:
        if (plan, budget) in have:
            w = next(x for x in windows if x["plan"] == plan and int(x["budget_ms"]) == budget)
            bars.append((f"k = 3 方案 {plan}\nP = {budget} ms", float(w["tpub_p50_ms"]),
                         f'{"零违约" if w["zero_violation"] == "True" else "违约 " + w["violations"]}'))
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    colors = [GREY, GREY, "#7f7f7f"] + [PLAN[b[0].split("方案 ")[1][0]] for b in bars[3:]]
    xs = range(len(bars))
    ax.bar(xs, [b[1] for b in bars], color=colors, width=0.62)
    for x, b in zip(xs, bars):
        ax.text(x, b[1] + 18, f"{b[1]:.1f} ms", ha="center", fontsize=9)
        if b[2]:
            ax.text(x, b[1] / 2, b[2], ha="center", va="center", color="white", fontsize=9)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([b[0] for b in bars], fontsize=9)
    ax.set_ylabel("完整刷新时间 t_publish（ms，中位数）")
    ax.set_ylim(0, 1650)
    ax.set_title("完整刷新时间：串行 k = 8、k = 6，固定分区 k = 4（185 ms），k = 3（185 / 190 ms）", fontsize=10)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "k3_fig_refresh")


def fig_model(model):
    if not model:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), squeeze=False)
    for ax, plan in zip(axes[0], ("C", "D")):
        mine = [m for m in model if m["plan"] == plan]
        if not mine:
            continue
        labels = list(KIND_LABEL)
        names = [m for m in MODEL if any(x["model"] == m for x in mine)]
        width = 0.8 / (len(names) + 1)
        for i, name in enumerate(names):
            xs, ys = [], []
            for kind in labels:
                vals = [float(x["joint_pred"]) for x in mine if x["kind"] == kind and x["model"] == name]
                if vals:
                    xs.append(labels.index(kind) + (i - len(names) / 2) * width)
                    ys.append(sum(vals) / len(vals))
            ax.plot(xs, ys, "o", ms=7, color=MODEL[name], label=name)
        xs, ys = [], []
        for kind in labels:
            vals = [float(x["joint_meas"]) for x in mine if x["kind"] == kind]
            if vals:
                xs.append(labels.index(kind))
                ys.append(sum(vals) / len(vals))
        ax.plot(xs, ys, "_", color="black", ms=26, mew=2.5, label="实测（周期中位数）")
        for x, y in zip(xs, ys):
            ax.text(x + 0.06, y + 0.6, f"{y:.2f}", fontsize=8)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([KIND_LABEL[k] for k in labels], fontsize=9)
        ax.set_ylim(160, 198)
        ax.set_title(f"方案 {plan}：各类周期的联合完成时间", fontsize=10)
        ax.set_ylabel("ms（事件的周期；两档预算的窗口取平均）")
        ax.grid(axis="y", color="#e6e6e6")
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.suptitle("k = 3：冻结的模型预测（点）与实测（黑横线）", fontsize=11)
    fig.tight_layout()
    save(fig, "k3_fig_model")


def main():
    windows = rows("k3_windows.csv")
    fig_periods(windows)
    fig_slack(rows("k3_kinds.csv"))
    fig_refresh(windows)
    fig_model(rows("k3_model.csv"))


if __name__ == "__main__":
    main()
