#!/usr/bin/env python3
"""Step 6.5's figure: the six policies of the user's table under the four loss environments, as the board measured them
(results/20261217-step65-random) — six panels, a heatmap each (rows = environments, columns = policies), the measured
value in a cell and, in small grey, what the same sequence gives on the frozen times (the pre-registered expectation).

    /Users/moblumen/miniforge3/envs/pytorch/bin/python -B make_figure.py [on_results.csv] [figure_step65.png]

Reads on_table.py's on_results.csv or on_table_a1.py's on_results_a1.csv (written after the batch; every row a window
that passed the check — or, check PASS(A1), one read under amendment A1, marked with an asterisk; windows without a row
are left blank). Stdlib + matplotlib; no number is typed here.
"""
import csv
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
LABELS = ["Fixed", "Quota", "Layers", "Full-Q2", "Full", "Full+Return"]
ENVS = ["L0", "L1", "L2", "L3"]
ENV_TEXT = {"L0": "L0 无扰动", "L1": "L1 每拍随机 0–10 ms", "L2": "L2 每拍随机 0–20 ms", "L3": "L3 突发：连续 2–4 拍各 20 ms"}
PANELS = [  # (title, the measured column, the expected column, digits, higher is better, the colour map)
    ("按时五拍且零违约（% 的刷新）", "within_five_pct", "exp_within_five_pct", 1, True, "Blues"),
    ("联合违约（% 的周期超过 180 ms）", "joint_late_pct", "exp_joint_late_pct", 1, False, "Oranges"),
    ("每刷新的周期数 k（中位）", "k_median", "exp_k_median", 0, False, "Oranges"),
    ("KV 就绪时间（ms，中位）", "kv_p50_ms", "exp_kv_p50_ms", 0, False, "Oranges"),
    ("首个动作时间（ms，中位）", "action_p50_ms", "exp_action_p50_ms", 0, False, "Oranges"),
    ("暂停的周期数", "pauses", "exp_pauses", 0, False, "Greens"),
]

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load(path):
    """-> {(env, label): row} of the windows that passed; the count of windows read."""
    rows = [r for r in csv.DictReader(open(path)) if r["check"] in ("PASS", "PASS(A1)")]
    return {(r["env"], r["label"]): r for r in rows}, len(rows)


def main():
    source = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "on_results.csv"
    target = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "figure_step65.png"
    got, read = load(source)
    fig, axes = plt.subplots(2, 3, figsize=(17, 11.6), layout="constrained")
    for ax, (title, mine, want, digits, higher_better, cmap) in zip(axes.flat, PANELS):
        values = np.full((len(ENVS), len(LABELS)), np.nan)
        expected = np.full_like(values, np.nan)
        for i, env in enumerate(ENVS):
            for j, label in enumerate(LABELS):
                r = got.get((env, label))
                if r is not None and r[mine] != "":
                    values[i, j] = float(r[mine])
                    if want in r and r[want] != "":
                        expected[i, j] = float(r[want])
        finite = values[np.isfinite(values)]
        if finite.size:
            low, high = float(finite.min()), float(finite.max())
            span = max(high - low, 1e-9)
            shade = np.where(np.isfinite(values), 0.10 + 0.80 * (values - low) / span, np.nan)
            cmap_ = plt.get_cmap(cmap).copy()
            cmap_.set_bad("#ececec")                 # a window not measured: a plain grey cell
            ax.imshow(np.ma.masked_invalid(shade), cmap=cmap_, vmin=0, vmax=1, aspect="auto")
            for i in range(len(ENVS)):
                for j in range(len(LABELS)):
                    if not np.isfinite(values[i, j]):
                        ax.text(j, i, "未测", ha="center", va="center", fontsize=12, color="#8a8a8a")
                        continue
                    dark = shade[i, j] > 0.55
                    mark = "*" if got[(ENVS[i], LABELS[j])]["check"] == "PASS(A1)" else ""
                    ax.text(j, i - 0.17, f"{values[i, j]:.{digits}f}{mark}", ha="center", va="center", fontsize=17,
                            color="white" if dark else "#1a1a1a", fontweight=600)
                    if np.isfinite(expected[i, j]):
                        ax.text(j, i + 0.25, f"({expected[i, j]:.{digits}f})", ha="center", va="center", fontsize=11,
                                color="#f2f2f2" if dark else "#8a8a8a")
        ax.set_xticks(range(len(LABELS)), LABELS, fontsize=13)
        ax.set_yticks(range(len(ENVS)), [ENV_TEXT[e] for e in ENVS] if ax in axes[:, 0] else [""] * len(ENVS), fontsize=12)
        ax.set_title(title, fontsize=14, fontweight=600, pad=10)
        ax.set_xticks(np.arange(-0.5, len(LABELS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ENVS), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    missing = [f"{e} {l}" for e in ENVS for l in LABELS if (e, l) not in got]
    fig.suptitle("Step 6.5 随机扰动下的调度性能 — 板上实测，每窗 250 刷新，P = 180 ms\n同环境的六窗读同一串扰动；每格大字 = 实测，括号里 = 冻结时间上的预期",
                 fontsize=16, fontweight=600)
    a1 = [1 for e in ENVS for l in LABELS if (e, l) in got and got[(e, l)]["check"] == "PASS(A1)"]
    note = (f"读数来自 {source.name}：{len(got)} / 24 窗有读数（{len(got) - len(a1)} 窗按冻结的检查通过，{len(a1)} 窗按修正 A1 读取，带 ＊）"
            if a1 else f"读数来自 {source.name}：{len(got)} / 24 窗通过检查") + (f"；未测得：{'、'.join(missing)}" if missing else "")
    fig.text(0.5, -0.015, note, ha="center", va="top", fontsize=11, color="#6b6b6b")
    fig.savefig(target, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {target} from {source.name}: {len(got)} windows")


if __name__ == "__main__":
    main()
