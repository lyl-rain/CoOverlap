#!/usr/bin/env python3
"""The budget sweep's figures (results/20261214-budget-sweep): one window per cell (a budget D × a scheme), the
board's answer to the step's phase 2 — what P = D does to each scheme when the release clock is D itself.

Sections:
  1  the cells: per (D, scheme) the miss rate of P, the longest run of consecutive violations, the period's wall
     p50 / p95 / p99 (pooled), the GPU events' cycle p50 / p99, the Expert job p50, and the backlog (wake_late_ms:
     max, end, slope);
  2  KV published and busy: t_publish p50 / p95 / p99 and its slope per refresh, busy_ms p50;
  3  focus 160 and 158: the backlog growth per scheme — the measured slope against the deficit the scheme's own
     refresh at 180 ms predicts (its per-refresh sum / 8 − D: negative is sustainable, positive queues);
  4  focus 167 (and every sustainable budget): the partition's gain — F − S, SEL-1 − F, SEL-2 − F on the miss rate,
     the wall p50, the cycle p50 and the Expert p50;
  5  focus 168: SEL-2 against F at the tails (p95 / p99 of the wall mark and of the Expert response, the max
     backlog) — the offline sweep said SEL-2's tail reads 1–3 points worse there;
  6  the board's miss curves against the offline ones (results/20261213-m3-select/miss_table.txt's data, recomputed
     here from the plan batch's windows);
  7  every window.
Figures with --figures (a Python that has matplotlib): figure_sweep_miss.png (the board's curves solid, the
offline ones dashed) and figure_sweep_backlog.png (wake_late over the counted periods at D = 158 and 160).
What the figures say is the student's.

Usage: sweep_table.py <batch folder> [--grid results/202613-pair-grid/pair_grid.csv] [--offline results/20261213-m3-select]
                      [--out DIR] [--figures]
"""
import argparse
import csv
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "20261213-m3-select"))
import miss_curve as offline  # noqa: E402

SCHEMES = offline.SCHEMES
BUDGETS = [158, 160, 162, 165, 167, 168, 172]


def window(folder):
    """One window's raw rows and what is read out of them, as sweep_check.py reads them."""
    summary = json.load(open(folder / "summary_replay.json"))
    period = float(list(summary["runs"])[0].replace("P=", ""))
    rows = list(csv.DictReader(open(folder / f"periods_P{period:g}.csv")))
    refreshes = list(csv.DictReader(open(folder / f"refreshes_P{period:g}.csv")))
    wall = [float(r["period_response_wall_ms"]) for r in rows]
    late = [float(r["wake_late_ms"]) for r in rows]
    viol = [w > period for w in wall]
    publish = [float(r["t_publish_ms"]) for r in refreshes if r.get("t_publish_ms") not in ("", None)]
    return {"name": folder.name, "period": period, "n": len(rows), "wall": wall, "late": late, "viol": viol,
            "cycle": [float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in rows],
            "expert": [float(r["expert_ms"]) for r in rows],
            "expert_response": [float(r["expert_response_ms"]) for r in rows],
            "publish": publish, "busy": [float(r["busy_ms"]) for r in refreshes if r.get("busy_ms") not in ("", None)],
            "mismatches": sum(r["xt_ok"] != "True" for r in rows)}


def q(values, p):
    return offline.table.quantile(values, p) if values else float("nan")


def slope(values):
    """least squares of the values against their index, per step."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx, my = (n - 1) / 2, statistics.fmean(values)
    return sum((x - mx) * (y - my) for x, y in zip(xs, values)) / sum((x - mx) ** 2 for x in xs)


def longest_run(flags):
    best = run = 0
    for one in flags:
        run = run + 1 if one else 0
        best = max(best, run)
    return best


def trio(values):
    return f"{q(values, .5):.2f} / {q(values, .95):.2f} / {q(values, .99):.2f}"


def per_block_medians(name, offline_batch, blocks, period=180):
    """The scheme's Σ of per-sub-block wall medians at 180 ms, over the plan batch's windows — the refresh it needs."""
    sums = []
    for folder in passed_windows(offline_batch, name, period):
        rows = list(csv.DictReader(open(folder / f"periods_P{period:g}.csv")))
        sums.append(sum(offline.table.quantile([float(r["period_response_wall_ms"]) for r in rows if r["block"] == b], .5)
                        for b in blocks))
    return statistics.median(sums) if sums else float("nan")


def passed_windows(batch, name, period):
    return [f for f in sorted(batch.glob(f"plan-{name}-P{period:g}-r*"))
            if f.is_dir() and ".attempt" not in f.name and f.with_name(f.name + ".passed").exists()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch", type=pathlib.Path)
    ap.add_argument("--grid", type=pathlib.Path, default=pathlib.Path("results/20261213-pair-grid/pair_grid.csv"))
    ap.add_argument("--offline", type=pathlib.Path, default=pathlib.Path("results/20261213-m3-select"))
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()
    blocks = offline.table.selector.order_of(offline.selector.read_grid(args.grid))
    cells = {}
    for folder in sorted(args.batch.glob("sweep-*-D*")):
        if folder.is_dir() and ".attempt" not in folder.name and folder.with_name(folder.name + ".passed").exists():
            scheme = folder.name[len("sweep-"):].split("-D")[0]   # SEL-1, SEL-2 carry a dash of their own
            budget = int(folder.name.rsplit("D", 1)[1])
            cells[scheme, budget] = window(folder)
    found = sorted({b for _, b in cells})
    if not cells:
        raise SystemExit(f"no passed window sweep-<scheme>-D<budget> in {args.batch}")
    offline_pooled = offline.pooled(args.offline, 180)
    offline_miss = {name: [sum(v > d for v in offline_pooled[name]) / len(offline_pooled[name]) for d in found]
                    for name in SCHEMES}
    needs = {name: per_block_medians(name, args.offline, blocks) for name in SCHEMES}

    out = [f"the budget sweep {args.batch}: {len(cells)} windows — " + ", ".join(f"D{b} × {sum(1 for s2, b2 in cells if b2 == b)} schemes" for b in found)
           + f"; one window a cell, 800 counted periods after a lead-in of 8, P = D, the release clock at D",
           "measured: the wall main mark unless a line says otherwise; the GPU events' cycle = period_response_ms − wake_late_ms;"
           " backlog = wake_late_ms (launch − release; what a late period adds to every period after it)",
           f"the schemes' own refresh at 180 ms, Σ of the per-block medians / 8: " + "  ".join(
               f"{name} {needs[name] / 8:.2f} ms" for name in SCHEMES) + " — a budget under it queues without bound",
           "the offline reference: Miss(D) over the plan batch's 6000 periods a scheme at P = 180 (a lower bound: no backlog there)"]

    # ---- 1. the cells --------------------------------------------------------------------------------------------
    out += ["", "1. 每格（D × 方案）：违约率与最长连续违约、周期 wall p50/p95/p99（合并）、GPU 事件周期 p50/p99、Expert 任务 p50、积压 最大/窗末/斜率",
            f"{'D':>5s} {'方案':6s} {'违约':>10s} {'最长段':>5s} {'wall p50/p95/p99':>22s} {'cycle p50/p99':>15s} {'Expert p50':>10s} "
            f"{'积压 最大/窗末':>14s} {'斜率 µs/周期':>10s} {'错配':>4s}"]
    for b in found:
        for name in SCHEMES:
            if (name, b) not in cells:
                continue
            w = cells[name, b]
            out.append(f"{b:5d} {name:6s} {sum(w['viol']):4d}/{w['n']:<5d} {longest_run(w['viol']):5d} "
                       f"{trio(w['wall']):>22s} {q(w['cycle'], .5):6.2f}/{q(w['cycle'], .99):6.2f} {q(w['expert'], .5):10.2f} "
                       f"{max(w['late']):6.2f}/{q(w['late'][-8:], .5):5.2f} {slope(w['late']) * 1000:+10.1f} {w['mismatches']:4d}")

    # ---- 2. KV published and busy --------------------------------------------------------------------------------
    out += ["", "2. KV 发布（release → t_publish）与 busy：p50/p95/p99，斜率（每刷新），busy p50",
            f"{'D':>5s} {'方案':6s} {'t_publish p50/p95/p99':>24s} {'斜率 ms/刷新':>10s} {'busy p50':>9s}"]
    for b in found:
        for name in SCHEMES:
            if (name, b) not in cells or not cells[name, b]["publish"]:
                continue
            w = cells[name, b]
            out.append(f"{b:5d} {name:6s} {trio(w['publish']):>24s} {slope(w['publish']):+10.2f} {q(w['busy'], .5):9.1f}")

    # ---- 3. focus 160 and 158: the backlog growth ----------------------------------------------------------------
    for b in (160, 158):
        if b not in found:
            continue
        out += ["", f"3.  D = {b}：各方案的积压增长（{'关注点' if b == 160 else '背景'}）—— 实测斜率对理论欠账（欠账 = 该方案刷新的均摊 − D）",
                f"{'方案':6s} {'欠账 µs/周期':>10s} {'实测斜率 µs/周期':>13s} {'窗末积压':>8s} {'最大积压':>8s} {'最长违约段':>8s} {'违约率':>8s}"]
        for name in SCHEMES:
            if (name, b) not in cells:
                continue
            w = cells[name, b]
            out.append(f"{name:6s} {(needs[name] / 8 - b) * 1000:+10.0f} {slope(w['late']) * 1000:+13.0f} "
                       f"{q(w['late'][-8:], .5):8.2f} {max(w['late']):8.2f} {longest_run(w['viol']):8d} "
                       f"{sum(w['viol']) / w['n'] * 100:7.2f}%")

    # ---- 4. focus 167 and every budget: the partition's gain ------------------------------------------------------
    out += ["", "4. 各预算下空间分区的收益（关注点 167）：F − S、SEL-1 − F、SEL-2 − F 的差",
            f"{'D':>5s} {'比较':10s} {'违约率差':>9s} {'wall p50 差':>10s} {'cycle p50 差':>11s} {'Expert p50 差':>11s}"]
    for b in found:
        for a, base in (("F", "S"), ("SEL-1", "F"), ("SEL-2", "F")):
            if (a, b) not in cells or (base, b) not in cells:
                continue
            wa, wbs = cells[a, b], cells[base, b]
            out.append(f"{b:5d} {a + ' − ' + base:10s} {(sum(wa['viol']) / wa['n'] - sum(wbs['viol']) / wbs['n']) * 100:+8.2f}pp "
                       f"{q(wa['wall'], .5) - q(wbs['wall'], .5):+10.2f} {q(wa['cycle'], .5) - q(wbs['cycle'], .5):+11.2f} "
                       f"{q(wa['expert'], .5) - q(wbs['expert'], .5):+11.2f}")

    # ---- 5. focus 168: SEL-2 against F at the tails ---------------------------------------------------------------
    if (168, "SEL-2") in cells and (168, "F") in cells:
        out += ["", "5. 关注点 168：SEL-2 对 F 的尾延迟（离线扫描说 SEL-2 的尾在 168 读高 1–3 个点）",
                f"{'方案':6s} {'wall p95':>9s} {'wall p99':>9s} {'Expert响应 p95':>13s} {'Expert响应 p99':>13s} {'最大积压':>8s} {'违约率':>8s}"]
        for name in ("F", "SEL-2"):
            if (name, 168) not in cells:
                continue
            w = cells[name, 168]
            out.append(f"{name:6s} {q(w['wall'], .95):9.2f} {q(w['wall'], .99):9.2f} {q(w['expert_response'], .95):13.2f} "
                       f"{q(w['expert_response'], .99):13.2f} {max(w['late']):8.2f} {sum(w['viol']) / w['n'] * 100:7.2f}%")

    # ---- 6. the board's miss curves against the offline ones ------------------------------------------------------
    out += ["", "6. 板上真实违约率对离线预测（离线 = 180 ms 测得的分布，无积压；两者应在不积压的预算上一致，"
                "在积压的预算上板上更高）",
            f"{'D':>5s} " + " ".join(f"{name + ' 板上/离线':>16s}" for name in SCHEMES)]
    for i, b in enumerate(found):
        row = f"{b:5d} "
        for name in SCHEMES:
            if (name, b) in cells:
                real = sum(cells[name, b]["viol"]) / cells[name, b]["n"] * 100
                row += f"{real:7.2f}%/{offline_miss[name][i] * 100:6.2f}%"
            else:
                row += f"{'—':>16s}"
        out.append(row)

    # ---- 7. every window ------------------------------------------------------------------------------------------
    out += ["", "7. 各窗口：违约，最长段，wall p50/p99，最大积压，斜率，t_publish p50，错配",
            f"   {'window':20s} {'违约':>9s} {'最长段':>5s} {'wall p50':>9s} {'wall p99':>9s} {'积压最大':>8s} {'斜率 µs/周期':>10s} {'t_publish p50':>13s} {'错配':>4s}"]
    for b in sorted({bb for _, bb in cells}):
        for name in SCHEMES:
            if (name, b) not in cells:
                continue
            w = cells[name, b]
            out.append(f"   {w['name']:20s} {sum(w['viol']):4d}/{w['n']:<4d} {longest_run(w['viol']):5d} {q(w['wall'], .5):9.2f} "
                       f"{q(w['wall'], .99):9.2f} {max(w['late']):8.2f} {slope(w['late']) * 1000:+10.1f} {q(w['publish'], .5):13.2f} {w['mismatches']:4d}")

    text = "\n".join(out) + "\n"
    print(text, end="")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "sweep_table.txt").write_text(text)
    if args.figures:
        figures(cells, found, offline_miss, needs, args.out or args.batch)


def figures(cells, found, offline_miss, needs, out):
    import matplotlib.pyplot as plt
    colors = {"S": "#8c8c8c", "F": "#1f77b4", "SEL-1": "#2ca02c", "SEL-2": "#d62728"}
    names = {"S": "S  serial", "F": "F  fixed 2/6", "SEL-1": "SEL-1  selective execution", "SEL-2": "SEL-2  selective quota"}
    fig = plt.figure(figsize=(19.5, 7))
    left = fig.add_subplot(1, 3, 1)
    for name in SCHEMES:
        xs = [b for b in found if (name, b) in cells]
        ys = [sum(cells[name, b]["viol"]) / cells[name, b]["n"] * 100 for b in xs]
        ys_off = [offline_miss[name][found.index(b)] * 100 for b in xs]
        left.plot(xs, ys, color=colors[name], lw=2.2, marker="o", ms=6, label=names[name])
        left.plot(xs, ys_off, color=colors[name], lw=1.1, linestyle="--", marker=".", ms=4)
    left.set_yscale("log")
    left.set_ylim(0.05, 130)
    left.set_yticks([0.1, 0.5, 1, 2, 5, 10, 25, 50, 75, 100], ["0.1", "0.5", "1", "2", "5", "10", "25", "50", "75", "100"])
    left.set_xticks(found)
    left.grid(axis="both", lw=0.3, alpha=0.6, which="both")
    left.set_xlabel("budget D (ms), P = D, the release clock at D", fontsize=10)
    left.set_ylabel("Miss(D), % of the window's 800 periods (log scale)", fontsize=10)
    left.set_title("the board's miss curves (solid) against the offline ones\n(dashed; from the 180 ms distribution — no backlog there)",
                   fontsize=10)
    panels = [(158, "D = 158 ms — every scheme's refresh overshoots"), (160, "D = 160 ms — only SEL-2's refresh fits")]
    for i, (b, title) in enumerate(panels):
        ax = fig.add_subplot(1, 3, 2 + i)
        for name in SCHEMES:
            if (name, b) in cells:
                ax.plot(cells[name, b]["late"], color=colors[name], lw=0.8, label=names[name])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("counted period", fontsize=9.5)
        ax.grid(axis="y", lw=0.3, alpha=0.6)
        if i == 0:
            ax.set_ylabel("backlog, wake_late_ms (launch − release)", fontsize=10)
    fig.legend(handles=[plt.Line2D([], [], color=colors[n], lw=2, label=names[n]) for n in SCHEMES],
               loc="upper center", ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("The budget sweep on the board — the miss rates and the backlog they come from", y=1.06, fontsize=13)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.82, bottom=0.1, wspace=0.18)
    path = out / "figure_sweep_miss.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
