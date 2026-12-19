#!/usr/bin/env python3
"""The figure of the period replays under the fixed interference loads (task book §2.1 days 5-7: "周期分布、VLM 推进量、
完整刷新时间、路线选择页"; §3 "相同干扰下的违约率曲线与可行 k"; §4.3 the three loads; 图 6 "CPU/相机访存干扰").
Numbers as measured over the windows given, nothing fitted; what they say about the route is the student's reading.

  (a), (b)  the complete refresh's ready time at P = 180 and 185 ms: the median over a configuration's windows (bar)
            and its p99 (the whisker), one group of bars per interference; above each bar the violations over the
            periods of all its windows. The bar is the tool's stamp — the host's notification after the period that
            holds the last sub-block, both pieces done; where the period's Expert job outlasted the last sub-block, an
            outlined bar inside it is the ready time at the VLM's end (the task book's §7.2; replay_table.py prints both)
  (c), (d)  the period response (the main mark) at P = 180 and 185 ms: median, p99 and max of every configuration
            under every interference, against the deadline P
  (e)       the Expert job at P = 180 ms: median (bar) and max (triangle), and the wake-up after r_j (p99, text)
  (f)       the complete refresh's ready time of every other configuration against the serial scheme allowed the same
            tuning (its own re-split), under the same interference: the change in per cent, both budgets

Usage: plot_replay_loads.py <run folder>... --out figure.png [--interference-csv <file>]
A run folder is one of pi05/replay_run.py (summary_replay.json, periods_P*.csv, refreshes_P*.csv); the
configurations and the interference come from each summary's environment (--co-run, the split, the plan, --interference).
"""
import argparse
import pathlib
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import replay_table as rt  # noqa: E402

MAIN = rt.MAIN
COLORS = {"none": "#7f8c8d", "cpu": "#c0392b", "camera": "#1f5fbf", "mem": "#27ae60"}


def load_key(text):
    """The interference's name: none, or the first word of --interference before the colon (cpu, camera, mem, a
    calibration level's name)."""
    return (text or "none").split(":")[0].split(" ")[0].lower()


def load_label(text):
    """The interference as the legend names it: its kind and level, without what the generator is or does in detail."""
    if not text:
        return "no load"
    return text.split(" (")[0].split(", copied")[0].strip()


def load_color(key):
    """A load's colour by its kind: gray for none, red for CPU compute, blue for the camera, green for memory traffic."""
    for start, color in (("non", COLORS["none"]), ("cle", COLORS["none"]), ("cpu", COLORS["cpu"]),
                         ("cam", COLORS["camera"]), ("mem", COLORS["mem"])):
        if key.startswith(start):
            return color
    return "black"


def config_label(config):
    """A configuration's name in two lines: the execution, then the split and the plan."""
    mode, quota, split, plan = config[:4]
    name = {"serial": "serial", "dual": "two streams"}.get(mode) or f"{mode} {quota}/{8 - quota}"
    split_name = "baseline split" if split == rt.BASELINE else "re-split " + "+".join(map(str, split))
    steps = "" if plan == (1,) else ", plan " + ",".join(map(str, plan))
    return f"{name}\n{split_name}{steps}, k = {rt.periods_a_refresh(config)}"


def pooled(runs):
    """(the period rows, the response figures, the Expert job's, the wake-up's, the ready figures, the violations)."""
    rows = [row for run in runs for row in run["rows"]]
    ready = [float(r["ready_wall_ms"]) for run in runs for r in run["refresh"]]
    at_vlm = [float(r["ready_vlm_wall_ms"]) for run in runs for r in run["refresh"] if r.get("ready_vlm_wall_ms") is not None]
    late = sum(row["on_time"] != "True" for row in rows)
    vlm = rt.figures(at_vlm) if at_vlm else None
    if vlm and abs(vlm["median"] - statistics.median(ready)) < 0.05:
        vlm = None   # the serial mode: the two readings are the same
    return (rows, rt.figures([row[MAIN] for row in rows]), rt.figures([row["expert_ms"] for row in rows]),
            rt.figures([row["wake_late_ms"] for row in rows]),
            rt.figures(ready) if ready else {"median": float("nan"), "p99": float("nan"), "max": float("nan")}, late, vlm)


def groups(runs, budget):
    """{(config[:4], load key): the pooled figures} under one budget, with the lists of configurations and loads in order."""
    keys = {}
    for run in runs:
        if run["period"] == budget:
            keys.setdefault((run["config"][:4], load_key(run["interference"])), []).append(run)
    configs = sorted({c for c, _ in keys}, key=lambda c: rt.order_key(c + (None,)))
    loads = sorted({l for _, l in keys}, key=lambda l: (l != "none", l))
    return {key: pooled(group) for key, group in keys.items()}, configs, loads


def panel_ready(ax, runs, budget, loads_text, letter):
    data, configs, loads = groups(runs, budget)
    width = 0.8 / len(loads)
    top = 0
    for j, load in enumerate(loads):
        for i, config in enumerate(configs):
            if (config, load) not in data:
                continue
            *_, ready, late, at_vlm = data[(config, load)]
            x = i + j * width
            ax.bar(x, ready["median"], width * 0.92, color=load_color(load), alpha=0.85 if load != "none" else 0.6)
            if at_vlm:
                ax.bar(x + width * 0.26, at_vlm["median"], width * 0.40, facecolor="white", edgecolor=load_color(load),
                       linewidth=0.8, zorder=3)
            ax.errorbar(x + width * 0.46, ready["median"], yerr=[[0], [max(ready["p99"] - ready["median"], 0)]],
                        color="black", linewidth=0.8, capsize=2)
            n = len(data[(config, load)][0])
            ax.text(x + width * 0.46, ready["p99"], f"{late}/{n}", ha="center", va="bottom", fontsize=5.5,
                    color="#c0392b" if late else "dimgray")
            top = max(top, ready["p99"])
            print(f"({letter}) {config_label(config)!r} under {load}: ready median {ready['median']:.2f} p99 {ready['p99']:.2f} "
                  f"max {ready['max']:.2f}" + (f"; at the VLM's end {at_vlm['median']:.2f}" if at_vlm else "")
                  + f"; violations {late} of {n}")
    ax.set_xticks([i + 0.4 for i in range(len(configs))])
    ax.set_xticklabels([config_label(c) for c in configs], fontsize=6.5)
    ax.set_ylim(0, top * 1.25)
    ax.set_ylabel("complete refresh ready, median ms (whisker: p99)")
    ax.set_title(f"({letter}) the complete refresh ready, P = {budget:g} ms\nviolations / periods above each bar")
    ax.grid(alpha=0.3, axis="y")


def figure_handles(loads_text):
    """The legend of the whole figure, under its panels: the marks of the response panels, the loads, the outlined bar."""
    handles = [Line2D([], [], marker="_", color="black", linestyle="none", markersize=8, label="median"),
               Line2D([], [], marker="o", color="black", linestyle="none", markersize=4.5, label="p99"),
               Line2D([], [], marker="v", color="black", linestyle="none", markersize=4, label="max")]
    order = [("none", None)] + sorted((k, t) for k, t in loads_text.items() if k != "none")   # as the panels order them
    handles += [Patch(facecolor=load_color(key), alpha=0.85 if key != "none" else 0.6, label=load_label(text))
                for key, text in order]
    handles.append(Patch(facecolor="white", edgecolor="black", linewidth=0.8,
                         label="outlined, where it differs: at the VLM's end (§7.2)"))
    return handles


def panel_response(ax, runs, budget, loads_text, letter):
    data, configs, loads = groups(runs, budget)
    width = 0.8 / len(loads)
    low, high = budget, budget
    for j, load in enumerate(loads):
        for i, config in enumerate(configs):
            if (config, load) not in data:
                continue
            rows, response, expert, wake, ready, late, _ = data[(config, load)]
            high = max(high, response["max"])
            x = i + j * width + width * 0.46
            ax.plot([x, x], [response["median"], response["max"]], color=load_color(load), linewidth=1.2, alpha=0.9)
            ax.plot(x, response["max"], "v", color=load_color(load), markersize=4)
            ax.plot(x, response["p99"], "o", color=load_color(load), markersize=4.5)
            ax.plot(x, response["median"], "_", color="black", markersize=7, markeredgewidth=1.2)
            low = min(low, response["median"])
            print(f"({letter}) {config_label(config)!r} under {load}: response median {response['median']:.2f} p99 {response['p99']:.2f} "
                  f"max {response['max']:.2f}; violations {late} of {len(rows)}")
    ax.axhline(budget, color="#c0392b", linestyle="--", linewidth=0.9)
    ax.text(len(configs) - 0.5, budget, f" deadline P = {budget:g} ms", ha="right", va="bottom", fontsize=6.5, color="#c0392b")
    ax.set_xticks([i + 0.4 for i in range(len(configs))])
    ax.set_xticklabels([config_label(c) for c in configs], fontsize=6.5)
    span = max(high - low, 1)
    ax.set_ylim(low - 0.06 * span, high + 0.14 * span)   # the late periods stay in the picture: a violation shows
    ax.set_ylabel("period response, ms (bar-less: median, p99, max)")
    ax.set_title(f"({letter}) the period response, P = {budget:g} ms: median (tick), p99 (dot), max (triangle)")
    ax.grid(alpha=0.3, axis="y")


def panel_expert(ax, runs, budget, letter):
    data, configs, loads = groups(runs, budget)
    width = 0.8 / len(loads)
    top = 0
    for j, load in enumerate(loads):
        for i, config in enumerate(configs):
            if (config, load) not in data:
                continue
            rows, response, expert, wake, ready, late, _ = data[(config, load)]
            x = i + j * width
            ax.bar(x, expert["median"], width * 0.92, color=load_color(load), alpha=0.85 if load != "none" else 0.6)
            ax.plot(x + width * 0.46, expert["max"], "v", color="black", markersize=4)
            ax.text(x + width * 0.46, expert["max"], f"{wake['p99']:.2f}", ha="center", va="bottom", fontsize=5.5, color="dimgray")
            top = max(top, expert["max"])
            print(f"({letter}) {config_label(config)!r} under {load}: Expert job median {expert['median']:.2f} p99 {expert['p99']:.2f} "
                  f"max {expert['max']:.2f}; wake late median {wake['median']:.3f} p99 {wake['p99']:.3f} max {wake['max']:.3f}")
    ax.set_xticks([i + 0.4 for i in range(len(configs))])
    ax.set_xticklabels([config_label(c) for c in configs], fontsize=6.5)
    ax.set_ylim(0, top * 1.25)
    ax.set_ylabel("the Expert job of a period, median ms")
    ax.set_title(f"({letter}) the Expert job, P = {budget:g} ms: median (bar), max (triangle),\nthe wake-up after r_j, p99 ms (text)")
    ax.grid(alpha=0.3, axis="y")


def panel_gain(ax, runs, letter):
    """The ready time of every configuration against the serial scheme with its own split (the re-split), under the same
    interference and budget; the serial baseline split is the reference without tuning."""
    for b, budget in enumerate(sorted({run["period"] for run in runs})):
        data, configs, loads = groups(runs, budget)
        reference = [c for c in configs if c[0] == "serial" and c[2] != rt.BASELINE]
        if not reference:
            print(f"({letter}) P = {budget:g}: no serial re-split among the configurations; nothing to compare against")
            continue
        reference = reference[0]
        width = 0.8 / len(loads) / 2
        for j, load in enumerate(loads):
            if (reference, load) not in data:
                continue
            base = data[(reference, load)][4]["median"]
            for i, config in enumerate(configs):
                if config == reference or (config, load) not in data:
                    continue
                value = data[(config, load)][4]["median"]
                change = (value / base - 1) * 100
                x = i + (j * 2 + b) * width
                ax.bar(x, change, width * 0.92, color=load_color(load), alpha=0.85 if load != "none" else 0.6,
                       hatch="//" if budget == 185 else None, edgecolor="white", linewidth=0.3)
                ax.text(x, change, f"{change:+.1f}", ha="center", va="bottom" if change >= 0 else "top", fontsize=5.5)
                print(f"({letter}) P = {budget:g}, {config_label(config)!r} under {load}: ready {value:.2f} against the serial "
                      f"re-split's {base:.2f} under the same load: {change:+.1f} %")
    ax.axhline(0, color="black", linewidth=0.8)
    low, high = ax.get_ylim()
    span = max(high, -low, 5)
    ax.set_ylim(-1.2 * span, 1.2 * span)
    ax.set_xticks([i + 0.4 for i in range(len(configs))])
    ax.set_xticklabels([config_label(c) for c in configs], fontsize=6.5)
    ax.set_ylabel("complete refresh ready against the serial re-split,\nunder the same interference, %")
    ax.set_title(f"({letter}) the ready time against the serial scheme allowed\nthe same tuning (its own re-split); plain: P = 180, hatched: P = 185 ms")
    ax.grid(alpha=0.3, axis="y")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    args = p.parse_args()
    runs = [run for folder in args.folders for run in rt.read(folder)]
    if not runs:
        raise SystemExit("no run folders")
    for run in runs:
        run["config"] = rt.configuration(run)
    loads_text = {}
    for run in runs:
        if run["interference"]:
            loads_text.setdefault(load_key(run["interference"]), run["interference"])
    budgets = sorted({run["period"] for run in runs})
    plt.rcParams.update({"font.size": 8})
    figure, axes = plt.subplots(2, 3, figsize=(19, 10.4))
    panel_ready(axes[0][0], runs, budgets[0], loads_text, "a")
    if len(budgets) > 1:
        panel_ready(axes[0][1], runs, budgets[-1], loads_text, "b")
    else:
        axes[0][1].axis("off")
    panel_response(axes[1][0], runs, budgets[0], loads_text, "c")
    if len(budgets) > 1:
        panel_response(axes[1][1], runs, budgets[-1], loads_text, "d")
    else:
        axes[1][1].axis("off")
    panel_expert(axes[0][2], runs, budgets[0], "e")
    panel_gain(axes[1][2], runs, "f")
    env = runs[0]["environment"]
    loads = "; ".join(load_label(t) for t in loads_text.values()) or "no load"
    figure.suptitle(f"π0.5 period replay on the AGX Orin, locked clocks, {env['token_layout']} layout, Expert job of "
                    f"{env['expert_steps']} steps — under fixed interference loads (task book §2.1, §3, §4.3), "
                    f"{len(runs)} windows\nloads: {loads}", fontsize=10.5)
    figure.legend(handles=figure_handles(loads_text), loc="lower center", ncol=4, fontsize=8, frameon=False)
    figure.tight_layout(rect=(0, 0.065, 1, 0.94))
    base = args.out.with_suffix("")
    figure.savefig(f"{base}.png", dpi=150)
    figure.savefig(f"{base}.pdf")
    print(f"wrote {base}.png / .pdf")


if __name__ == "__main__":
    main()
