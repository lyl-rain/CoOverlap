#!/usr/bin/env python3
"""The execution timeline of task book §8.1 (图 2) for the executions that exist — serial, two streams, fixed
partition; the final plan is not built yet. Per execution, one refresh of a period-replay window at true scale
(left) and the refresh's first period at the period's scale (right). Drawn from the window's own rows: every
period's Expert job and VLM sub-blocks between the period's release r_j and its deadline r_j + P, the wake-up
after the release, each piece's start and end by CUDA events, the completion notification (the main mark), the
refresh's ready time, and the first period after the publish whose Expert can use the new KV. Numbers as measured.
Usage: plot_timeline.py --out FIG_BASE <run folder>...   (one run folder an execution; the first sets the budget)"""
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
EXPERT_COLOR, NOTIFY_COLOR, DEADLINE_COLOR = "#c0392b", "#7f8c8d", "#d35400"
BLOCK_COLORS = {"siglip": "#2e8b57"}
BLOCK_COLORS.update({f"pg{i}": c for i, c in enumerate(
    ["#08306b", "#135ba7", "#2b7bba", "#4a90d9", "#74a9e0", "#9ecae1", "#c6dbef"])})
NAME = {"serial": "serial", "dual": "two streams", "fixed": "fixed partition"}


def num(value):
    return float(value) if value not in ("", None) else None


def pieces(row, base):
    """(Expert start, Expert end, VLM start, VLM end, end by events, notification), ms from the refresh's release."""
    release, wake = base, num(row["wake_late_ms"])
    start = release + wake
    expert_end = start + num(row["expert_ms"])
    end_events = release + num(row["period_response_ms"])
    vlm_start = start + num(row["vlm_start_ms"]) if num(row["vlm_start_ms"]) is not None else expert_end
    vlm_end = vlm_start + num(row["vlm_span_ms"]) if num(row["vlm_span_ms"]) is not None else end_events
    return start, expert_end, vlm_start, vlm_end, end_events, release + num(row[MAIN])


def draw_period(ax, row, base, period_ms, lane_text=False):
    start, expert_end, vlm_start, vlm_end, end_events, notified = pieces(row, base)
    late = notified > period_ms
    ax.axvspan(base, base + period_ms, color="#f2f2f2" if int(round(base / period_ms)) % 2 == 0 else "white", zorder=0)
    ax.axvline(base, color="black", linewidth=0.6, zorder=1)
    ax.axvline(base + period_ms, color=DEADLINE_COLOR if not late else "red", linestyle="--", linewidth=0.8, zorder=1)
    ax.broken_barh([(start - base, expert_end - start)], (0.52, 0.3), facecolors=EXPERT_COLOR, edgecolors="white", zorder=2)
    names = str(row["blocks"]).split("+")
    if len(names) > 1:   # one bar a sub-block: their shares are not in the row, so the group is drawn divided evenly
        share = (vlm_end - vlm_start) / len(names)
        for i, name in enumerate(names):
            ax.broken_barh([(vlm_start - base + i * share, share)], (0.04, 0.3), facecolors=BLOCK_COLORS.get(name, "grey"),
                           edgecolors="white", linewidth=0.6, zorder=2)
    else:
        ax.broken_barh([(vlm_start - base, vlm_end - vlm_start)], (0.04, 0.3), facecolors=BLOCK_COLORS.get(names[0], "grey"),
                       edgecolors="white", linewidth=0.6, zorder=2)
    ax.plot([notified], [0.86], marker="v", color=NOTIFY_COLOR, markersize=5, zorder=3)
    return dict(start=start, expert_end=expert_end, vlm_start=vlm_start, vlm_end=vlm_end, end=end_events,
                notified=notified, late=late, slack=period_ms - notified)


def execution_label(run):
    co = run["environment"].get("co_run")
    mode = co["mode"] if co else "serial"
    split = ",".join(map(str, run["environment"]["block_layers"]))
    k = run["environment"].get("k")
    quota = f" VLM {co['vlm_tpcs']} / Expert {co['expert_tpcs']} TPCs" if mode == "fixed" else ""
    return f"{NAME[mode]}{quota}: SigLIP + {split}, k = {k}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    args = p.parse_args()
    runs = [rt.read(folder)[0] for folder in args.folders]
    period_ms = runs[0]["period"]
    plt.rcParams.update({"font.size": 8})
    figure, axes = plt.subplots(len(runs), 2, figsize=(19, 3.6 * len(runs) + 1.2), squeeze=False,
                                gridspec_kw={"width_ratios": [2.6, 1]})
    lines = []

    def chosen(run):
        """(the refresh's rows, the row of the period after it): the refresh whose last period's main mark is closest
        to the window's median."""
        rows = run["rows"]
        medians = statistics.median(num(r[MAIN]) for r in rows)
        last = min((r for r in rows if str(r["refresh"]) not in ("", "None")), key=lambda r: abs(num(r[MAIN]) - medians))
        refresh = [r for r in rows if str(r["refresh"]) == str(last["refresh"])]
        after = next((r for r in rows if num(r["period"]) == num(refresh[-1]["period"]) + 1), None)
        return refresh, after

    picks = [chosen(run) for run in runs]
    extent = max(num(a["release_ms"]) - num(f[0]["release_ms"]) + num(a["expert_response_ms"]) for f, a in picks if a is not None)
    for index, run in enumerate(runs):
        rows = run["rows"]
        co = run["environment"].get("co_run")
        refresh, after = picks[index]
        base = num(refresh[0]["release_ms"])
        ax, zoom = axes[index]
        drawn = []
        for row in refresh:
            off = num(row["release_ms"]) - base
            start, expert_end, vlm_start, vlm_end, end, notified = (x - base for x in pieces(row, num(row["release_ms"])))
            ax.broken_barh([(start, expert_end - start)], (0.52, 0.3), facecolors=EXPERT_COLOR, edgecolors="none", zorder=2)
            names = str(row["blocks"]).split("+")
            share = (vlm_end - vlm_start) / len(names)
            for i, name in enumerate(names):
                ax.broken_barh([(vlm_start + i * share, share)], (0.04, 0.3), facecolors=BLOCK_COLORS.get(name, "grey"),
                               edgecolors="white", linewidth=0.4, zorder=2)
            for x in (off, off + period_ms):
                ax.axvline(x, color="black" if x == off else DEADLINE_COLOR, linestyle="-" if x == off else "--",
                           linewidth=0.6 if x == off else 0.7, zorder=1)
            ax.plot([notified], [0.86], marker="v", color=NOTIFY_COLOR, markersize=5, zorder=3)
            ax.text(off + period_ms / 2, -0.08, f"{notified - off:.1f}", ha="center", va="top", fontsize=6.5, color="#333333")
            drawn.append(dict(j=int(num(row["period"])), off=off, blocks=row["blocks"], start=start - off,
                              expert=expert_end - start, vlm_start=vlm_start - start, vlm=vlm_end - vlm_start,
                              notified=notified - off, slack=period_ms - (notified - off)))
        k = len(refresh)
        ready = drawn[-1]["off"] + drawn[-1]["notified"]
        publish = drawn[-1]["off"] + drawn[-1]["vlm_start"] + drawn[-1]["vlm"] if co else ready
        first = None
        if after is not None:
            first = num(after["release_ms"]) - base + num(after["expert_response_ms"])
        ax.axvline(0, color="black", linewidth=1.2)
        ax.axvline(ready, color="black", linewidth=0.9)
        if co:
            ax.axvline(publish, color="#1f5fbf", linewidth=0.9, linestyle=":")
        if first is not None:
            ax.axvline(first, color="#6a1b9a", linewidth=0.9, linestyle="-.")
        top = 1.95
        ax.annotate(f"ready: both pieces notified, {ready:.1f} ms", (ready, 0.9), (ready + 6, top - 0.33), fontsize=7,
                    va="center", color="black", arrowprops=dict(arrowstyle="-", color="black", linewidth=0.6))
        if co:
            ax.annotate(f"all VLM work done, {publish:.1f} ms: the new KV can be published", (publish, 0.9), (publish + 6, top - 0.56),
                        fontsize=7, va="center", color="#1f5fbf", arrowprops=dict(arrowstyle="-", color="#1f5fbf", linewidth=0.6))
        if first is not None:
            ax.annotate(f"first action on the new KV, {first:.1f} ms ({first - publish:.0f} ms after the publish)", (first, 0.9),
                        (first + 6, top - 0.79), fontsize=7, va="center", color="#6a1b9a",
                        arrowprops=dict(arrowstyle="-", color="#6a1b9a", linewidth=0.6))
        ax.set_xlim(-10, extent * 1.08)
        ax.set_ylim(-0.3, top + 0.05)
        ax.set_yticks([0.19, 0.67])
        ax.set_yticklabels(["VLM", "Expert"], fontsize=8)
        ax.set_xlabel(f"ms since the refresh's release (its snapshot is fixed at 0) — one refresh of {k} periods, P = {period_ms:g} ms; "
                      "under each deadline its period's response, ms")
        ax.set_title(f"{'abc'[index]}) {execution_label(run)} — P = {period_ms:g} ms, k = {k}", loc="left", fontsize=9)
        wake = statistics.median(num(r["wake_late_ms"]) for r in rows)
        note = statistics.median(num(r[MAIN]) - num(r["period_response_ms"]) for r in rows)
        late = sum(r["on_time"] != "True" for r in rows) if isinstance(rows[0]["on_time"], str) else sum(not r["on_time"] for r in rows)
        largest = max(num(r[MAIN]) for r in rows)
        text = (f"the whole window, medians: wake-up after r_j {wake:.3f} ms; events → completion notification {note:.2f} ms\n"
                f"Expert job {statistics.median(num(r['expert_ms']) for r in rows):.1f} ms; largest response {largest:.2f} ms "
                f"(slack {period_ms - largest:.2f}); violations {late} of {len(rows)}")
        ax.text(0.005, 0.99, text, transform=ax.transAxes, ha="left", va="top", fontsize=6.6,
                bbox=dict(facecolor="white", edgecolor="#bbbbbb", alpha=0.9))
        # the first period at the period's scale
        first_row = refresh[0]
        info = draw_period(zoom, first_row, 0, period_ms)
        zoom.axvline(info["end"], color="#1f5fbf", linewidth=0.7, linestyle=":")
        zoom.text(0.015, 0.985, f"r_j → launch (wake) {info['start']:.3f} ms;  Expert start → done {info['expert_end'] - info['start']:.2f} ms\n"
                  f"VLM start → done {info['vlm_end'] - info['vlm_start']:.2f} ms, starting {info['vlm_start'] - info['start']:.3f} ms after the first launch\n"
                  f"last piece done → host notified {info['notified'] - info['end']:.2f} ms;  response {info['notified']:.2f} ms, slack {info['slack']:.2f} ms",
                  transform=zoom.transAxes, fontsize=6.8, va="top", bbox=dict(facecolor="white", edgecolor="#bbbbbb", alpha=0.9))
        zoom.set_xlim(-6, period_ms + 12)
        zoom.set_ylim(-0.3, 2.0)
        zoom.set_yticks([0.19, 0.67])
        zoom.set_yticklabels(["VLM", "Expert"], fontsize=8)
        zoom.set_xlabel(f"the refresh's first period: ms since r_j — {first_row['blocks']}"
                        + (" (the two sub-blocks of the period divided evenly for the eye; their own shares are not in the row)"
                           if "+" in str(first_row["blocks"]) else ""))
        zoom.set_title("the first period at its own scale", loc="left", fontsize=9)
        lines.append(f"{execution_label(run)}: P = {period_ms:g}; the refresh shown is periods {drawn[0]['j']}-{drawn[-1]['j']}; ready {ready:.2f}, "
                     f"publish {publish:.2f}" + (f", first action on the new KV {first:.2f}" if first else "") + "; per period: "
                     + "; ".join(f"{d['blocks']}: Expert {d['expert']:.1f}, VLM {d['vlm']:.1f}, response {d['notified']:.2f}" for d in drawn))
    handles = [Patch(facecolor=EXPERT_COLOR, label="Expert job: 10 denoise steps, one graph"),
               Patch(facecolor=BLOCK_COLORS["siglip"], label="SigLIP"),
               Patch(facecolor=BLOCK_COLORS["pg3"], label="PaliGemma sub-block (darker = earlier block)"),
               Line2D([], [], color=DEADLINE_COLOR, linestyle="--", label="deadline r_j + P"),
               Line2D([], [], marker="v", color=NOTIFY_COLOR, linestyle="none", label="completion notified (the main mark)"),
               Line2D([], [], color="#1f5fbf", linestyle=":", label="all VLM work done: the new KV can be published"),
               Line2D([], [], color="#6a1b9a", linestyle="-.", label="the first Expert period after the publish is done")]
    figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    figure.suptitle(f"π0.5 period replay on the AGX Orin, locked clocks, {runs[0]['environment']['token_layout']} layout — the execution timeline "
                    f"(task book §8.1, figure 2: serial, two streams, fixed partition; the final plan is not built yet); one window an execution", fontsize=10)
    figure.tight_layout(rect=(0, 0.06, 1, 0.96))
    base = args.out.with_suffix("")
    figure.savefig(f"{base}.png", dpi=150)
    figure.savefig(f"{base}.pdf")
    print("\n".join(lines))
    print(f"wrote {base}.png / .pdf")


if __name__ == "__main__":
    main()
