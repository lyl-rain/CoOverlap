#!/usr/bin/env python3
"""The first observation figure of task book §1.4 on the block graphs. Numbers as measured, nothing fitted:
  (a) each block alone under every quota (quota.csv of blocks_run.py),
  (b) one iteration of each execution as a timeline — the Expert unit's denoise steps and the VLM's sub-blocks,
      with the SMs each ran on (marks in pairs.csv, the co-run witness in summary_pairs.json),
  (c) the pairing interference (single-block groups of pair_run.py): the time of the sub-block, and of the Expert
      unit, when paired, as a ratio of its time alone on the same resources,
  (d) the VLM's time after the Expert completed — fixed partition and return, per quota; their difference is the
      net partition loss of §1.2 as pair_table.py defines it,
  (e) the complete execution (Expert unit + VLM group): the makespan of each execution beside the serial one.
Labels and layout are placeholders; the figure for the paper is the student's.

Usage: plot_observation.py --quota quota.csv --pairs <run folder>... --loss <run folder>... --out figure.png
                           [--timeline-quota N]
"""
import argparse
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from pair_table import by_execution, floats, load, load_quota  # noqa: E402

BLUES = ("#123a80", "#1f4e9c", "#2d63b5", "#3a78cb", "#5a90d8", "#7ca8e2", "#9dbfec", "#bed6f4")
EXPERT_COLOR = "#c0392b"
RETURN_COLOR = "#1f5fbf"
NAME = {"serial": "serial", "dual": "plain two streams", "fixed": "fixed partition", "return": "return"}


def sm_range(sms):
    return f"SMs {min(sms)}–{max(sms)}" if sms else ""


def block_color(block):
    """SigLIP green, every PaliGemma block a blue (the later the block, the lighter)."""
    return "#2e8b57" if block == "siglip" else BLUES[(int(block[2:]) if block.startswith("pg") else 0) % len(BLUES)]


def block_order(blocks):
    """The sub-blocks of a run in chain order: siglip, then the PaliGemma blocks by index."""
    return ["siglip"] * ("siglip" in blocks) + sorted(
        (b for b in blocks if b.startswith("pg")), key=lambda b: int(b[2:]))


def representative(rows):
    """The iteration whose makespan is closest to the median: one real iteration, all marks of one run."""
    target = statistics.median(float(r["makespan_ms"]) for r in rows)
    return min(rows, key=lambda r: abs(float(r["makespan_ms"]) - target))


def panel_alone(ax, quota_path):
    alone = load_quota(quota_path)
    tpcs = sorted(alone["expert"], key=int)
    labels = {"siglip": "SigLIP, three images", "expert": "Expert, one denoise step"}
    for block in block_order(alone) + ["expert"]:
        ax.plot(tpcs, [alone[block][str(t)] for t in tpcs], "o-", color=block_color(block),
                label=labels.get(block, f"PaliGemma block {block}"))
    ax.set_xlabel("TPCs the block runs on (of 8)")
    ax.set_ylabel("time alone, median ms")
    ax.set_title("(a) each block alone under every quota")
    ax.set_xticks(tpcs)
    ax.grid(alpha=0.3)
    ax.legend()


def panel_timeline(ax, rows, summaries, run, quota):
    steps_total = summaries[run]["pair"]["expert_steps"]
    witness = summaries[run]["pair"].get("corun_sms", {}).get(quota, {}).get("sms", {})
    found = [(mode, q) for mode, q in (("serial", ""), ("dual", ""), ("fixed", quota), ("return", quota))
             if any(r["mode"] == mode and r["quota"] == q for r in rows)]
    ticks = []
    for index, (mode, q) in enumerate(found):
        row = representative([r for r in rows if r["mode"] == mode and r["quota"] == q])
        steps = floats(row["expert_step_end_ms"])
        starts, ends = floats(row["vlm_block_start_ms"]), floats(row["vlm_block_end_ms"])
        expert_y, vlm_y = -2 * index - 0.9, -2 * index - 1.9  # lower edges of the two lanes
        previous = 0.0
        for end in steps:
            ax.broken_barh([(previous, end - previous)], (expert_y, 0.8), facecolors=EXPERT_COLOR,
                           edgecolors="white", linewidth=0.4)
            previous = end
        for i, (start, end) in enumerate(zip(starts, ends)):
            limited = mode == "return" and row["restricted"][i] == "1"
            ax.broken_barh([(start, end - start)], (vlm_y, 0.8), facecolors=block_color(row["blocks"][i]),
                           hatch="//" if limited else None, edgecolors="black" if limited else "white",
                           linewidth=0.6 if limited else 0.4)
        ax.vlines(steps[-1], vlm_y, expert_y + 0.8, colors="black", linestyles="--", linewidth=0.8)
        ax.text(steps[-1], expert_y + 0.84, f"Expert done {steps[-1]:.0f}", ha="center", va="bottom", fontsize=6)
        where = ""
        if mode in ("fixed", "return") and witness:
            where = (f" ({sm_range(witness.get('expert'))})" if q else "")
        name = NAME[mode] + (f", VLM {q} TPCs" if q else "")
        ticks += [(expert_y + 0.4, f"{name}: Expert{where}"),
                  (vlm_y + 0.4, f"{name}: VLM" + (f" ({sm_range(witness.get(row['blocks'][0], []))})" if where else ""))]
        print(f"(b) {name}: Expert steps end {['%.1f' % x for x in steps]}; VLM blocks "
              f"{['%s %.1f-%.1f' % (b, s, e) for b, s, e in zip(row['blocks'], starts, ends)]}; restricted {row['restricted']}")
    ax.set_yticks([y for y, _ in ticks])
    ax.set_yticklabels([label for _, label in ticks], fontsize=6.5)
    ax.set_ylim(ticks[-1][0] - 0.5, ticks[0][0] + 0.75)
    ax.set_xlabel("ms after the common start")
    ax.set_title(f"(b) one iteration of each execution — the one closest to the median; Expert unit {steps_total} steps")
    ax.grid(alpha=0.3, axis="x")
    ax.legend(handles=[Patch(facecolor=EXPERT_COLOR, label="Expert unit: its denoise steps"),
                       Patch(facecolor=block_color("siglip"), label="SigLIP"),
                       Patch(facecolor=block_color("pg0"), label="PaliGemma block"),
                       Patch(facecolor="white", hatch="//", edgecolor="black", label="still restricted after the Expert completed")],
              fontsize=6.5, loc="upper right")  # the top right is empty: the serial Expert ends first


def panel_interference(ax, rows, summaries, quota_alone, which):
    single = [r for r in rows if len(r["blocks"]) == 1]
    blocks = block_order({r["vlm_blocks"] for r in single})
    run = sorted({r["run"] for r in single})[0]
    single = [r for r in single if r["run"] == run]
    steps = summaries[run]["pair"]["expert_steps"]
    quotas = sorted({int(r["quota"]) for r in single if r["quota"] and r["mode"] == "fixed"})
    executions = [("dual", "")] + [("fixed", str(q)) for q in quotas]
    width = 0.8 / len(executions)
    for k, (mode, quota) in enumerate(executions):
        ratios = []
        for block in blocks:
            paired = [r for r in single if r["vlm_blocks"] == block and r["mode"] == mode and r["quota"] == quota]
            alone = [r for r in single if r["vlm_blocks"] == block and r["mode"] == "serial" and not r["quota"]]
            if which == "block":
                measured = statistics.median(r["durations"][0] for r in paired)
                base = quota_alone[block][quota] if quota else statistics.median(r["durations"][0] for r in alone)
            else:
                measured = statistics.median(float(r["expert_done_ms"]) for r in paired)
                base = (quota_alone["expert"][str(8 - int(quota))] * steps if quota
                        else statistics.median(float(r["expert_done_ms"]) for r in alone))
            ratios.append(measured / base)
        name = NAME[mode] + (f" (VLM {quota}, Expert {8 - int(quota)} TPCs)" if quota else " (all SMs)")
        ax.bar([i + k * width for i in range(len(blocks))], ratios, width, label=name)
        print(f"({'c1' if which == 'block' else 'c2'}) {name}: " + ", ".join(f"{b} {v:.2f}" for b, v in zip(blocks, ratios)))
    ax.set_xticks([i + 0.4 - width / 2 for i in range(len(blocks))])
    ax.set_xticklabels(blocks)
    ax.axhline(1.0, color="black", linewidth=0.8)
    ax.set_ylabel("time when paired / time alone on the same resources")
    ax.set_title(("(c1) the VLM sub-block" if which == "block" else f"(c2) the Expert unit, {steps} denoise steps")
                 + ": slow-down by the pairing")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7)


def panel_loss(ax, folders):
    for folder in folders:
        rows, summaries = load([folder])
        steps = summaries[folder.name]["pair"]["expert_steps"]
        rows = [r for r in rows if r["launch"] == "stepwise" and "+" in r["vlm_blocks"]]
        quotas = sorted({int(r["quota"]) for r in rows if r["quota"] and r["mode"] in ("fixed", "return")})
        for quota in quotas:
            x = quota - 1
            fixed = statistics.median(float(r["vlm_after_expert_ms"]) for r in rows
                                      if r["mode"] == "fixed" and r["quota"] == str(quota))
            ret = [r for r in rows if r["mode"] == "return" and r["quota"] == str(quota)]
            after = statistics.median(float(r["vlm_after_expert_ms"]) for r in ret)
            waits = [float(r["return_latency_ms"]) for r in ret if r["return_latency_ms"]]
            wait = statistics.median(waits) if waits else 0.0
            ax.bar(x - 0.19, fixed, 0.36, color=EXPERT_COLOR, alpha=0.9)
            ax.bar(x + 0.19, wait, 0.36, color=RETURN_COLOR, alpha=0.35, hatch="//", edgecolor=RETURN_COLOR, linewidth=0.3)
            ax.bar(x + 0.19, after - wait, 0.36, bottom=wait, color=RETURN_COLOR, alpha=0.6)
            ax.text(x, max(fixed, after, 0) + 8, f"net {fixed - after:+.0f}", ha="center", fontsize=7)
            if not waits:
                ax.text(x + 0.19, fixed / 2, "no\nreturn", ha="center", va="center", fontsize=6)
            print(f"(d) {folder.name}, VLM {quota} TPCs: fixed {fixed:.2f}, return {after:.2f} (boundary wait {wait:.2f}), "
                  f"net {fixed - after:+.2f}" + ("" if waits else " — no return happened"))
    ax.set_xticks(range(7))
    ax.set_xticklabels([f"VLM {q}\nExpert {8 - q}" for q in range(1, 8)])
    ax.set_xlim(-0.6, 6.6)
    ax.set_ylabel("VLM time after the Expert completed, median ms")
    ax.set_title("(d) after the Expert completed: fixed partition and return")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(handles=[Patch(facecolor=EXPERT_COLOR, alpha=0.9, label="fixed partition: still limited to the end"),
                       Patch(facecolor=RETURN_COLOR, alpha=0.35, hatch="//", edgecolor=RETURN_COLOR,
                             label="return: boundary wait, still limited"),
                       Patch(facecolor=RETURN_COLOR, alpha=0.6, label="return: all TPCs after the boundary")],
              fontsize=7, loc="upper right")


def panel_makespan(ax, folders):
    for folder in folders:
        rows, summaries = load([folder])
        steps = summaries[folder.name]["pair"]["expert_steps"]
        rows = [r for r in rows if r["launch"] == "stepwise" and "+" in r["vlm_blocks"]]
        median, quotas = by_execution(rows, "makespan_ms")
        serial, dual = median[("serial", "")], median[("dual", "")]
        ax.axhline(serial, color="black", linestyle="--", linewidth=1, label=f"serial, Expert first: {serial:.0f} ms")
        ax.axhline(dual, color="gray", linestyle=":", linewidth=1.4, label=f"plain two streams: {dual:.0f} ms")
        for quota in quotas:
            x = int(quota) - 1
            for mode, dx, alpha, hatch in (("fixed", -0.19, 0.9, None), ("return", 0.19, 0.5, "//")):
                if (mode, quota) not in median:
                    continue
                value = median[(mode, quota)]
                color = EXPERT_COLOR if mode == "fixed" else RETURN_COLOR
                ax.bar(x + dx, value, 0.36, color=color, alpha=alpha, hatch=hatch, edgecolor=color, linewidth=0.3)
                ax.text(x + dx, value + 6, f"{value - serial:+.0f}", ha="center", fontsize=7)
                print(f"(e) {folder.name}, {NAME[mode]} VLM {quota} TPCs: makespan {value:.2f} ({value - serial:+.2f} vs serial)")
    ax.set_xticks(range(7))
    ax.set_xticklabels([f"VLM {q}\nExpert {8 - q}" for q in range(1, 8)])
    ax.set_xlim(-0.6, 6.6)
    ax.set_ylabel("complete execution: both finished, median ms")
    ax.set_title("(e) the complete execution against serial\n(numbers: difference from serial, ms)")
    ax.grid(alpha=0.3, axis="y")
    handles, labels = ax.get_legend_handles_labels()  # every loss run draws the serial and the dual line again
    seen = dict(zip(labels, handles))  # keeps the first of each label
    handles, labels = list(seen.values()), list(seen)
    handles += [Patch(facecolor=EXPERT_COLOR, alpha=0.9, label="fixed partition"),
                Patch(facecolor=RETURN_COLOR, alpha=0.5, hatch="//", edgecolor=RETURN_COLOR, label="return")]
    ax.legend(handles=handles, labels=labels + ["fixed partition", "return"], fontsize=7, loc="upper left")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quota", required=True, type=pathlib.Path)
    p.add_argument("--pairs", nargs="+", type=pathlib.Path, help="pair runs with single-block groups")
    p.add_argument("--loss", nargs="+", type=pathlib.Path, help="pair runs with fixed and return, stepwise")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--timeline-quota", default="4", help="VLM quota of the fixed and return timelines in (b)")
    args = p.parse_args()
    quota_alone = load_quota(args.quota)
    plt.rcParams.update({"font.size": 8})
    figure, axes = plt.subplots(2, 3, figsize=(19, 9.5))
    panel_alone(axes[0][0], args.quota)
    timeline_rows, timeline_summaries = load(args.loss)
    timeline_rows = [r for r in timeline_rows if r["launch"] == "stepwise" and "+" in r["vlm_blocks"]]
    run = sorted({r["run"] for r in timeline_rows})[0]
    quotas = sorted({int(r["quota"]) for r in timeline_rows if r["quota"]}, key=int)
    quota = str(min(quotas, key=lambda q: abs(q - int(args.timeline_quota))))
    panel_timeline(axes[0][1], [r for r in timeline_rows if r["run"] == run], timeline_summaries, run, quota)
    rows, summaries = load(args.pairs)
    panel_interference(axes[0][2], rows, summaries, quota_alone, "block")
    panel_interference(axes[1][0], rows, summaries, quota_alone, "expert")
    panel_loss(axes[1][1], args.loss)
    panel_makespan(axes[1][2], args.loss)
    steps = timeline_summaries[run]["pair"]["expert_steps"]
    figure.suptitle(f"π0.5 block graphs on the AGX Orin, locked clocks — first observation (task book §1.4); "
                    f"Expert unit = {steps} denoise steps", fontsize=11)
    figure.tight_layout()
    base = args.out.with_suffix("")
    figure.savefig(f"{base}.png", dpi=150)
    figure.savefig(f"{base}.pdf")
    print(f"wrote {base}.png / .pdf")


if __name__ == "__main__":
    main()
