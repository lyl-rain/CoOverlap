#!/usr/bin/env python3
"""The first-observation figure (plot_observation.py) for a split whose single-block groups come from several pair
runs, in the token layout the runs say. The baseline split of 2026-12-10 — SigLIP + 3,2,3,2,3,2,3, eight sub-blocks —
takes two lock windows for its single-block groups, and the runs are in the contract layout.

plot_observation.py draws panel (c) from the first --pairs folder only and labels SigLIP "three images", as in
openpi's layout. Here every --pairs folder's sub-blocks go into panel (c), and SigLIP's label and the title name the
positions the quota run computed. The other panels are plot_observation.py's. Numbers as measured, nothing fitted.

Usage: plot_baseline.py --quota quota.csv --pairs <run folder>... --loss <run folder>... --out figure.png
"""
import argparse
import json
import pathlib
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import plot_observation as po  # noqa: E402
from pair_table import load, load_quota  # noqa: E402


def layout_of(quota_path):
    """(SigLIP's label, the layout as the title names it) from the quota run's own summary."""
    path = quota_path.parent / "summary_quota.json"
    environment = json.load(open(path))["environment"] if path.exists() else {}
    computed, prompt = environment.get("positions_computed"), environment.get("prompt_tokens")
    views = round((computed - prompt) / 256) if computed and prompt else None
    label = f"SigLIP, {views} views" if views else "SigLIP"
    split = environment.get("block_layers")
    return label, (f"{environment.get('token_layout', '?')} layout, {computed} positions"
                   + (f"; SigLIP + {len(split)} PaliGemma blocks of {','.join(map(str, split))} layers"
                      f" (k = {len(split) + 1})" if split else ""))


def panel_alone(ax, quota_path, siglip_label):
    """plot_observation.panel_alone with SigLIP's label as the layout has it."""
    alone = load_quota(quota_path)
    tpcs = sorted(alone["expert"], key=int)
    labels = {"siglip": siglip_label, "expert": "Expert, one denoise step"}
    for block in po.block_order(alone) + ["expert"]:
        ax.plot(tpcs, [alone[block][str(t)] for t in tpcs], "o-", color=po.block_color(block),
                label=labels.get(block, f"PaliGemma block {block}"))
    ax.set_xlabel("TPCs the block runs on (of 8)")
    ax.set_ylabel("time alone, median ms")
    ax.set_title("(a) each block alone under every quota")
    ax.set_xticks(tpcs)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def panel_interference(ax, rows, summaries, quota_alone, which):
    """plot_observation.panel_interference over every run: each sub-block lies in one of the pair runs."""
    single = [r for r in rows if len(r["blocks"]) == 1]
    blocks = po.block_order({r["vlm_blocks"] for r in single})
    steps = {summaries[r["run"]]["pair"]["expert_steps"] for r in single}
    if len(steps) != 1:
        raise SystemExit(f"the pair runs name different Expert units: {sorted(steps)}")
    steps = steps.pop()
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
        name = po.NAME[mode] + (f" (VLM {quota}, Expert {8 - int(quota)} TPCs)" if quota else " (all SMs)")
        ax.bar([blocks.index(block) + k * width for block in blocks], ratios, width, label=name)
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
    """plot_observation.panel_loss, with the quotas at which no return can happen drawn as what they are: there the
    VLM is over before the Expert, so nothing is limited after it (task book §1.4: such a range is kept as it is) —
    not as bars below zero."""
    top, over = 0.0, []
    for folder in folders:
        rows, summaries = load([folder])
        rows = [r for r in rows if r["launch"] == "stepwise" and "+" in r["vlm_blocks"]]
        quotas = sorted({int(r["quota"]) for r in rows if r["quota"] and r["mode"] in ("fixed", "return")})
        for quota in quotas:
            x = quota - 1
            fixed = statistics.median(float(r["vlm_after_expert_ms"]) for r in rows
                                      if r["mode"] == "fixed" and r["quota"] == str(quota))
            ret = [r for r in rows if r["mode"] == "return" and r["quota"] == str(quota)]
            after = statistics.median(float(r["vlm_after_expert_ms"]) for r in ret)
            waits = [float(r["return_latency_ms"]) for r in ret if r["return_latency_ms"]]
            if not waits:  # the Expert finished after the last sub-block had started
                over.append((x, abs(after)))  # drawn below, neighbouring ones at different heights
                print(f"(d) {folder.name}, VLM {quota} TPCs: the VLM is over {abs(after):.0f} ms before the Expert — "
                      f"nothing is limited after it, no return happened")
                continue
            wait = statistics.median(waits)
            ax.bar(x - 0.19, fixed, 0.36, color=po.EXPERT_COLOR, alpha=0.9)
            ax.bar(x + 0.19, wait, 0.36, color=po.RETURN_COLOR, alpha=0.35, hatch="//", edgecolor=po.RETURN_COLOR, linewidth=0.3)
            ax.bar(x + 0.19, after - wait, 0.36, bottom=wait, color=po.RETURN_COLOR, alpha=0.6)
            ax.text(x, max(fixed, after) + 8, f"net {fixed - after:+.0f}", ha="center", fontsize=7)
            top = max(top, fixed, after)
            print(f"(d) {folder.name}, VLM {quota} TPCs: fixed {fixed:.2f}, return {after:.2f} (boundary wait {wait:.2f}), "
                  f"net {fixed - after:+.2f}")
    for index, (x, ms) in enumerate(over):
        ax.axvspan(x - 0.45, x + 0.45, color="lightgray", alpha=0.6, linewidth=0)
        ax.text(x, top * 0.42 * (index % 2), f"VLM over\n{ms:.0f} ms before\nthe Expert", ha="center", va="bottom",
                fontsize=6.5, color="dimgray")
    ax.set_ylim(0, top * 1.18)
    ax.set_xticks(range(7))
    ax.set_xticklabels([f"VLM {q}\nExpert {8 - q}" for q in range(1, 8)])
    ax.set_xlim(-0.6, 6.6)
    ax.set_ylabel("VLM time after the Expert completed, median ms")
    ax.set_title("(d) after the Expert completed: fixed partition and return")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(handles=[Patch(facecolor=po.EXPERT_COLOR, alpha=0.9, label="fixed partition: still limited to the end"),
                       Patch(facecolor=po.RETURN_COLOR, alpha=0.35, hatch="//", edgecolor=po.RETURN_COLOR,
                             label="return: boundary wait, still limited"),
                       Patch(facecolor=po.RETURN_COLOR, alpha=0.6, label="return: all TPCs after the boundary"),
                       Patch(facecolor="lightgray", label="the VLM is over before the Expert: nothing left to limit")],
              fontsize=7, loc="upper right")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quota", required=True, type=pathlib.Path)
    p.add_argument("--pairs", nargs="+", type=pathlib.Path, help="pair runs with single-block groups")
    p.add_argument("--loss", nargs="+", type=pathlib.Path, help="pair runs with fixed and return, stepwise")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--timeline-quota", default="4", help="VLM quota of the fixed and return timelines in (b)")
    args = p.parse_args()
    quota_alone = load_quota(args.quota)
    siglip_label, layout = layout_of(args.quota)
    plt.rcParams.update({"font.size": 8})
    figure, axes = plt.subplots(2, 3, figsize=(19, 9.5))
    panel_alone(axes[0][0], args.quota, siglip_label)
    timeline_rows, timeline_summaries = load(args.loss)
    timeline_rows = [r for r in timeline_rows if r["launch"] == "stepwise" and "+" in r["vlm_blocks"]]
    run = sorted({r["run"] for r in timeline_rows})[0]
    quotas = sorted({int(r["quota"]) for r in timeline_rows if r["quota"]}, key=int)
    quota = str(min(quotas, key=lambda q: abs(q - int(args.timeline_quota))))
    po.panel_timeline(axes[0][1], [r for r in timeline_rows if r["run"] == run], timeline_summaries, run, quota)
    # the legend in the free right third of the panel: where plot_observation puts it, it covered the end of the
    # Expert bar of the first two rows (seen 2026-12-11); a legend under the axes is hidden by the panel below.
    # The panel's legend is made of patches it names itself, so its handles are read back from it.
    legend = axes[0][1].get_legend()
    right = axes[0][1].get_xlim()[1]
    axes[0][1].set_xlim(0, right * 1.45)
    axes[0][1].legend(legend.legend_handles, [t.get_text() for t in legend.get_texts()], fontsize=6.5,
                      loc="center right", frameon=True)
    rows, summaries = load(args.pairs)
    panel_interference(axes[0][2], rows, summaries, quota_alone, "block")
    panel_interference(axes[1][0], rows, summaries, quota_alone, "expert")
    panel_loss(axes[1][1], args.loss)
    po.panel_makespan(axes[1][2], args.loss)
    steps = timeline_summaries[run]["pair"]["expert_steps"]
    figure.suptitle(f"π0.5 block graphs on the AGX Orin, locked clocks — first observation (task book §1.4); "
                    f"Expert unit = {steps} denoise steps; {layout}", fontsize=11)
    figure.tight_layout()
    base = args.out.with_suffix("")
    figure.savefig(f"{base}.png", dpi=150)
    figure.savefig(f"{base}.pdf")
    print(f"wrote {base}.png / .pdf")


if __name__ == "__main__":
    main()
