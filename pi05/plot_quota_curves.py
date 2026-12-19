#!/usr/bin/env python3
"""The SM-sensitivity curves of the π0.5 blocks: each block alone on 1..8 TPCs (quota response), beside the
same under CUDA Green Contexts. Numbers only in the companion .txt; what the curves mean for the route is
the experiment's to say.

Data (both on the AGX, clocks locked, 20 replays a cell, the k = 8 split 3,2,3,2,3,2,3, contract layout 561,
the SM witness inside every timed graph):
  TPC masks        results/20261210-pair-k8-locked/a-quota-blocks/quota.csv        (2026-12-10 15:13–15:14)
  Green Contexts   results/20261211-s53-compat/w-green-quota/quota.csv             (2026-12-11 19:28–19:29)

Usage: plot_quota_curves.py <mask quota.csv> [<green quota.csv>] <out.png> <out.txt>
matplotlib from the Mac's miniforge pytorch env (system python3 has none).
"""
import csv
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUPS = (  # legend label -> blocks, colour
    ("SigLIP", ("siglip",), "#c0392b"),
    ("3-layer sub-block (pg0/2/4/6)", ("pg0", "pg2", "pg4", "pg6"), "#1158c9"),
    ("2-layer sub-block (pg1/3/5)", ("pg1", "pg3", "pg5"), "#0e8f80"),
    ("one Expert step", ("expert",), "#7d3c98"),
)


def load(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        rows.setdefault(r["block"], {})[int(r["tpcs"])] = float(r["median"])
    return rows


def main():
    mask_path, out_png, out_txt = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[-2]), pathlib.Path(sys.argv[-1])
    green_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 3 and sys.argv[2].endswith(".csv") else None
    mask, green = load(mask_path), (load(green_path) if green_path else None)
    quotas = sorted({q for values in mask.values() for q in values})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    lines = []
    for label, blocks, colour in GROUPS:
        for i, block in enumerate(blocks):
            common = dict(color=colour, marker="o" if not i else ("s" if i == 1 else "^"),
                          linewidth=1.6 if not i else 0.8, alpha=1.0 if not i else 0.55,
                          label=label if not i else None, zorder=3 if not i else 2)
            axes[0].plot(quotas, [mask[block][q] for q in quotas], linestyle="-", **common)
            if green:
                axes[0].plot(quotas, [green[block][q] for q in quotas if q in green[block]],
                             linestyle="--", marker="", linewidth=0.8, alpha=0.55, color=colour, zorder=1)
        full = sum(mask[b][8] for b in blocks) / len(blocks)
        rel = [sum(mask[b][q] for b in blocks) / len(blocks) / full for q in quotas]
        axes[1].plot(quotas, rel, color=colour, marker="o", linewidth=1.6, label=label)
        lines.append((label, colour, full))
    axes[1].plot(quotas, [8 / q for q in quotas], color="#6b7280", linewidth=1.0, linestyle=":",
                 label="ideal (time ∝ 1/TPCs)")
    for ax, ylab in ((axes[0], "median ms (alone on the quota)"), (axes[1], "time on q TPCs / time on 8")):
        ax.set_xlabel("VLM's TPC quota (the Expert: the complement in the co-runs)")
        ax.set_xticks(quotas)
        ax.set_ylabel(ylab)
        ax.grid(True, alpha=0.3)
    axes[0].set_title("every block alone, TPC masks (solid) vs green contexts (dashed)")
    axes[1].set_title("relative to its own time on all 8 TPCs")
    axes[1].set_yscale("log")
    axes[1].set_yticks([1, 1.25, 1.5, 2, 3, 4])
    axes[1].get_yaxis().set_major_formatter(plt.ScalarFormatter())
    axes[0].legend(fontsize=9, loc="upper right")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("π0.5 blocks' SM sensitivity — k = 8 split (SigLIP + 3,2,3,2,3,2,3 layers), contract layout 561, "
                 "AGX Orin clocks locked, 20 replays a cell", fontsize=11)
    fig.savefig(out_png, dpi=160)

    txt = [f"source: {mask_path}" + (f" (green: {green_path})" if green else ""),
           "median ms, each block alone on q TPCs (the witness node inside every timed graph);",
           "rel = mean of the group's blocks at q / mean at 8 (log scale in the right panel)\n"]
    txt.append(f"{'group':30s} " + "".join(f"{q:>7d} TPC" for q in quotas) + "   ratios rel")
    for label, blocks, _ in GROUPS:
        cells = "".join(f"{sum(mask[b][q] for b in blocks) / len(blocks):9.2f}" for q in quotas)
        full = sum(mask[b][8] for b in blocks) / len(blocks)
        rels = "".join(f"{sum(mask[b][q] for b in blocks) / len(blocks) / full:9.3f}" for q in quotas)
        txt.append(f"{label:30s} {cells}   {rels}")
    if green:
        txt.append("\ngreen / mask, per block and quota (1.000 = the two paths agree):")
        names = sorted(mask)
        txt.append(f"{'block':8s} " + "".join(f"{q:>7d}" for q in quotas if q != 8))
        for name in names:
            txt.append(f"{name:8s} " + "".join(
                f"{green[name][q] / mask[name][q]:7.3f}" for q in quotas if q != 8 and q in green[name]))
    txt.append("\nExpert x-multiple 8->1 TPC: %.2f; SigLIP %.2f; a 3-layer block %.2f; a 2-layer block %.2f" % (
        mask["expert"][1] / mask["expert"][8], mask["siglip"][1] / mask["siglip"][8],
        sum(mask[b][1] for b in ("pg0", "pg2", "pg4", "pg6")) / sum(mask[b][8] for b in ("pg0", "pg2", "pg4", "pg6")),
        sum(mask[b][1] for b in ("pg1", "pg3", "pg5")) / sum(mask[b][8] for b in ("pg1", "pg3", "pg5"))))
    out_txt.write_text("\n".join(txt) + "\n")
    print(f"wrote {out_png} and {out_txt}")


if __name__ == "__main__":
    main()
