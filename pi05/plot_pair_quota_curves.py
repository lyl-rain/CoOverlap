#!/usr/bin/env python3
"""The SM-sensitivity curve of the two stages together — task book §1.2's pairing: the whole VLM on a TPC quota
while the Expert unit (10 steps) holds the complement, makespan against the quota, and what the fixed partition
loses over the return. Numbers only in the companion .txt; what the shape means for the route is the experiment's
to say.

Data (AGX Orin, clocks locked, k = 8 split, contract layout 561, 30 iterations after 3 warm-ups, stepwise launches;
summary_pairs.json of pi05/pair_run.py, the whole-VLM group):
  TPC masks        results/20261210-pair-k8-contract/{a-quota-2-4-6,b-quota-1-7} (VLM 1,2,4,6,7)
                   results/20261210-pair-k8-contract-35/a-quota-3-5               (VLM 3,5)     (2026-12-10)
  Green Contexts   results/20261211-s53-compat/w-green-pair-1-4, w-green-pair-5-7               (2026-12-11)

Usage: plot_pair_quota_curves.py <out.png> <out.txt> --mask DIR [--mask DIR ...] --green DIR [--green DIR ...]
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WHOLE = "siglip+pg0+pg1+pg2+pg3+pg4+pg5+pg6"


def executions(folder):
    """{(mode, quota): makespan median} of the whole-VLM group of one pair run."""
    summary = json.loads((pathlib.Path(folder) / "summary_pairs.json").read_text())
    out = {}
    for key, entry in summary["executions"].items():
        parts = key.split("/")
        if parts[0] != WHOLE:
            continue
        quota = next((int(p.split()[0][1:]) for p in parts if p.startswith("@")), 0)
        out[(parts[1], quota)] = entry["makespan_ms"]["median"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_png")
    ap.add_argument("out_txt")
    ap.add_argument("--mask", action="append", required=True)
    ap.add_argument("--green", action="append", required=True)
    args = ap.parse_args()

    paths = {}
    for tag, folders in (("mask", args.mask), ("green", args.green)):
        merged = {}
        for folder in folders:
            for key, value in executions(folder).items():
                merged[key] = value
        paths[tag] = merged
    quotas = sorted({q for rows in paths.values() for (_, q) in rows if q})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    for tag, style, alpha in (("mask", "-", 1.0), ("green", "--", 0.75)):
        label = "TPC masks" if tag == "mask" else "green contexts"
        for mode, colour, name in (("fixed", "#c0392b", "fixed partition"), ("return", "#0a7d43", "fixed + return")):
            pts = sorted((q, v) for (m, q), v in paths[tag].items() if m == mode and q)
            axes[0].plot([q for q, _ in pts], [v for _, v in pts], style, color=colour, marker="o",
                         linewidth=1.8 if tag == "mask" else 1.1, alpha=alpha, label=f"{name} ({label})")
        serial = paths[tag].get(("serial", 0))
        dual = paths[tag].get(("dual", 0))
        axes[0].axhline(serial, color="#6b7280", linestyle=":", linewidth=1.0, alpha=alpha,
                        label=f"serial ({label}: {serial:.1f} ms)")
        axes[0].axhline(dual, color="#1158c9", linestyle=":", linewidth=1.0, alpha=alpha,
                        label=f"two streams, no partition ({dual:.1f} ms)")
    axes[0].set_xlabel("VLM's TPC quota (the Expert unit holds the complement)")
    axes[0].set_ylabel("makespan, median ms (both stages done)")
    axes[0].set_title("the two stages together vs the VLM's SM quota")
    axes[0].set_xticks(quotas)
    axes[0].set_ylim(bottom=250)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    width = 0.35
    for i, (tag, style) in enumerate((("mask", "TPC masks"), ("green", "green contexts"))):
        pts = [paths[tag].get(("fixed", q)) - paths[tag].get(("return", q))
               for q in quotas if paths[tag].get(("fixed", q)) and paths[tag].get(("return", q))]
        xs = [q for q in quotas if paths[tag].get(("fixed", q)) and paths[tag].get(("return", q))]
        bars = axes[1].bar([x + (i - 0.5) * width for x in xs], pts, width=width,
                           label=style, color="#c0392b" if tag == "mask" else "#e59866", alpha=0.6 + 0.3 * (tag == "mask"))
        for bar, v in zip(bars, pts):
            axes[1].annotate(f"{v:+.0f}", (bar.get_x() + bar.get_width() / 2, v), ha="center",
                             va="bottom" if v >= 0 else "top", fontsize=8)
    axes[1].set_xlabel("VLM's TPC quota")
    axes[1].set_ylabel("net loss = fixed − return, ms")
    axes[1].set_title("what the fixed partition costs after the Expert completed\n"
                      "(quotas 5–7: no return happened on either path)")
    axes[1].set_xticks(quotas)
    axes[1].grid(True, alpha=0.3, axis="y")
    axes[1].legend(fontsize=9)
    fig.suptitle("π0.5 pairing under an SM partition — k = 8 split, contract layout 561, 10 Expert steps, "
                 "AGX Orin clocks locked, 30 iterations", fontsize=11)
    fig.savefig(args.out_png, dpi=160)

    txt = ["makespan, median ms (the whole VLM on q TPCs, the Expert unit on the complement); serial and dual have no partition",
           f"{'path':6s} {'execution':8s} " + "".join(f"{q:>8d} TPC" for q in quotas)]
    for tag in ("mask", "green"):
        name = "mask" if tag == "mask" else "green"
        for mode in ("serial", "dual"):  # no quota dimension: one number, printed where it fits
            row = f"{name:6s} {mode:8s} " + "".join(f"{paths[tag][(mode, 0)]:10.2f}" if q == quotas[0] else f"{'':>10s}" for q in quotas)
            txt.append(row)
        for mode in ("fixed", "return"):
            row = f"{name:6s} {mode:8s} "
            row += "".join(f"{paths[tag][(mode, q)]:10.2f}" if (mode, q) in paths[tag] else f"{'—':>10s}" for q in quotas)
            txt.append(row)
    txt.append("\nnet loss = fixed − return, ms (the VLM's time after the Expert completed under the fixed quota,\n"
               "minus the same under the returned resources; §1.2):")
    for tag in ("mask", "green"):
        cells = "".join(f"{paths[tag][('fixed', q)] - paths[tag][('return', q)]:+10.1f}"
                        for q in quotas if ("fixed", q) in paths[tag] and ("return", q) in paths[tag])
        txt.append(f"  {'mask' if tag == 'mask' else 'green':6s}       {cells}   (quotas 5–7: no return on either path)")
    txt.append("\nsources: " + "; ".join(args.mask) + " | green: " + "; ".join(args.green))
    pathlib.Path(args.out_txt).write_text("\n".join(txt) + "\n")
    print(f"wrote {args.out_png} and {args.out_txt}")


if __name__ == "__main__":
    main()
