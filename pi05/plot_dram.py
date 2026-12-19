#!/usr/bin/env python3
"""The SM response curve of each block with its measured DRAM throughput beside it — two panels, numbers as
measured, nothing fitted:
  (a) time alone on the full GPU and under every TPC quota (the quota window of 2026-12-10, locked, no profiler);
  (b) the DRAM throughput of the same cells while the block ran alone (nsys SoC metrics, 2026-12-12: the memory
      traffic of the GPU source, read + write, the mean over 20 replays), against the peak of 204.8 GB/s and the
      streaming copy's rate taken in the same report.
The PaliGemma blocks of the k = 8 split are of two kinds (3 layers, 2 layers); a line is the median block of its
kind. Labels and layout are placeholders; the figure for the paper is the student's.

Usage (the python with matplotlib): plot_dram.py --quota quota.csv --dram quota_dram.csv --out figure.png"""
import argparse
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KINDS = (("siglip", ("siglip",), "SigLIP", "#2e8b57"),
         ("pg3", ("pg0", "pg2", "pg4", "pg6"), "PaliGemma block, 3 layers", "#1f4e9c"),
         ("pg2", ("pg1", "pg3", "pg5"), "PaliGemma block, 2 layers", "#7ca8e2"),
         ("expert", ("expert",), "Expert, one denoise step", "#c0392b"))
PEAK = 204.8


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quota", type=pathlib.Path, required=True)
    p.add_argument("--dram", type=pathlib.Path, required=True)
    p.add_argument("--copy-gbps", type=float, default=189.7, help="the streaming copy's rate in the same report")
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()

    def load(path):
        rows = path.read_text().splitlines()
        head = rows[0].split(",")
        return {(r["block"], int(r["tpcs"])): r for r in
                (dict(zip(head, line.split(","))) for line in rows[1:] if line.strip())}

    quota, dram = load(args.quota), load(args.dram)
    quotas = sorted({q for _, q in dram})
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
    lines = []
    for _, blocks, label, color in KINDS:
        ms = [statistics.median(float(quota[(b, q)]["median"]) for b in blocks) for q in quotas]
        gbps = [statistics.median(float(dram[(b, q)]["gpu_gbps"]) for b in blocks) for q in quotas]
        left.plot(quotas, ms, "o-", color=color, label=label)
        right.plot(quotas, gbps, "o-", color=color, label=label)
        lines.append(label + ": " + "; ".join(
            f"{q} TPCs {m:.2f} ms, {g:.1f} GB/s" for q, m, g in zip(quotas, ms, gbps)))
    left.set_xlabel("TPCs the block runs on (of 8)")
    left.set_ylabel("time alone, median ms")
    left.set_title("(a) each block alone under every quota")
    right.axhline(PEAK, color="black", linestyle=":", linewidth=1, label=f"peak, {PEAK:.1f} GB/s")
    right.axhline(args.copy_gbps, color="gray", linestyle="--", linewidth=1,
                  label=f"streaming copy, {args.copy_gbps:.1f} GB/s")
    right.set_xlabel("TPCs the block runs on (of 8)")
    right.set_ylabel("DRAM throughput while alone, GB/s")
    right.set_ylim(0, PEAK * 1.08)
    right.set_title("(b) the DRAM throughput of the same cells")
    for ax in (left, right):
        ax.set_xticks(quotas)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    figure.savefig(args.out, dpi=200)
    figure.savefig(args.out.with_suffix(".pdf"))
    args.out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
