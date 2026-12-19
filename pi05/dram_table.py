#!/usr/bin/env python3
"""The DRAM throughput table of the quota cells: each block alone on the full GPU and under TPC masks — the time
alone of the quota window (locked, no profiler: quota.csv of results/20261210-pair-k8-locked/a-quota-blocks) beside
the memory traffic measured with nsys's SoC metrics on 2026-12-12 (results/20261212-dram/cells/quota_dram.csv, from
pi05/dram_cells.py and pi05/dram_nsys.py). Numbers only — what they mean is the student's.

The PaliGemma blocks of the k = 8 split are of two kinds (3 layers: pg0, pg2, pg4, pg6; 2 layers: pg1, pg3, pg5);
a row is the median block of its kind, and the range of the kind is printed under the table.

Usage: dram_table.py --quota quota.csv --dram quota_dram.csv [--out table.txt]"""
import argparse
import pathlib
import statistics

KINDS = (("siglip", ("siglip",), "SigLIP"), ("pg3", ("pg0", "pg2", "pg4", "pg6"), "PaliGemma block, 3 layers"),
         ("pg2", ("pg1", "pg3", "pg5"), "PaliGemma block, 2 layers"), ("expert", ("expert",), "Expert, one denoise step"))
PEAK = 204.8


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quota", type=pathlib.Path, required=True)
    p.add_argument("--dram", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path)
    args = p.parse_args()

    def load(path, fields):
        rows = path.read_text().splitlines()
        head = rows[0].split(",")
        return {(r["block"], int(r["tpcs"])): r for r in
                (dict(zip(head, line.split(","))) for line in rows[1:] if line.strip())}

    quota = load(args.quota, ("median",))
    dram = load(args.dram, ("ms", "gpu_gbps", "mb_per_replay", "gpu_read_pct", "gpu_write_pct"))
    quotas = sorted({q for _, q in dram}, reverse=True)
    lines = [f"{'block':26s} {'TPCs':>4s} {'ms':>7s} {'GB/s':>7s} {'% of peak':>9s} {'MB a replay':>11s}  "
             f"{'read %':>7s} {'write %':>7s}"]
    table = {}
    for key, blocks, label in KINDS:
        for q in quotas:
            ms = statistics.median(float(quota[(b, q)]["median"]) for b in blocks)
            gbps = statistics.median(float(dram[(b, q)]["gpu_gbps"]) for b in blocks)
            mb = statistics.median(float(dram[(b, q)]["mb_per_replay"]) for b in blocks)
            reads = statistics.median(float(dram[(b, q)]["gpu_read_pct"]) for b in blocks)
            writes = statistics.median(float(dram[(b, q)]["gpu_write_pct"]) for b in blocks)
            table[key, q] = (ms, gbps, mb)
            lines.append(f"{label:26s} {q:4d} {ms:7.2f} {gbps:7.1f} {gbps / PEAK * 100:9.1f} {mb:11.0f}  "
                         f"{reads:7.2f} {writes:7.2f}")
        lines.append("")
    lines[-1] = ""
    lines.append("the range of a kind (its blocks' MB a replay at every quota):")
    for key, blocks, label in KINDS:
        values = [float(dram[(b, q)]["mb_per_replay"]) for b in blocks for q in quotas]
        times = [float(dram[(b, q)]["ms"]) / float(quota[(b, q)]["median"]) for b in blocks for q in quotas]
        lines.append(f"  {label:26s} {min(values):7.0f} - {max(values):7.0f} MB; ms under the profiler against the "
                     f"quota window {min(times) * 100 - 100:+.1f} % ... {max(times) * 100 - 100:+.1f} %")
    refresh = [sum(float(dram[(b, 8)]["mb_per_replay"]) for b in ("siglip", "pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6"))]
    lines.append("")
    lines.append("sums by the cells on the full GPU (arithmetic on the table, not a measurement of the sums):")
    lines.append(f"  one refresh, SigLIP + the seven blocks of the k = 8 split: {refresh[0]:.0f} MB")
    lines.append(f"  the Expert job, 10 steps: {10 * float(dram[('expert', 8)]['mb_per_replay']):.0f} MB")
    lines.append(f"  the heaviest serial period, Expert job + SigLIP: "
                 f"{10 * float(dram[('expert', 8)]['mb_per_replay']) + float(dram[('siglip', 8)]['mb_per_replay']):.0f} MB")
    for period in (180, 185, 200):
        lines.append(f"  what the peak moves in {period} ms: {PEAK * period / 1000:.0f} MB; what the streaming copy "
                     f"moved (189.7 GB/s): {189.7 * period / 1000:.0f} MB")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
