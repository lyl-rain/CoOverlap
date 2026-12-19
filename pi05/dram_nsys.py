#!/usr/bin/env python3
"""The memory controller's DRAM throughput over each NVTX range of an nsys report, from the report's sqlite export.

nsys with `--soc-metrics=true` samples the SoC's hardware counters (10 kHz on this board); the memory controller's
counts come as Throughput %, "of the peak sustained rate" — read and write apart, by source (GPU, CPU, DBB) and as
the total. They are not bytes: this chip has no byte counters (ncu's GA10B registry has no dram__bytes_*). So the
percentages are turned into GB/s with the peak they are a percentage of: 204.8 GB/s, the memory controller's rate at
its locked clock (3199 MHz x 2 x 32 B = 204.7 GB/s), which the calibration of 2026-12-12 found from two loads whose
bytes are exact (dram_probe.py: copy 187.4 GB/s read 92.2 %, fill 170.0 GB/s read 84.3 % -> 203.2 and 201.9 GB/s
per 100 %, 1 % apart: a counter reports whole percent). With --probe (dram_probe.py's or dram_cells.py's json) that
check is printed again for the report at hand.

Per range and counter: samples, mean, p5, p50, p95, max. A sample inside nested ranges counts in each of them
(--prefix narrows the printed table; the two sections below look their ranges up by name).
With --cells (dram_cells.py's csv) each cell's counters stand beside its replay's time: GB/s while the graph ran,
and the bytes one replay moved (GB/s x ms — the time as measured under the profiler, in the same run).

Usage (plain python3, no torch):
  nsys export --type sqlite --force-overwrite true -o OUT.sqlite OUT.nsys-rep           (or give the .nsys-rep here)
  dram_nsys.py OUT.sqlite [--probe calib.json] [--prefix "cell "] [--cells cells.csv [--dram-out quota_dram.csv]]
                           [--all-metrics] [--out table.json]"""
import argparse
import bisect
import csv
import json
import pathlib
import sqlite3
import statistics
import subprocess
import sys

PEAK_GB_PER_S = 204.8            # what 100 % stands for: the memory controller at its locked clock
THROUGHPUT = (0, 1, 2, 3, 4, 5, 6, 7)   # CPU, GPU, DBB, DRAM; read, write
SHORT = {0: "cpu_r", 1: "cpu_w", 2: "gpu_r", 3: "gpu_w", 4: "dbb_r", 5: "dbb_w", 6: "dram_r", 7: "dram_w"}


def table(c, wanted):
    """The report's table of that name, whatever its case."""
    for name in [r[0] for r in c.execute("select name from sqlite_master where type='table'")]:
        if name.upper() == wanted.upper():
            return name
    sys.exit(f"no table {wanted} in this export")


def ranges_of(c):
    """(start, end, text) of every NVTX range with a text, by start."""
    nvtx, strings = table(c, "NVTX_EVENTS"), table(c, "StringIds")
    text = f"coalesce(e.text, (select s.value from {strings} s where s.id = e.textId))"
    rows = [(s, e, t) for s, e, t in c.execute(
        f"select e.start, e.end, {text} from {nvtx} e where e.end is not null and e.end > e.start") if t]
    return sorted(rows)


def percentile(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def mean(row, metric):
    v = row.get(str(metric)) or row.get(metric)
    return v["mean"] if v else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report", type=pathlib.Path, help="the .sqlite export, or the .nsys-rep to export first")
    p.add_argument("--probe", type=pathlib.Path, help="dram_probe.py's or dram_cells.py's json: print the calibration")
    p.add_argument("--prefix", default="", help="prints only the ranges whose text starts with it")
    p.add_argument("--cells", type=pathlib.Path, help="dram_cells.py's csv: each cell's GB/s and bytes a replay")
    p.add_argument("--dram-out", type=pathlib.Path, help="where the cells' table is written as csv")
    p.add_argument("--all-metrics", action="store_true", help="every counter the report has, not only the throughput ones")
    p.add_argument("--out", type=pathlib.Path, help="every range's counters as json")
    args = p.parse_args()

    path = args.report
    if path.suffix == ".nsys-rep":
        path = path.with_suffix(".sqlite")
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "-o", str(path),
                        str(args.report)], check=True)
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(c.execute(f"select metricId, metricName from {table(c, 'TARGET_INFO_SOC_METRICS')}"))
    keep = set(names) if args.all_metrics else set(THROUGHPUT) & set(names)
    ranges = ranges_of(c)
    if not ranges:
        sys.exit("no NVTX range in the report")
    starts = [r[0] for r in ranges]
    reach = []   # the latest end among the ranges 0..i: a sample after it lies in none of them
    for _, e, _ in ranges:
        reach.append(e if not reach else max(reach[-1], e))
    samples = {}   # range index -> metricId -> values
    first = last = total = 0
    for t, m, v in c.execute(f"select timestamp, metricId, value from {table(c, 'SOC_METRICS')}"):
        if m not in keep:
            continue
        first = first or t
        last = t
        total += 1
        i = bisect.bisect_right(starts, t) - 1
        while i >= 0 and reach[i] >= t:
            if ranges[i][1] >= t:
                samples.setdefault(i, {}).setdefault(m, []).append(v)
            i -= 1
    seconds = (last - first) / 1e9
    print(f"{path.name}: {len(names)} counters, {total} throughput samples over {seconds * 1000:.0f} ms "
          f"({total / max(1e-9, seconds) / len(keep) / 1000:.1f} kHz a counter), {len(ranges)} ranges")
    rows = {}
    for i, (s, e, text) in enumerate(ranges):
        cells = []
        row = {"text": text, "ms": (e - s) / 1e6}
        for m in sorted(keep):
            v = samples.get(i, {}).get(m)
            if not v:
                continue
            row[m] = {"n": len(v), "mean": statistics.fmean(v), "p5": percentile(v, 0.05), "p50": percentile(v, 0.5),
                      "p95": percentile(v, 0.95), "max": max(v)}
            cells.append(f"{SHORT.get(m, m):6s} {row[m]['mean']:6.2f} [{row[m]['p5']:5.2f},{row[m]['p95']:6.2f}]"
                         f" max {row[m]['max']:5.0f}")
        rows[i] = row
        if text.startswith(args.prefix):   # the calibration's phases and the cells are looked up by name below
            print(f"{text:22s} {row['ms']:9.1f} ms " + (" ".join(cells) if cells else "no sample"))
    if args.out:
        args.out.write_text(json.dumps({"report": path.name, "peak_gb_per_s": PEAK_GB_PER_S,
                                        "counters": {str(k): v for k, v in names.items()},
                                        "ranges": [rows[i] for i in sorted(rows)]}, indent=1) + "\n")

    if args.probe:
        phase_rows = {}
        for i in sorted(rows):
            phase_rows.setdefault(rows[i]["text"], rows[i])
        print(f"\ncalibration: a phase's own GB/s against its counters' mean; 100 % = {PEAK_GB_PER_S} GB/s is what "
              f"the tables below use")
        for phase in json.loads(args.probe.read_text())["phases"]:
            r = phase_rows.get(phase["phase"])
            if not r or phase["bytes"] == 0:
                continue
            gpu = mean(r, 2) + mean(r, 3)
            dram = mean(r, 6) + mean(r, 7)
            print(f"  {phase['phase']:7s} {phase['GB_per_s']:7.1f} GB/s by its own count; GPU source {gpu:6.2f} % -> "
                  f"100 % = {phase['GB_per_s'] / gpu * 100 if gpu else float('nan'):6.1f} GB/s; DRAM total {dram:6.2f} % -> "
                  f"{phase['GB_per_s'] / dram * 100 if dram else float('nan'):6.1f} GB/s")

    if args.cells:
        cells = {f"cell {r['block']} {r['tpcs']}": r for r in csv.DictReader(args.cells.open())}
        print(f"\ncells: GB/s = (GPU read + GPU write) % x {PEAK_GB_PER_S / 100:.3f}; a replay's MB = GB/s x its ms "
              f"under the profiler")
        out = []
        for i in sorted(rows):
            r, cell = rows[i], cells.get(rows[i]["text"])
            if not cell:
                continue
            gpu_gbps = (mean(r, 2) + mean(r, 3)) * PEAK_GB_PER_S / 100
            out.append({"block": cell["block"], "tpcs": int(cell["tpcs"]), "replays": int(cell["n"]),
                        "ms": float(cell["median"]), "gpu_read_pct": mean(r, 2), "gpu_write_pct": mean(r, 3),
                        "gpu_gbps": gpu_gbps, "mb_per_replay": gpu_gbps * float(cell["median"]),
                        "dram_read_pct": mean(r, 6), "dram_write_pct": mean(r, 7),
                        "dram_gbps": (mean(r, 6) + mean(r, 7)) * PEAK_GB_PER_S / 100})
        print(f"  {'block':7s} {'TPCs':>4s} {'ms':>8s} {'read %':>7s} {'write %':>8s} {'GB/s':>7s} {'MB a replay':>11s}")
        for o in out:
            print(f"  {o['block']:7s} {o['tpcs']:4d} {o['ms']:8.2f} {o['gpu_read_pct']:7.2f} {o['gpu_write_pct']:8.2f} "
                  f"{o['gpu_gbps']:7.1f} {o['mb_per_replay']:11.1f}")
        if args.dram_out and out:
            with open(args.dram_out, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(out[0]))
                writer.writeheader()
                writer.writerows(out)
            print(f"wrote {args.dram_out}")


if __name__ == "__main__":
    main()
