#!/usr/bin/env python3
"""The files of a window of the DRAM co-run batch (20261213-m3-dram) as a stand-in, for tests and dry runs: what
pi05/dram_pair.py writes (pairs.csv, calib.json, summary_dram_pair.json) and, of a profiled window, what
pi05/dram_nsys.py writes (quota_dram.csv, dram_table.txt). The times are the pairing grid's medians of the same day
(results/20261213-pair-grid/pair_grid.csv: the Expert unit beside one sub-block, 30 iterations a cell) where the
grid is in the tree; the GB/s are shaped like the solo cells' of 2026-12-12 (results/20261212-dram). Neither is a
measurement of what this batch measures.

    write(folder, quotas, blocks, iters, profiled=False, fail=False) -> the folder
        profiled  also quota_dram.csv and dram_table.txt (the reader's output on an nsys report)
        fail      a graph's SMs read outside its quota: the real script stops on it; the stub writes it broken, so
                  that dram_check.py refuses the window
"""
import csv
import json
import pathlib
import sys

GRID = pathlib.Path(__file__).resolve().parents[1] / "results" / "20261213-pair-grid" / "pair_grid.csv"
# without the grid in the tree: the Expert unit's and the sub-block's ms beside it, by quota, for SigLIP / a 3-layer
# / a 2-layer block — the grid's medians of 2026-12-13
FALLBACK = {1: ((156.71, 197.57), (155.06, 166.74), (152.47, 113.48)),
            2: ((166.52, 112.61), (160.80, 84.21), (157.46, 55.92)),
            3: ((175.20, 79.91), (169.04, 59.09), (165.96, 39.38)),
            4: ((192.37, 66.46), (185.54, 45.83), (182.40, 30.49)),
            5: ((227.95, 53.40), (220.35, 37.91), (217.28, 25.23)),
            6: ((297.55, 47.57), (289.28, 33.79), (286.70, 22.60)),
            7: ((542.92, 43.97), (534.77, 30.96), (532.56, 20.65))}
# a piece's GB/s alone under its quota, as the solo cells read (GPU read + write): a block at 1 / 4 / 8 TPCs, and
# the Expert's step; between them by interpolation — a shape, not the table
SOLO = {"siglip": (36.0, 115.0, 115.7), "3": (40.0, 94.0, 93.5), "2": (41.0, 93.0, 92.5), "expert": (44.0, 95.0, 95.2)}
ALL = ["siglip", "pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6"]


def kind(block):
    return "siglip" if block == "siglip" else ("3" if int(block[2:]) % 2 == 0 else "2")


def grid_times(quota, block):
    """(the Expert unit's ms, the sub-block's own) beside it, from the grid where it is in the tree"""
    if GRID.exists():
        for r in csv.DictReader(GRID.open()):
            if r["block_id"] == block and r["mode"] == "fixed" and int(r["vlm_tpcs"]) == quota:
                return float(r["expert_done_ms"]), float(r["vlm_done_ms"])
    return FALLBACK[quota][("siglip", "3", "2").index(kind(block))]


def solo_gbps(piece, tpcs):
    low, mid, high = SOLO[piece]
    return low + (mid - low) * (tpcs - 1) / 3 if tpcs <= 4 else mid + (high - mid) * (tpcs - 4) / 4


def smss(tpcs):
    return sorted(2 * tpc + i for tpc in tpcs for i in (0, 1))


def write(folder, quotas, blocks, iters, profiled=False, fail=False):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows, proof = [], {}
    for quota in quotas:
        vlm_sms, expert_sms = smss(range(quota)), smss(range(quota, 8))
        seen = {"expert": list(expert_sms), **{name: list(vlm_sms) for name in blocks}}   # the run's sub-blocks only
        if fail and quota == quotas[0]:
            seen["expert"] = list(vlm_sms)   # the Expert's graph read on the VLM's SMs: refused
        proof[str(quota)] = {"vlm_sms": vlm_sms, "expert_sms": expert_sms, "seen": seen}
        for name in blocks:
            expert_ms, vlm_ms = grid_times(quota, name)
            under = 1.01 if profiled else 1.0   # the profiler's own effect on the ms, as the solo cells read it
            makespan = max(expert_ms, vlm_ms) * under
            row_sms = expert_sms if not (fail and quota == quotas[0]) else vlm_sms
            rows.append({"block": f"co-{name}", "tpcs": quota, "expert_tpcs": 8 - quota, "sms": 2 * quota, "n": iters,
                         "median": f"{makespan:.2f}", "min": f"{makespan - 0.4:.2f}", "max": f"{makespan + 0.6:.2f}",
                         "expert_median_ms": f"{expert_ms * under:.2f}", "vlm_median_ms": f"{vlm_ms * under:.2f}",
                         "expert_sms": " ".join(map(str, row_sms)), "vlm_sms": " ".join(map(str, vlm_sms))})
    with open(folder / "pairs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    phases = [{"phase": "copy", "GB_per_s": 187.4, "ms": 2000, "bytes": 2 << 30},
              {"phase": "fill", "GB_per_s": 170.0, "ms": 2000, "bytes": 1 << 30}] if profiled else []
    (folder / "calib.json").write_text(json.dumps({"gib": 1 if profiled else 0, "phases": phases}, indent=1) + "\n")
    summary = {"environment": {"token_layout": "contract", "positions_computed": 561, "host": "jyh-orin"},
               "pair": {"quotas": {str(q): {"vlm_tpcs": list(range(q)), "expert_tpcs": list(range(q, 8))} for q in quotas},
                        "expert_steps": 10, "iters": iters, "warmup": 2, "blocks": ALL,
                        "graph_sms_alone": {}, "corun_sms": proof},
               "calibration": phases, "cells": rows}
    (folder / "summary_dram_pair.json").write_text(json.dumps(summary, indent=2) + "\n")
    if profiled:
        reader(folder)
    return folder


def reader(folder):
    """what pi05/dram_nsys.py writes on an nsys report of these cells: quota_dram.csv and dram_table.txt (its
    printed table, with the calibration lines)"""
    folder = pathlib.Path(folder)
    rows = list(csv.DictReader(open(folder / "pairs.csv")))
    dram = []
    for r in rows:
        quota, name = int(r["tpcs"]), r["block"][3:]
        # together a little above the piece with the larger traffic of the two, a little below their sum
        alone = solo_gbps(kind(name), quota) + solo_gbps("expert", 8 - quota)
        gbps = alone * 0.82
        read, write = gbps * 0.72, gbps * 0.28
        dram.append({"block": r["block"], "tpcs": quota, "replays": int(r["n"]), "ms": float(r["median"]),
                     "gpu_read_pct": f"{read / 2.048:.2f}", "gpu_write_pct": f"{write / 2.048:.2f}",
                     "gpu_gbps": f"{gbps:.1f}", "mb_per_replay": f"{gbps * float(r['median']):.1f}",
                     "dram_read_pct": f"{read / 2.048:.2f}", "dram_write_pct": f"{write / 2.048:.2f}",
                     "dram_gbps": f"{gbps:.1f}"})
    with open(folder / "quota_dram.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dram[0]))
        writer.writeheader()
        writer.writerows(dram)
    lines = [f"pairs.sqlite: 8 counters, 400000 throughput samples over 200000 ms (10.0 kHz a counter), {len(rows) + 2} ranges"]
    for r, d in zip(rows, dram):
        lines.append(f"cell {r['block']} {int(r['tpcs']):8d} {float(r['median']) * 12:9.1f} ms   gpu_r {float(d['gpu_read_pct']):6.2f} "
                     f"[ 1.00, 90.00] max   99   gpu_w {float(d['gpu_write_pct']):6.2f} [ 1.00, 40.00] max   45")
    lines += ["", "calibration: a phase's own GB/s against its counters' mean; 100 % = 204.8 GB/s is what the tables below use"]
    for phase, gbps, source, hundred in (("copy", 187.4, "92.20", 203.0), ("fill", 170.0, "84.30", 201.7)):
        lines.append(f"  {phase:7s} {gbps:7.1f} GB/s by its own count; GPU source {source} % -> "
                     f"100 % = {hundred:6.1f} GB/s; DRAM total {source} % -> 203.0 GB/s")
    (folder / "dram_table.txt").write_text("\n".join(lines) + "\n")
    return folder


if __name__ == "__main__":
    # dram_fixture.py <folder> <quotas, e.g. 2 or 1,2,3> <blocks, e.g. siglip,pg1 or all> <iters> [profiled] [fail]
    args = sys.argv[1:]
    blocks = ALL if args[2] == "all" else args[2].split(",")
    print(write(args[0], [int(x) for x in args[1].split(",")], blocks, int(args[3]), "profiled" in args[4:], "fail" in args[4:]))
