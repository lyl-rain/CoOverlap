#!/usr/bin/env python3
"""The pairing grid's per-cell table and the interference-gain heatmap, from the pairs.csv files of the batch
(results/20261213-pair-grid) and the alone curves of its quota window.

One cell = one VLM sub-block beside one full Expert job of 10 denoise steps, in one execution (serial: all SMs,
Expert first; dual: two streams, all SMs; fixed-q: the sub-block's graph on q TPCs = SMs 0..2q-1, the Expert's on
the rest). The figures per cell, over its 30 iterations — every raw iteration is in the windows' pairs.csv:
  expert_done_ms, vlm_done_ms     each side's completion, median and p99
  joint_done_ms                   the later of the two, per iteration, median and p99 (the agreed reading)
  overlap_ms                      per iteration, the spans' intersection: |0..expert_done| and
                                  [vlm_block_start..vlm_block_end], median
  expert_slowdown                 the Expert's median here / its alone median at the same TPCs (the quota
                                  window's curve, one step x the job's steps; serial and dual against 8 TPCs)
  net_gain_ms                     the serial joint's median (the same sub-block, the same window) minus this
                                  cell's joint median — what the co-run saves against running the two after
                                  each other; the heatmap's color
Fields as the step's list names them: block_id, mode, vlm_tpcs, expert_tpcs, and the medians and p99s (the
iteration column stays in pairs.csv).

Usage: pair_grid_table.py <batch folder>... --quota <quota.csv> [--out-dir DIR] [--heatmap]
                         [--also <older batch folder>...]  (the old windows are tables only, not the figure)
"""
import argparse
import csv
import json
import pathlib
import statistics

ORDER = ["siglip", "pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6"]
MODES = ["serial", "dual", "fixed"]


def med(values):
    return statistics.median(values) if values else float("nan")


def p99(values):
    s = sorted(values)
    return s[min(len(s) - 1, int(0.99 * (len(s) - 1)))] if s else float("nan")


def read_window(folder):
    rows = list(csv.DictReader(open(pathlib.Path(folder) / "pairs.csv")))
    steps = int(json.load(open(pathlib.Path(folder) / "summary_pairs.json"))["pair"]["expert_steps"])
    return rows, steps


def load_cells(folders):
    """{(block, mode, quota): {field: value}} over every window folder of the given batch folders (a folder with a
    pairs.csv of its own). A cell's rows are pooled only within one window; this batch has one window per
    sub-block set."""
    cells = {}
    for batch in folders:
        for folder in sorted(pathlib.Path(batch).iterdir()):
            if not (folder / "pairs.csv").exists() or ".attempt" in folder.name:
                continue
            rows, steps = read_window(folder)
            rows = [r for r in rows if "+" not in r["vlm_blocks"]]   # the grid is per sub-block; the whole-VLM
            if not rows:                                             # windows (a-quota-*, b-quota-*) are not it
                continue
            groups = {}
            for r in rows:
                groups.setdefault((r["vlm_blocks"], r["mode"], r["quota"]), []).append(r)
            for (block, mode, quota), rs in groups.items():
                q = int(quota) if quota else 8
                expert = [float(r["expert_done_ms"]) for r in rs]
                vlm = [float(r["vlm_done_ms"]) for r in rs]
                joint = [max(e, v) for e, v in zip(expert, vlm)]
                overlap = [max(0.0, min(e, float(r["vlm_block_end_ms"])) - max(0.0, float(r["vlm_block_start_ms"])))
                           for r, e in zip(rs, expert)]
                cells[block, mode, q] = {
                    "window": folder.name, "n": len(rs), "steps": steps,
                    "expert_done_ms": med(expert), "expert_done_ms_p99": p99(expert),
                    "vlm_done_ms": med(vlm), "vlm_done_ms_p99": p99(vlm),
                    "joint_done_ms": med(joint), "joint_done_ms_p99": p99(joint),
                    "overlap_ms": med(overlap), "overlap_ms_p99": p99(overlap)}
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=pathlib.Path)
    ap.add_argument("--quota", type=pathlib.Path, required=True, help="quota.csv of the alone curves")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/20261213-pair-grid"))
    ap.add_argument("--heatmap", action="store_true", help="draw the net-gain heatmap (needs matplotlib)")
    ap.add_argument("--also", action="append", default=[], type=pathlib.Path,
                    help="further batch folders: their windows join the table (the old mask batches)")
    args = ap.parse_args()

    alone = {}
    for r in csv.DictReader(open(args.quota)):
        alone.setdefault(r["block"], {})[int(r["tpcs"])] = float(r["median"])
    cells = load_cells(args.folders)
    old = load_cells(args.also) if args.also else {}
    for key, cell in old.items():   # the old cells fill gaps (fixed-1/7 were never measured there)
        cells.setdefault(key, cell)

    out = []
    for block in ORDER:
        serial = cells.get((block, "serial", 8))
        if not serial:
            continue
        base = serial["joint_done_ms"]
        for mode, q, vlm_tpcs, expert_tpcs in [(m, 8, 8, "8, sequential" if m == "serial" else "shared")
                                               for m in ("serial", "dual")] + \
                                              [("fixed", q, q, 8 - q) for q in (1, 2, 3, 4, 5, 6, 7)]:
            cell = cells.get((block, mode, q))
            if not cell:
                out.append({"block_id": block, "mode": mode, "vlm_tpcs": vlm_tpcs, "expert_tpcs": expert_tpcs,
                            "n": 0, "net_gain_ms": ""})
                continue
            a_q = 8 if mode in ("serial", "dual") else 8 - q
            job = alone["expert"][a_q] * cell["steps"]
            out.append({"block_id": block, "mode": mode, "vlm_tpcs": vlm_tpcs, "expert_tpcs": expert_tpcs,
                        "window": cell["window"], "n": cell["n"],
                        "expert_done_ms": round(cell["expert_done_ms"], 2), "expert_done_ms_p99": round(cell["expert_done_ms_p99"], 2),
                        "vlm_done_ms": round(cell["vlm_done_ms"], 2), "vlm_done_ms_p99": round(cell["vlm_done_ms_p99"], 2),
                        "joint_done_ms": round(cell["joint_done_ms"], 2), "joint_done_ms_p99": round(cell["joint_done_ms_p99"], 2),
                        "overlap_ms": round(cell["overlap_ms"], 2), "overlap_ms_p99": round(cell["overlap_ms_p99"], 2),
                        "expert_slowdown": round(cell["expert_done_ms"] / job, 3),
                        "net_gain_ms": round(base - cell["joint_done_ms"], 2)})
    fields = list(out[0])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "pair_grid.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out)

    lines = [f"the pairing grid, {len(out)} cells of 8 sub-blocks x 9 executions; joint = the later completion per"
             " iteration, medians over 30 iterations (p99 beside); net gain = serial joint - this cell's joint"
             " (the same sub-block, the same window); expert slowdown = the Expert's median here / its alone job at"
             " the same TPCs (the quota window's curve x the job's steps)"]
    lines.append(f"{'block':8s} {'mode':7s} {'vlm':>4s} {'exp':>4s}  {'expert':>8s} {'vlm':>8s} {'joint':>8s} {'p99':>8s}"
                 f" {'overlap':>8s} {'slow':>5s} {'net gain':>9s}")
    for row in out:
        if row["n"] == 0:
            lines.append(f"{row['block_id']:8s} {row['mode']:7s} {str(row['vlm_tpcs']):>4s} {str(row['expert_tpcs']):>4s}  — not measured")
            continue
        lines.append(f"{row['block_id']:8s} {row['mode']:7s} {str(row['vlm_tpcs']):>4s} {str(row['expert_tpcs']):>4s}  "
                     f"{row['expert_done_ms']:8.2f} {row['vlm_done_ms']:8.2f} {row['joint_done_ms']:8.2f} "
                     f"{row['joint_done_ms_p99']:8.2f} {row['overlap_ms']:8.2f} {row['expert_slowdown']:5.2f} "
                     f"{row['net_gain_ms']:+9.2f}")
    text = "\n".join(lines) + "\n"
    (args.out_dir / "pair_grid.txt").write_text(text)
    print(text, end="")

    if args.heatmap:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import TwoSlopeNorm
        quotas = [1, 2, 3, 4, 5, 6, 7]
        blocks = [b for b in ORDER if (b, "serial", 8) in cells]
        values = [[cells.get((b, "fixed", q), {}).get("joint_done_ms") for q in quotas] for b in blocks]
        gains = [[None if v is None else cells[(b, "serial", 8)]["joint_done_ms"] - v for v in row]
                 for b, row in zip(blocks, values)]
        dual = [cells.get((b, "dual", 8), {}).get("joint_done_ms") for b in blocks]
        dual = [None if v is None else cells[(b, "serial", 8)]["joint_done_ms"] - v
                for b, v in zip(blocks, dual)]
        flat = [x for row in gains for x in row if x is not None] + [x for x in dual if x is not None]
        figure, axis = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
        norm = TwoSlopeNorm(vcenter=0.0, vmin=min(0, min(flat)), vmax=max(0, max(flat)))
        import numpy as np
        image = axis.imshow(np.array([[float("nan") if v is None else v for v in row] for row in gains]),
                            cmap="RdYlGn", norm=norm, aspect="auto")
        for i, b in enumerate(blocks):
            for j, q in enumerate(quotas):
                if gains[i][j] is not None:
                    axis.text(j, i, f"{gains[i][j]:+.1f}", ha="center", va="center", fontsize=7.5)
                else:
                    axis.text(j, i, "—", ha="center", va="center", fontsize=7.5, color="gray")
            if dual[i] is not None:
                axis.text(len(quotas) + 0.8, i, f"{dual[i]:+.1f}", ha="center", va="center", fontsize=7.5,
                          color="#111111")
        axis.set_xticks(list(range(len(quotas))) + [len(quotas) + 0.8],
                        [str(q) for q in quotas] + ["dual"])
        axis.set_yticks(range(len(blocks)), blocks)
        axis.set_xlabel("TPCs the VLM sub-block runs on (of 8; the Expert job on the rest)")
        axis.set_ylabel("VLM sub-block")
        axis.set_title("co-run net gain against serial, ms of the joint completion (median of 30 iterations;\n"
                       "green = the co-run finishes earlier, red = later)")
        figure.colorbar(image, ax=axis, label="net gain, ms")
        figure.savefig(args.out_dir / "figure_pair_heatmap.png", dpi=200)
        figure.savefig(args.out_dir / "figure_pair_heatmap.pdf")
        companion = ["net gain against serial, ms (median of the joint completion; serial per sub-block):"] + \
                    [f"  {b:7s} " + " ".join(f"q{q}:{g:+7.1f}" for q, g in zip(quotas, row)
                                             if g is not None) for b, row in zip(blocks, gains)]
        (args.out_dir / "figure_pair_heatmap.txt").write_text("\n".join(companion) + "\n")
        print(f"wrote {args.out_dir / 'figure_pair_heatmap.png'}")


if __name__ == "__main__":
    main()
