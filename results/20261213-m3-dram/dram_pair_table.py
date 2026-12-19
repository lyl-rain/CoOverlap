#!/usr/bin/env python3
"""The closing table of the DRAM co-run batch (2026-12-13, results/20261213-m3-dram): the DRAM throughput of every
co-run cell — the Expert unit beside one VLM sub-block at VLM 1-7 TPCs — against the two pieces alone at the same
quotas (results/20261212-dram: the solo cells, read under nsys the same way). Throughput is the GPU's read + write
as % of the peak, in GB/s (100 % = 204.8 GB/s, each report's own calibration); what a cell moved is GB/s x its ms
under the profiler, so "MB a co-run" beside "MB alone" says whether running together moved other bytes than the
sum of the pieces (caches, or the Expert unit's ten launches). The ms are the profiler's, not performance numbers;
where --pairs names results/m3/profiles/pair_profile.csv, the pair tool's times stand beside them.
Exit 1 when a window is missing.

Usage: dram_pair_table.py <batch folder> --solo <folder of the solo cells: quota_dram.csv> [--pairs pair_profile.csv]
        (frozen with the batch: code/dram_pair_table.py)"""
import argparse
import csv
import json
import pathlib
import sys
import unicodedata

BLOCKS = ["siglip", "pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6"]
KINDS = (("SigLIP", ("siglip",)), ("3 层", ("pg0", "pg2", "pg4", "pg6")), ("2 层", ("pg1", "pg3", "pg5")))


def shown(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def pad(text, width):
    return text + " " * max(0, width - shown(text))


def rpad(text, width):
    return " " * max(0, width - shown(text)) + text


def main(folder, solo, pairs):
    folder, problems, lines = pathlib.Path(folder), [], []
    window = folder / "dram"
    if not (window / "quota_dram.csv").exists():
        print(f"dram: not measured (no {window / 'quota_dram.csv'})", file=sys.stderr)
        return 1
    co = {(r["block"], int(r["tpcs"])): r for r in csv.DictReader(open(window / "quota_dram.csv"))}
    cells = {(r["block"], int(r["tpcs"])): r for r in csv.DictReader(open(window / "pairs.csv"))}
    alone = {(r["block"], int(r["tpcs"])): r for r in csv.DictReader(open(pathlib.Path(solo) / "quota_dram.csv"))} \
        if solo and (pathlib.Path(solo) / "quota_dram.csv").exists() else {}
    tool = {}
    if pairs and pathlib.Path(pairs).exists():
        for r in csv.DictReader(pathlib.Path(pairs).open()):
            if r["tool"] == "pair_run.py" and r["timing"] == "cuda_event" and r["granularity"] == "one sub-block" \
                    and r["execution"] == "fixed":
                tool[(r["block"], int(r["vlm_tpcs"]))] = (float(r["expert_co_ms"]), float(r["vlm_co_ms"]))
    summary = json.load(open(window / "summary_dram_pair.json"))
    calib = {p["phase"]: p for p in summary.get("calibration", [])}
    env = summary["environment"]
    lines += ["M3 — the DRAM traffic under co-execution: the Expert unit (10 steps) beside one VLM sub-block at VLM 1-7 TPCs "
              "(2026-12-13, under nsys --soc-metrics, clocks locked)",
              f"board {env.get('host')} / {env.get('device')}; checkpoint "
              f"{pathlib.PurePosixPath(env.get('checkpoint', '')).name} (layout {env.get('checkpoint_layout')}); "
              f"{env.get('token_layout')} layout, {env.get('positions_computed')} positions; torch {env.get('torch')}; "
              f"python {env.get('python')}",
              f"calibration in this report: " + "; ".join(f"{name} {p['GB_per_s']:.1f} GB/s by its own count" for name, p in calib.items())
              + " (100 % = 204.8 GB/s, as results/20261212-dram found it)",
              "", "GB/s = GPU 读 + GPU 写，占峰值的百分比 × 2.048；MB = GB/s × 剖析下的毫秒数。独自 = 子块在 VLM 的 TPC 上 + Expert 的一步在其余 TPC 上"
              "（results/20261212-dram 的单元，一步的 GB/s 即整个任务的）。"]
    head = (pad("VLM", 4) + pad("Expert", 7) + pad("子块", 8) + rpad("共执行 GB/s", 12) + rpad("读 / 写", 14)
            + rpad("独自之和", 10) + rpad("共/独", 7) + rpad("MB 一次共执行", 13) + rpad("MB 独自", 9) + rpad("共/独", 7)
            + rpad("Expert ms", 10) + rpad("子块 ms", 9) + rpad("配对工具", 16))
    lines += ["", head]
    if not alone:
        lines.append("  (没有独自单元的表: --solo 未给出或 " + str(solo) + " 没有 quota_dram.csv)")
    kinds = {}
    for quota in range(1, 8):
        for name in BLOCKS:
            r = co.get((f"co-{name}", quota))
            if r is None:
                problems.append(f"co-{name} {quota}: no cell in quota_dram.csv")
                continue
            gbps = float(r["gpu_gbps"])
            piece, step = alone.get((name, quota)), alone.get(("expert", 8 - quota))
            if piece and step:
                total = float(piece["gpu_gbps"]) + float(step["gpu_gbps"])
                mb_alone = float(piece["mb_per_replay"]) + 10 * float(step["mb_per_replay"])
                alone_text = f"{total:8.1f}"
                ratios = f"{gbps / total:7.2f}"
                mb_text, mb_ratio = f"{mb_alone:9.1f}", f"{float(r['mb_per_replay']) / mb_alone:7.2f}"
            else:
                total, alone_text, ratios, mb_text, mb_ratio = None, "        —", "      —", "        —", "      —"
            cell = cells[(f"co-{name}", quota)]
            theirs = tool.get((name, quota))
            text = (pad(str(quota), 4) + pad(str(8 - quota), 7) + pad(name, 8) + rpad(f"{gbps:8.1f}", 12)
                    + rpad(f"{float(r['gpu_read_pct']):5.1f} / {float(r['gpu_write_pct']):5.1f}", 14) + rpad(alone_text, 10)
                    + rpad(ratios, 7) + rpad(f"{float(r['mb_per_replay']):9.1f}", 13) + rpad(mb_text, 9) + rpad(mb_ratio, 7)
                    + rpad(f"{float(cell['expert_median_ms']):8.2f}", 10) + rpad(f"{float(cell['vlm_median_ms']):7.2f}", 9)
                    + rpad(f"{theirs[0]:.1f} / {theirs[1]:.1f}" if theirs else "—", 16))
            lines.append("  " + text)
            kinds.setdefault((quota, "SigLIP" if name == "siglip" else ("3 层" if int(name[2:]) % 2 == 0 else "2 层")), []).append(
                (gbps, total))
    lines += ["", pad("每类周期的平均（SigLIP / 3 层 / 2 层）", 44) + rpad("共执行 GB/s", 26) + rpad("独自之和", 26) + rpad("共/独", 20)]
    for quota in range(1, 8):
        groups = [kinds.get((quota, kind), []) for kind, _ in KINDS]
        def avg(values, digits=1):
            values = [v for v in values if v is not None]
            return f"{sum(values) / len(values):6.{digits}f}" if values else "     —"

        ratios = [[g[0] / g[1] for g in group if g[1] is not None] for group in groups]
        lines.append(pad(f"VLM {quota} / Expert {8 - quota} TPC", 44)
                     + rpad(" / ".join(avg([g[0] for g in group]) for group in groups), 26)
                     + rpad(" / ".join(avg([g[1] for g in group]) for group in groups), 26)
                     + rpad(" / ".join(avg(r, 2) for r in ratios), 20))
    lines += ["", "ms 两列是剖析下的时间（不是性能数字）；「配对工具」= results/m3/profiles 里同一单元的 Expert / 子块时间（CUDA event，无剖析），"
              "同一单元有多组窗口时取表中的最后一组（配对网格）。"
              "MB 一次共执行 = 共执行的 GB/s × 该次的 makespan；MB 独自 = 子块独自一次 + Expert 一步独自 × 10。"]
    print("\n".join(lines))
    if problems:
        print("\nNOT AS THE BATCH MEASURES:\n" + "\n".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=pathlib.Path)
    p.add_argument("--solo", default="")
    p.add_argument("--pairs", default="")
    a = p.parse_args()
    sys.exit(main(a.folder, a.solo, a.pairs))
