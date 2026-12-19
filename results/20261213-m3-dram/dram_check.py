#!/usr/bin/env python3
"""What the windows of the DRAM co-run batch (20261213-m3-dram) must hold, read from their own files. Prints the key
figures and exits 1 when something is not what the batch measures.

Usage: dram_check.py smoke  <run folder> <iters> [--pairs pair_profile.csv] [--clock FILE --log FILE]
       dram_check.py window <run folder> <iters> <quotas, e.g. 1,2,3,4,5,6,7> [--table dram_table.txt]
                                       [--pairs pair_profile.csv] [--clock FILE --log FILE]
smoke   the run without the profiler: pairs.csv has one row a sub-block of --groups with n = iters and the SMs of the
        quota in both columns; the summary's proof says every graph ran on its quota's SMs, alone and together; and,
        where --pairs holds the pair tool's cell of the same quota and sub-block (results/m3/profiles), the Expert
        unit's and the sub-block's medians are the pair tool's within TOLERANCE: the launch of pi05/dram_pair.py is
        the pair tool's cell, without its start gate.
window  the run under nsys: as the smoke for every quota and every sub-block; and with --table (pi05/dram_nsys.py's
        output on the report): quota_dram.csv a row a cell with its GB/s, and the calibration — the copy and the fill
        whose bytes are exact — puts 100 % of the GPU's counters at 204.8 GB/s within 3 %. Under the profiler the ms
        are read against the pair tool's within a twelfth (they are not performance numbers; this only says the
        profiler did not change what ran).
--clock / --log   the driver's samples through the window and the window's log: every sample at the fixed
        frequencies, the lock's lines too (pi05/m3.py's readers)."""
import argparse
import csv
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pi05" if (HERE / "pi05" / "m3.py").exists() else HERE.parents[1] / "pi05"))
import m3  # noqa: E402

BLOCKS = ["siglip", "pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6"]
TOLERANCE = 0.03        # smoke: against the pair tool's cell, no profiler
PROFILER_TOLERANCE = 0.12   # window: the profiler's own effect on the ms
PEAK = 204.8            # GB/s: what 100 % of the counters stands for (results/20261212-dram)
CALIBRATION = 0.03

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("kind", choices=["smoke", "window"])
p.add_argument("folder", type=pathlib.Path)
p.add_argument("iters", type=int)
p.add_argument("quotas", nargs="?", default="")
p.add_argument("--table", type=pathlib.Path)
p.add_argument("--pairs", type=pathlib.Path)
p.add_argument("--clock", type=pathlib.Path)
p.add_argument("--log", type=pathlib.Path)
args = p.parse_args()
problems = []


def want(condition, message):
    if not condition:
        problems.append(message)


def smss(tpcs):
    return sorted(2 * tpc + i for tpc in tpcs for i in (0, 1))


summary = json.load(open(args.folder / "summary_dram_pair.json"))
rows = list(csv.DictReader(open(args.folder / "pairs.csv")))
pair = summary["pair"]
quotas = [int(x) for x in args.quotas.split(",") if x] if args.kind == "window" else [int(q) for q in pair["quotas"]]
names = BLOCKS if args.kind == "window" else [name for name in BLOCKS if any(r["block"] == f"co-{name}" for r in rows)]
want(len(rows) == len(quotas) * len(names) == len({(r["block"], r["tpcs"]) for r in rows}),
     f"{len(rows)} cells in pairs.csv, {len(quotas) * len(names)} expected ({len(quotas)} quotas x {len(names)} sub-blocks)")
want(pair["expert_steps"] == 10, f"the Expert unit is {pair['expert_steps']} step(s), the batch's is 10")
want(summary["environment"]["token_layout"] == "contract" and summary["environment"]["positions_computed"] == 561,
     f"token layout {summary['environment']['token_layout']}, {summary['environment']['positions_computed']} positions")
cells = {(r["block"], int(r["tpcs"])): r for r in rows}
tool = {}
if args.pairs and args.pairs.exists():
    for r in csv.DictReader(args.pairs.open()):
        if r["tool"] == "pair_run.py" and r["timing"] == "cuda_event" and r["granularity"] == "one sub-block" \
                and r["execution"] == "fixed":
            tool[(r["block"], int(r["vlm_tpcs"]))] = (float(r["expert_co_ms"]), float(r["vlm_co_ms"]))
compared = 0
for quota in quotas:
    proof = pair["corun_sms"][str(quota)]
    vlm_sms, expert_sms = proof["vlm_sms"], proof["expert_sms"]   # SMs, as the script writes them
    # the script witnesses the graphs of the run's sub-blocks (the window's: all eight; a smoke's: its two)
    want(sorted(proof["seen"]) == sorted(["expert", *names])
         and all(proof["seen"][name] == vlm_sms for name in names) and proof["seen"]["expert"] == expert_sms,
         f"VLM {quota} TPCs: a graph was not seen on its quota's SMs, or a graph is missing from the proof: {proof['seen']}")
    for name in names:
        r = cells.get((f"co-{name}", quota))
        want(r is not None, f"no cell co-{name} {quota} in pairs.csv")
        if r is None:
            continue
        want(int(r["n"]) == args.iters, f"co-{name} {quota}: {r['n']} timed replays, {args.iters} expected")
        want([int(x) for x in r["expert_sms"].split()] == expert_sms and [int(x) for x in r["vlm_sms"].split()] == vlm_sms,
             f"co-{name} {quota}: SMs in the row are not the quota's")
        reference = tool.get((name, quota))
        if reference is None:
            continue
        compared += 1
        tolerance = TOLERANCE if args.kind == "smoke" else PROFILER_TOLERANCE
        for mark, mine in (("the Expert unit", float(r["expert_median_ms"])), ("the sub-block", float(r["vlm_median_ms"]))):
            theirs = reference[0 if mark == "the Expert unit" else 1]
            want(abs(mine / theirs - 1) <= tolerance,
                 f"co-{name} {quota}: {mark} {mine:.2f} ms here, the pair tool's {theirs:.2f} (tolerance {tolerance:.0%})")
text = f"{len(rows)} cells; {compared} read against the pair tool's cells"
if args.kind == "window":
    dram = list(csv.DictReader(open(args.folder / "quota_dram.csv")))
    want(len(dram) == len(rows) and {(r["block"], int(r["tpcs"])) for r in dram} == set(cells),
         f"{len(dram)} cells in quota_dram.csv, {len(rows)} in pairs.csv")
    want(dram and all(0 < float(r["gpu_gbps"]) < 230 for r in dram), "a cell's GB/s is not between 0 and 230")
    if args.table and args.table.exists():
        found = re.findall(r"(copy|fill)\s+([\d.]+) GB/s by its own count; GPU source\s+([\d.]+) % ->\s+100 % =\s+([\d.]+) GB/s",
                           args.table.read_text())
        want({f[0] for f in found} == {"copy", "fill"}, f"the calibration lines: {found}")
        for phase, _, _, hundred in found:
            want(abs(float(hundred) / PEAK - 1) <= CALIBRATION,
                 f"calibration {phase}: 100 % = {hundred} GB/s, not {PEAK} within {CALIBRATION:.0%}")
        text += "; calibration 100 % = " + ", ".join(f"{phase} {hundred} GB/s" for phase, _, _, hundred in found)
    else:
        problems.append(f"no dram_nsys.py table at {args.table}")
    want(summary["calibration"], "the profiled run holds no calibration phases")
if args.clock and args.clock.exists():
    samples = m3.clock_samples(args.clock.read_text())
    want(samples and all(s[0] == m3.CLOCKS["gpu_hz"] and s[1] == [m3.CLOCKS["cpu_khz"]] * 3 and s[2] == m3.CLOCKS["emc_hz"]
                         for s in samples), f"{len(samples)} samples; not all at the fixed frequencies: {samples[:2]}")
    locked = m3.log_clocks(args.log.read_text(errors="replace")) if args.log and args.log.exists() else {}
    want(locked.get("gpu_hz") and all(cur == lo == hi == m3.CLOCKS["gpu_hz"] for cur, lo, hi in locked["gpu_hz"]),
         f"the lock's GPU lines: {locked.get('gpu_hz')}")
    want(locked.get("cpu_khz") and len(locked["cpu_khz"]) == 3
         and all(cur == lo == hi == m3.CLOCKS["cpu_khz"] for cur, lo, hi in locked["cpu_khz"]),
         f"the lock's CPU lines: {locked.get('cpu_khz')}")
    want(locked.get("emc_hz") and all(cur == lo == hi == m3.CLOCKS["emc_hz"] for cur, lo, hi in locked["emc_hz"]),
         f"the lock's EMC lines: {locked.get('emc_hz')}")
    text += f"; {len(samples)} samples at the fixed frequencies"
else:
    problems.append(f"no .clock file at {args.clock}")
if problems:
    print("  DRAM CHECK FAILED: " + "; ".join(problems))
    sys.exit(1)
print(f"  dram check passed ({args.kind}): {text}; " + " ".join(
    f"co-{name} {quota}: Expert {float(cells[(f'co-{name}', quota)]['expert_median_ms']):.2f} ms, sub-block "
    f"{float(cells[(f'co-{name}', quota)]['vlm_median_ms']):.2f} ms" for quota in quotas for name in names
    if (f"co-{name}", quota) in cells)[:900])
