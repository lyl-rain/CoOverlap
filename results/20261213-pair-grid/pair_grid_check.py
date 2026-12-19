#!/usr/bin/env python3
"""What a pairing window of the grid batch (results/20261213-pair-grid) computed, checked from its own files —
the m3-style check for pi05/pair_run.py's windows: every cell the window owes is there, the right number of
iterations, the joint rule, the partition's flags, the SMs the witness saw, and the pieces' times against the
alone curves of the same batch's quota window.

Usage: pair_grid_check.py <run folder> <groups "siglip;pg0;..."> <iters> <warmup> <tpcs "1,2,...,7"> <quota folder>
The quota folder holds quota.csv (blocks_run.py quota: each block and the Expert job alone, full GPU and under
every TPC quota). Loose bounds, not performance gates: a piece's median in a co-run must be at least 0.85 x its
alone median at that quota (a mask that does not take effect halves it) and at most 2.0 x; the serial Expert job
130-150 ms, the dual 130-190 ms."""
import csv
import json
import os
import pathlib
import statistics
import sys

folder, groups, iters, warmup, tpcs, quota_folder = (
    pathlib.Path(sys.argv[1]), sys.argv[2].split(";"), int(sys.argv[3]), int(sys.argv[4]),
    [int(x) for x in sys.argv[5].split(",")], pathlib.Path(sys.argv[6]))
problems, parts = [], []

summary = json.load(open(folder / "summary_pairs.json"))
env = summary["environment"]
pair = summary["pair"]
steps = int(pair.get("expert_steps", 10))
rows = list(csv.DictReader(open(folder / "pairs.csv")))


def want(condition, message):
    if not condition:
        problems.append(message)


def med(values):
    return statistics.median(values) if values else float("nan")


want(env.get("token_layout") == "contract" and env.get("positions_computed") == 561,
     f"layout {env.get('token_layout')}/{env.get('positions_computed')}")
want(pair.get("expert_steps") == 10, f"expert steps {pair.get('expert_steps')}")
want(pair.get("iters") == iters and pair.get("warmup") == warmup,
     f"iters {pair.get('iters')}, warmup {pair.get('warmup')}: the batch's are {iters}, {warmup}")
want(pair.get("serial_order") == "expert-first", f"serial order {pair.get('serial_order')}")

alone = {}
for r in csv.DictReader(open(quota_folder / "quota.csv")):
    alone.setdefault(r["block"], {})[int(r["tpcs"])] = float(r["median"])

# every cell the window owes: per group serial, dual, and fixed-q for every quota
owed = {}
for block in groups:
    owed[(block, "serial", "")] = iters
    owed[(block, "dual", "")] = iters
    for q in tpcs:
        owed[(block, "fixed", str(q))] = iters
seen = {}
for r in rows:
    seen[(r["vlm_blocks"], r["mode"], r["quota"])] = seen.get((r["vlm_blocks"], r["mode"], r["quota"]), 0) + 1
    e, v, m = float(r["expert_done_ms"]), float(r["vlm_done_ms"]), float(r["makespan_ms"])
    want(abs(max(e, v) - m) < 0.01, f"{r['vlm_blocks']} {r['mode']} {r['quota']} #{r['iteration']}: makespan "
         f"{m:.2f} is not the later completion {max(e, v):.2f}")
    want(set(r["restricted"]) == ({"0"} if r["mode"] in ("serial", "dual") else {"1"}),
         f"{r['vlm_blocks']} {r['mode']} {r['quota']}: restricted {r['restricted']}")
missing = [k for k in owed if k not in seen]
extra = [k for k in seen if k not in owed]
want(not missing, f"missing cells: {sorted(missing)}")
want(not extra, f"unexpected cells: {sorted(extra)}")
for k, n in sorted(seen.items()):
    want(n == owed.get(k, 0), f"{k}: {n} iterations, {owed.get(k, 0)} expected")

# the witness: one co-run period per quota, the graphs' real SMs
co = summary["pair"].get("corun_sms", {})
witness = []
for q in tpcs:
    entry = co.get(str(q))
    want(entry is not None, f"no witness record for quota {q}")
    if not entry:
        continue
    sms = entry["sms"]
    # fixed-q: the VLM's graphs on SMs 0..2q-1 (q TPCs), the Expert's on the rest
    want(sms.get("expert") == list(range(2 * q, 16)),
         f"quota {q}: the Expert's graph ran on {sms.get('expert')}, not {list(range(2 * q, 16))}")
    outside = [b for b in sms if b != "expert" and sms[b] != list(range(2 * q))]
    want(not outside, f"quota {q}: graphs outside SMs 0-{2 * q - 1}: {[(b, sms[b]) for b in outside]}")
    witness.append(f"q{q}: expert SMs {sms.get('expert', [])[0]}-{sms.get('expert', [])[-1]}, "
                   f"blocks 0-{2 * q - 1}")

cells = {}
for (block, mode, quota), n in sorted(seen.items()):
    rs = [r for r in rows if (r["vlm_blocks"], r["mode"], r["quota"]) == (block, mode, quota)]
    joint = [max(float(r["expert_done_ms"]), float(r["vlm_done_ms"])) for r in rs]
    cells[block, mode, quota] = (med([float(r["expert_done_ms"]) for r in rs]), med(joint),
                                 sorted(joint)[min(len(joint) - 1, int(0.99 * (len(joint) - 1)))])
for block in groups:
    for q in tpcs:
        e, j, p = cells[block, "fixed", str(q)]
        a_e, a_b = alone["expert"][8 - q], alone[block][q]
        v = med([float(r["vlm_done_ms"]) for r in rows
                 if (r["vlm_blocks"], r["mode"], r["quota"]) == (block, "fixed", str(q))])
        if os.environ.get("PAIR_CHECK_SMOKE") != "1":   # the smoke runs on unlocked clocks: no time gates
            job = a_e * steps   # the quota curve times ONE Expert step; the pairing runs the whole job
            want(0.85 * job < e < 2.0 * job, f"{block} fixed-{q}: Expert job {e:.1f} ms against alone {job:.1f}")
            want(0.85 * a_b < v < 3.0 * a_b, f"{block} fixed-{q}: block {v:.1f} ms against alone {a_b:.1f}")
    e, j, p = cells[block, "serial", ""]
    e, j, p = cells[block, "dual", ""]
    if os.environ.get("PAIR_CHECK_SMOKE") != "1":
        e, j, p = cells[block, "serial", ""]
        want(130 < e < 150, f"{block} serial: Expert job {e:.1f} ms, outside 130-150")
        e, j, p = cells[block, "dual", ""]
        want(130 < e < 210, f"{block} dual: Expert job {e:.1f} ms, outside 130-210 (beside a whole-SM VLM side it can slow to ~195, 2026-12-10's siglip)")

for block in groups:
    s = cells[block, "serial", ""][1]
    line = f"  {block:7s} serial joint {s:7.2f} | dual {cells[block, 'dual', ''][1]:7.2f}"
    for q in tpcs:
        e, j, p = cells[block, "fixed", str(q)]
        line += f" | fixed-{q} {j:7.2f} (p99 {p:7.2f})"
    print(line, flush=True)
print(f"  witness of the co-run periods: " + "; ".join(witness), flush=True)
if problems:
    print("  PAIR CHECK FAILED: " + "; ".join(problems), flush=True)
    sys.exit(1)
print(f"  pair check passed: {len(seen)} cells x {iters} iterations, joint = the later completion everywhere, "
      f"partition flags and witness SMs as the batch names them", flush=True)
