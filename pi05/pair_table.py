#!/usr/bin/env python3
"""Tables of one or several §1.2 pair runs (pairs.csv of pi05/pair_run.py). Numbers only; what they mean is the
experiment's to say.

Usage: pair_table.py <run folder> [<run folder> ...] [--mark vlm_after_expert_ms] [--quota quota.csv]

  1  every execution: median [min, max] of each mark, and how the boundaries came out
  2  the main mark — the VLM's time after the Expert completed (the user's choice of 2026-12-09) — of the
     executions beside each other, per group and launch discipline, with every pairwise difference
  3  the complete execution — the Expert unit and the VLM group both finished (makespan) — of every execution
     beside the serial one (task book §2.1, "the complete execution gets faster", here for the pair)
  4  the partition loss of task book §1.2, for every group and quota that has both a fixed and a return
     execution. §1.2: the partition loss is the extra completion time of the same subsequent work under the
     fixed quota relative to restored resources; the net loss deducts the boundary wait and the setup cost the
     return needs. Here "the same subsequent work" is everything of the VLM after the Expert completed, and
     "restored resources" is the measured return path; so
         net = fixed - return,        gross = net + boundary wait + setup cost.
     A quota at which the Expert finished after the last sub-block had started has no return: it is listed as such.
  5  the per-sub-block pairing table of task book §3.2 from single-block groups: each VLM sub-block beside the
     Expert unit, in dual and in fixed partitions, as a ratio of its time alone — on the full GPU, and (with
     --quota) alone under the same number of TPCs, which separates the quota's own slowdown from the co-run's.
     Those alone-under-quota figures are the lowest-n-TPC curves of blocks_run.py; the Expert's partition here is
     the highest TPCs — the same count, taken as symmetric.
"""
import argparse
import csv
import json
import pathlib
import statistics

MARKS = ("expert_done_ms", "vlm_done_ms", "makespan_ms", "vlm_after_expert_ms", "vlm_gap_ms")
MODES = ("serial", "dual", "fixed", "return")


def stats(values):
    return {"n": len(values), "median": statistics.median(values), "min": min(values), "max": max(values)}


def cell(entry, width=7):
    return f"{entry['median']:8.2f} [{entry['min']:{width}.2f}, {entry['max']:{width}.2f}]"


def gap_cell(entry):
    return f"{entry['median']:6.3f} [{entry['min']:.3f}, {entry['max']:.3f}]"


def number(value, width=9):
    return f"{value:{width}.2f}" if value == value else " " * (width - 1) + "–"


def floats(text):
    return [float(x) for x in text.split()] if text else []


def quota_order(quota):
    return int(quota) if quota else 0


def load(folders):
    rows, summaries = [], {}
    for folder in folders:
        path = folder / "summary_pairs.json"
        if path.exists():
            summaries[folder.name] = json.load(open(path))
        for row in csv.DictReader(open(folder / "pairs.csv", newline="")):
            row = {k: v for k, v in row.items() if k != "gaps"}
            # runs before the --groups option have no vlm_blocks column: they used the whole prefix
            row["vlm_blocks"] = row.get("vlm_blocks") or "siglip+pg0+pg1+pg2"
            row["run"], row["blocks"] = folder.name, row["vlm_blocks"].split("+")
            starts, ends = floats(row["vlm_block_start_ms"]), floats(row["vlm_block_end_ms"])
            row["durations"] = [e - s for s, e in zip(starts, ends)]
            rows.append(row)
    return rows, summaries


def group_rows(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return groups


def group_label(label):
    """A group's name as table 1 prints it: with many blocks the names joined by '+' do not fit its column, and cut
    off they read as another group — 'all 8 sub-blocks' then."""
    count = len(label.split("+"))
    return label if count <= 4 else f"all {count} sub-blocks"


def table_every_execution(rows):
    print("\n1. Every execution: median [min, max] in ms")
    print(f"  {'run':14s} {'group':18s} {'launch':9s} {'exec':7s} {'quota':6s} {'n':>3s}  {'expert done':26s} "
          f"{'vlm done':26s} {'vlm after expert':26s} {'gap':18s} {'return latency':20s}  after-Expert block  restricted")
    groups = group_rows(rows, ("run", "vlm_blocks", "launch", "mode", "quota"))
    for (run, blocks, launch, mode, quota), group in sorted(
            groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], quota_order(kv[0][4]), kv[0][3])):
        entry = {mark: stats([float(r[mark]) for r in group]) for mark in MARKS}
        latencies = [float(r["return_latency_ms"]) for r in group if r["return_latency_ms"]]
        pattern = ", ".join(sorted({r["restricted"] for r in group}))
        after_block = ", ".join(sorted({r["after_expert_block"] for r in group}))
        latency = f"{statistics.median(latencies):7.2f} [{min(latencies):.2f}, {max(latencies):.2f}]" if latencies else ""
        print(f"  {run[:14]:14s} {group_label(blocks):18s} {launch:9s} {mode:7s} {quota or '-':6s} {len(group):3d}  "
              f"{cell(entry['expert_done_ms']):26s} {cell(entry['vlm_done_ms']):26s} "
              f"{cell(entry['vlm_after_expert_ms']):26s} {gap_cell(entry['vlm_gap_ms']):18s} {latency:20s}  "
              f"{after_block:6s}  {pattern}")


def by_execution(group, mark):
    """Median of one mark per (execution, quota), and the quotas in ascending order."""
    values = {}
    for row in group:
        values.setdefault((row["mode"], row["quota"]), []).append(float(row[mark]))
    median = {key: statistics.median(v) for key, v in values.items()}
    return median, sorted({q for _, q in median if q}, key=int)


def whole_group_runs(rows):
    for (run, label, launch), group in sorted(group_rows(rows, ("run", "vlm_blocks", "launch")).items()):
        if len(label.split("+")) > 1:  # with one sub-block the VLM is over before or while the Expert runs
            yield run, label, launch, group


def table_main_mark(rows, mark):
    for run, label, launch, group in whole_group_runs(rows):
        median, quotas = by_execution(group, mark)
        print(f"\n2. {mark}, medians in ms — run {run}, group {label}, launch {launch}")
        print(f"  {'execution':8s} {'no partition':>13s}" + "".join(f"   VLM {q} TPC" for q in quotas))
        for mode in MODES:
            if any(key[0] == mode for key in median):
                print(f"  {mode:8s} {number(median.get((mode, ''), float('nan')), 11)}"
                      + "".join(f"  {number(median.get((mode, q), float('nan')))}" for q in quotas))
        print("  pairwise differences, second minus first (ms):")
        for quota in quotas:
            present = [mode for mode in MODES if (mode, quota) in median or (mode, "") in median]
            line = [f"    VLM {quota} TPC:"]
            for i, a in enumerate(present):
                for b in present[i + 1:]:
                    first = median.get((a, quota), median.get((a, "")))
                    second = median.get((b, quota), median.get((b, "")))
                    line.append(f"{b} - {a} = {second - first:8.2f}")
            print("  ".join(line))
        if ("dual", "") in median and ("serial", "") in median:
            print(f"    no partition: dual - serial = {median[('dual', '')] - median[('serial', '')]:.2f}")


def table_makespan(rows):
    print("\n3. Complete execution — Expert unit and VLM group both finished (makespan), medians in ms;")
    print("   in brackets the difference from the serial execution of the same run, group and launch")
    cell = 19
    for run, label, launch, group in whole_group_runs(rows):
        median, quotas = by_execution(group, "makespan_ms")
        serial = median.get(("serial", ""), float("nan"))
        print(f"  run {run}, group {label}, launch {launch}")
        print(f"    {'execution':8s} {'no partition':>{cell}s}" + "".join(f"   VLM {q} TPC".rjust(cell - 3) for q in quotas))
        for mode in MODES:
            keys = [(mode, "")] + [(mode, q) for q in quotas]
            if not any(key in median for key in keys):
                continue
            print(f"    {mode:8s} " + "   ".join(
                f"{median[key]:7.2f} ({median[key] - serial:+8.2f})".rjust(cell) if key in median else " " * cell
                for key in keys))


def table_loss(rows, summaries):
    print("\n4. Partition loss after the Expert completed (task book §1.2), stepwise, medians in ms")
    print("   net = fixed - return: the same sub-blocks — those not yet started when the Expert completed — with the")
    print("   return as the restored path. gross = net + boundary wait + setup. setup = one graph launch + one stepwise gap.")
    for (run, blocks), group in sorted(group_rows([r for r in rows if r["launch"] == "stepwise"], ("run", "vlm_blocks")).items()):
        if "+" not in blocks:  # a single sub-block: nothing is left to run after the Expert
            continue
        steps = summaries.get(run, {}).get("pair", {}).get("expert_steps", "?")
        print(f"  run {run}, group {blocks}, Expert unit {steps} step(s)")
        print(f"    {'VLM TPCs':8s} {'fixed':>9s} {'return':>9s} {'net = f - r':>12s} {'boundary wait':>14s} {'setup':>8s} "
              f"{'gross':>9s}   {'Expert done (fixed)':>20s}   return: restricted pattern")
        costs = summaries.get(run, {}).get("cpu_cost_us", {})
        for quota in sorted({r["quota"] for r in group if r["quota"]}, key=int):
            fixed = [r for r in group if r["mode"] == "fixed" and r["quota"] == quota]
            ret = [r for r in group if r["mode"] == "return" and r["quota"] == quota]
            if not fixed or not ret:
                continue
            after = {mode: statistics.median(float(r["vlm_after_expert_ms"]) for r in g)
                     for mode, g in (("fixed", fixed), ("return", ret))}
            pattern = ", ".join(sorted({r["restricted"] for r in ret}))
            expert_done = statistics.median(float(r["expert_done_ms"]) for r in fixed)
            net = after["fixed"] - after["return"]
            latencies = [float(r["return_latency_ms"]) for r in ret if r["return_latency_ms"]]
            if not latencies:  # the Expert finished after the last sub-block had started: nothing was returned
                print(f"    {quota:8s} {after['fixed']:9.2f} {after['return']:9.2f} {net:12.2f}   no return happened: the Expert "
                      f"finished after the last sub-block had started (restricted {pattern}, Expert done {expert_done:.1f} ms)")
                continue
            wait = statistics.median(latencies)
            launch = costs.get("graph_launch_vlm_masked", costs.get("graph_launch_vlm_full", {"median": float("nan")}))
            gap = statistics.median(float(r["vlm_gap_ms"]) for r in ret)
            setup = launch["median"] / 1000 + gap
            print(f"    {quota:8s} {after['fixed']:9.2f} {after['return']:9.2f} {net:12.2f} {wait:14.2f} {setup:8.3f} "
                  f"{net + wait + setup:9.2f}   {expert_done:20.2f}   {pattern}")


def table_subblocks(rows, summaries, quota_alone):
    groups = group_rows([r for r in rows if len(r["blocks"]) == 1], ("run", "vlm_blocks", "launch", "mode", "quota"))
    if not groups:
        return
    print("\n5. Per-sub-block pairing (task book §3.2): each VLM sub-block alone beside the Expert unit — times in ms,")
    print("   then as a ratio of its time alone on the full GPU and alone under the same number of TPCs (--quota)")
    print("   'steps by its end': Expert steps finished by the time the sub-block ended, and the time they took — the Expert's")
    print("   progress inside the co-run; 'co-run ms' = min(Expert done, sub-block end)")
    print(f"  {'run':14s} {'sub-block':10s} {'exec':7s} {'quota':6s} {'Expert done':>11s} {'sub-block':>10s}"
          f"   {'steps by its end':>16s} {'co-run ms':>10s} {'ms / step':>10s}   {'Expert / full':>13s} {'block / full':>12s}"
          f"   {'Expert / quota':>14s} {'block / quota':>13s}")
    for (run, block, launch, mode, quota), group in sorted(
            groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], quota_order(kv[0][4]), kv[0][3])):
        alone = [r for r in rows if r["run"] == run and r["vlm_blocks"] == block and r["launch"] == launch
                 and r["mode"] == "serial" and not r["quota"]]
        if not alone:
            continue
        expert_done = statistics.median(float(r["expert_done_ms"]) for r in group)
        block_time = statistics.median(r["durations"][0] for r in group)
        full_e = statistics.median(float(r["expert_done_ms"]) for r in alone)
        full_b = statistics.median(r["durations"][0] for r in alone)
        quota_e = quota_b = float("nan")
        if quota and quota_alone:
            steps = summaries.get(run, {}).get("pair", {}).get("expert_steps")
            if steps and str(8 - int(quota)) in quota_alone.get("expert", {}):
                quota_e = quota_alone["expert"][str(8 - int(quota))] * steps
            quota_b = quota_alone.get(block, {}).get(quota, float("nan"))
        # the time both were in flight: the serial execution runs one after the other, so it has none
        windows, by_end = [], []
        for r in group:
            start, end = floats(r["vlm_block_start_ms"])[0], floats(r["vlm_block_end_ms"])[0]
            windows.append(max(0.0, min(float(r["expert_done_ms"]), end) - start))
            by_end.append(sum(1 for x in floats(r["expert_step_end_ms"]) if x <= end))
        window, by_end = statistics.median(windows), statistics.median(by_end)
        steps = summaries.get(run, {}).get("pair", {}).get("expert_steps") or 0
        steps_cell = f"{by_end:9.0f} / {steps:<4d}" if window else f"{'–':9s} / {'-':<4s}"
        print(f"  {run[:14]:14s} {block:10s} {mode:7s} {quota or '-':6s} {expert_done:11.2f} {block_time:10.2f}"
              f"   {steps_cell} {window:10.2f} {number(window / by_end if by_end and window else float('nan'), 10)}"
              f"   {expert_done / full_e:13.2f} {block_time / full_b:12.2f}   {number(expert_done / quota_e, 14)} "
              f"{number(block_time / quota_b, 13)}")


def load_quota(path):
    if not path:
        return {}
    alone = {}
    for row in csv.DictReader(open(path, newline="")):
        alone.setdefault(row["block"], {})[row["tpcs"]] = float(row["median"])
    return alone


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", type=pathlib.Path)
    p.add_argument("--mark", default="vlm_after_expert_ms")
    p.add_argument("--quota", type=pathlib.Path, help="quota.csv of blocks_run.py: each block alone under each quota")
    args = p.parse_args()
    rows, summaries = load(args.folders)
    print(f"{len(rows)} iteration rows from {', '.join(f.name for f in args.folders)}; the main mark is {args.mark}")
    table_every_execution(rows)
    table_main_mark(rows, args.mark)
    table_makespan(rows)
    table_loss(rows, summaries)
    table_subblocks(rows, summaries, load_quota(args.quota))


if __name__ == "__main__":
    main()
