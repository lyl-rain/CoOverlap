#!/usr/bin/env python3
"""The comparison table of period replays (run folders of pi05/replay_run.py): one line per window, each
configuration pooled under its budget, and the configurations of one budget side by side. The main mark is the
period response from the planned release to the host's completion notification (period_response_wall_ms); a period
is a violation when it is above P. Numbers only — what they say about the budget or the route is the student's
reading.

  1  per window: periods, violations, the response, SigLIP's periods apart, the refresh's ready time
  2  per budget and configuration, the windows pooled: violations over the periods (with the 3 / n bound when
     there are none), the response and the slack left to the deadline, the decomposition (wake-up, Expert job,
     launch and notification), the periods per composition with their slack, the complete refresh's ready time
     — the tool's reading (the period's end, both pieces) and, where they differ, at the VLM's end (§7.2)
  3  per budget, the configurations side by side: k, violations, the response, the two sides of a co-run period,
     the returns, the refresh's ready time at the period's end (the tool's reading) and at the VLM's end (§7.2)
  4  the lead-in of every window: the cold start, listed apart
  5  per configuration and budget, the interferences side by side (no interference first): the violations, the
     response, the Expert job, the wake-up and the launch, the refresh's ready time against the clean windows

A configuration is what a replay ran, from its own summary: the mode (--co-run), the quota, the split, the plan,
and the interference beside it (--interference; none in a clean window). Sections 2 and 3 keep the interferences
apart. Usage: replay_table.py <run folder>...    (each: summary_replay.json, periods_P*.csv, leadin_P*.csv,
refreshes_P*.csv)
"""
import csv
import json
import pathlib
import statistics
import sys
from collections import Counter

MAIN = "period_response_wall_ms"
BASELINE = (3, 2, 3, 2, 3, 2, 3)  # the baseline split, the user's decision of 2026-12-10


def quantile(values, q):
    """Linear interpolation between order statistics — the definition of replay_run.distribution."""
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def figures(values):
    return {"n": len(values), "min": min(values), "median": quantile(values, 0.5), "p99": quantile(values, 0.99),
            "p999": quantile(values, 0.999), "max": max(values)} if values else None


def longest_run(flags):
    longest = streak = 0
    for flag in flags:
        streak = streak + 1 if flag else 0
        longest = max(longest, streak)
    return longest


def read(folder):
    summary = json.load(open(folder / "summary_replay.json"))
    runs = []
    for path in sorted(folder.glob("periods_P*.csv")):
        period = float(path.stem.split("_P")[1])
        rows = list(csv.DictReader(open(path, newline="")))
        for row in rows:
            row["blocks"] = row.get("blocks") or row["block"]  # the files before --plan have one sub-block a period
            for mark in ("wake_late_ms", "expert_ms", "vlm_ms", "period_response_ms", MAIN, "release_ms"):
                row[mark] = float(row[mark])
            for mark in ("vlm_start_ms", "vlm_span_ms"):
                row[mark] = float(row[mark]) if row.get(mark) else None
            row["returns"] = int(row.get("returns") or 0)
            # the files before --plan have no layers column: the PaliGemma layers of the period's sub-blocks
            row["layers"] = int(row["layers"]) if row.get("layers") else sum(
                summary["environment"]["block_layers"][int(name[2:])] for name in row["blocks"].split("+") if name != "siglip")
        lead_path = folder / path.name.replace("periods_", "leadin_")
        lead = list(csv.DictReader(open(lead_path, newline=""))) if lead_path.exists() else []
        refresh_path = folder / path.name.replace("periods_", "refreshes_")
        refresh = list(csv.DictReader(open(refresh_path, newline=""))) if refresh_path.exists() else []
        # The refresh's ready time has two readings in a co-run. The tool's (ready_wall_ms) ends at the host's
        # notification after the period that holds the last sub-block — both pieces of that period done. The task
        # book's §7.2 ends when all the VLM's work is complete ("全部 VLM 工作完成并发布 KV"): when the Expert job
        # outlasts the period's sub-blocks, a waiter on the VLM side's end would be notified that much sooner. Both
        # are read from the files: the last period's vlm_span_ms from its wake-up, on the host's clock with the
        # period's own launch-and-notification time. In the serial mode they are the same.
        by_period = {int(row["period"]): row for row in rows}
        for r in refresh:
            last = by_period.get(int(r["ready_period"]))
            r["ready_vlm_wall_ms"] = r["ready_vlm_ms"] = None
            if last is None:
                continue
            if last["vlm_span_ms"] is None:
                r["ready_vlm_wall_ms"], r["ready_vlm_ms"] = float(r["ready_wall_ms"]), float(r["ready_ms"])
            else:
                r["ready_vlm_ms"] = ((int(r["ready_period"]) - int(r["release_period"])) * period + last["wake_late_ms"]
                                     + last["vlm_span_ms"])
                r["ready_vlm_wall_ms"] = r["ready_vlm_ms"] + (last[MAIN] - last["period_response_ms"])
        runs.append({"window": folder.name, "period": period, "rows": rows, "lead": lead, "refresh": refresh,
                     "summary": summary["runs"][f"P={period:g}"], "environment": summary["environment"]})
    return runs


def configuration(run):
    """What the replay ran, from its own summary: (mode, VLM quota in TPCs, the split, the plan, the interference)."""
    env = run["environment"]
    co = env.get("co_run")
    run["mode"] = co["mode"] if co else "serial"
    run["quota"] = co.get("vlm_tpcs") if co else None
    run["tpcs"] = (co["vlm_tpcs"] + co["expert_tpcs"]) if co and co.get("vlm_tpcs") else 8
    run["split"] = tuple(env["block_layers"])
    run["plan"] = tuple(env["plan"]) if env.get("plan") else (env["blocks_per_period"],)
    run["interference"] = env.get("interference")
    return run["mode"], run["quota"], run["split"], run["plan"], run["interference"]


def order_key(config):
    """Serial first, then the modes in their names' order; a quota, a split, a plan; the clean window before a load."""
    return (config[0] != "serial", config[0], -(config[1] or 0), config[2], config[3], config[4] or "")


def chain_order(blocks):
    return [int(name[2:]) if name.startswith("pg") else -1 for name in blocks.split("+")]


def composition(blocks, layers):
    """A period's sub-blocks as text: "SigLIP", "a 3-layer block", "SigLIP + a 2-layer block"."""
    return " + ".join("SigLIP" if name == "siglip" else f"a {layers[int(name[2:])]}-layer block"
                      for name in blocks.split("+")) if blocks else "no sub-block"


def periods_a_refresh(config):
    """k as the replay plans it: the plan's length; one sub-block a period: the sub-blocks of the split."""
    split, plan = config[2], config[3]
    return len(plan) if len(plan) > 1 else -(-(len(split) + 1) // plan[0])


def label(config):
    mode, quota, split, plan = config[:4]
    if mode == "serial":
        execution = "serial"
    elif mode == "dual":
        execution = "two streams, no partition"
    else:
        execution = f"{mode}, VLM {quota} / Expert {8 - quota} TPCs"
    steps = "one sub-block a period" if plan == (1,) else f"plan {','.join(map(str, plan))} sub-blocks a period"
    return f"{execution}; SigLIP + {'+'.join(map(str, split))}; {steps} (k = {periods_a_refresh(config)})"


def short(config):
    """The configuration as a table cell names it (the interference stands in the section's title)."""
    mode, quota, split, plan = config[:4]
    split = "baseline split" if split == BASELINE else "re-split " + "+".join(map(str, split))
    return f"{mode}{f' {quota}/{8 - quota}' if quota else ''}, {split}, " + (
        "1 block a period" if plan == (1,) else "plan " + ",".join(map(str, plan)))


def cells(f, width=8, marks=("median", "p99", "max")):
    return "  ".join(f"{f[m]:{width}.2f}" for m in marks) if f else " " * (3 * (width + 2) - 2)


def slack(f):
    return f["period"] - f["max"] if f else float("nan")


def window_line(run):
    rows, period, layers = run["rows"], run["period"], run["environment"]["block_layers"]
    kinds = {}
    for row in rows:
        kinds.setdefault(row["blocks"], []).append(row)
    response = figures([row[MAIN] for row in rows])
    # the kind of period with the largest response — the serial runs': SigLIP's; a plan's: its widest period
    worst = max(kinds, key=lambda key: max(row[MAIN] for row in kinds[key]))
    high = figures([row[MAIN] for row in kinds[worst]])
    others = [row[MAIN] for key, group in kinds.items() if key != worst for row in group]
    late = [row["on_time"] != "True" for row in rows]
    ready = figures([float(r["ready_wall_ms"]) for r in run["refresh"]])
    return (f"  {run['window'][:14]:14s} {period:5.0f} {len(rows):6d}  {sum(late):4d}  {longest_run(late):3d}   "
            f"{cells(response)} | {worst[:16]:16s} {cells(high, 7)} {period - high['max']:6.2f} | "
            f"{quantile(others, 0.99) if others else float('nan'):7.2f} {period - max(others) if others else float('nan'):6.2f} | "
            f"{statistics.median(r['wake_late_ms'] for r in rows):6.3f} "
            f"{max(r['wake_late_ms'] for r in rows):7.3f} | {cells(ready)} | {run['summary']['k_histogram']}"
            f" | {sum(r['returns'] for r in rows):4d}")


WINDOW_HEAD = ("  window          P  periods  viol.  run   response median      p99      max | the kind with the largest"
               " response: its sub-blocks, median     p99      max  slack | the other kinds p99  slack | wake late median"
               "     max | refresh ready median      p99      max | k | returns")


def budget_block(budget, runs):
    period, layers = budget, runs[0]["environment"]["block_layers"]
    rows = [row for run in runs for row in run["rows"]]
    response = figures([row[MAIN] for row in rows])
    violations = sum(row["on_time"] != "True" for row in rows)
    per_window = [figures([row[MAIN] for row in run["rows"]]) for run in runs]
    ready = figures([float(r["ready_wall_ms"]) for run in runs for r in run["refresh"]])
    ready_window = [figures([float(r["ready_wall_ms"]) for r in run["refresh"]]) for run in runs]
    print(f"\n  P = {period:g} ms: {len(runs)} window(s), {len(rows)} counted periods")
    print(f"    violations / periods              {violations} / {len(rows)}"
          + (f"  (zero: below {3.0 / len(rows):.5f} per period at 95 %, 3 / n)" if not violations else "")
          + f";  by the event mark {sum(row['on_time_events'] != 'True' for row in rows)};  longest consecutive run "
          f"{max(longest_run([row['on_time'] != 'True' for row in run['rows']]) for run in runs)}")
    print(f"    period response   median {response['median']:.2f}   p99 {response['p99']:.2f}   p99.9 {response['p999']:.2f}"
          f"   max {response['max']:.2f} ms")
    print(f"      per window      p99 {min(w['p99'] for w in per_window):.2f}-{max(w['p99'] for w in per_window):.2f}"
          f"   max {min(w['max'] for w in per_window):.2f}-{max(w['max'] for w in per_window):.2f} ms"
          f"   (the spread from one window to the next)")
    print(f"    slack to the deadline   median {period - response['median']:.2f}   p99 {period - response['p99']:.2f}"
          f"   smallest seen {period - response['max']:.2f} ms")
    wake = figures([row["wake_late_ms"] for row in rows])
    expert = figures([row["expert_ms"] for row in rows])
    after = figures([row[MAIN] - row["period_response_ms"] for row in rows])
    print(f"    decomposition: wake-up after r_j   median {wake['median']:.3f}   p99 {wake['p99']:.3f}   max {wake['max']:.3f} ms")
    print(f"                   Expert job (events) median {expert['median']:.2f}   p99 {expert['p99']:.2f}   max {expert['max']:.2f} ms")
    print(f"                   launch + notification (the main mark less the event mark) median {after['median']:.3f}"
          f"   p99 {after['p99']:.3f}   max {after['max']:.3f} ms")
    # the launch path between the period's pieces (the task book's §4.3 "launch 路径"): serial, from the Expert job's
    # end to the sub-block's end beyond its own time (the host launches ten step graphs, then the sub-block); a co-run
    # with two or more sub-blocks, from the first sub-block's start to the last one's end beyond their own time
    between = [row["period_response_ms"] - row["wake_late_ms"] - row["expert_ms"] - row["vlm_ms"] for row in rows
               if row["blocks"] and row["vlm_span_ms"] is None]
    between += [row["vlm_span_ms"] - row["vlm_start_ms"] - row["vlm_ms"] for row in rows
                if row["vlm_span_ms"] is not None and int(row["n_blocks"]) >= 2]
    if between:
        path = figures(between)
        print(f"    the launch path between the period's pieces   median {path['median']:.3f}   p99 {path['p99']:.3f}   "
              f"max {path['max']:.3f} ms   ({len(between)} periods)")
    spans = [row["vlm_span_ms"] for row in rows if row["vlm_span_ms"] is not None]
    if spans:  # a co-run: the VLM side beside the Expert job
        start = figures([row["vlm_start_ms"] for row in rows if row["vlm_start_ms"] is not None])
        print(f"                   the VLM side (events)  first sub-block started median {start['median']:.3f}   max {start['max']:.3f} ms"
              f" after the period's start; its sub-blocks ended median {statistics.median(spans):.2f}   max {max(spans):.2f} ms")
        late_side = sum(row["vlm_span_ms"] is not None and row["vlm_span_ms"] > row["expert_ms"] for row in rows)
        print(f"                   periods whose VLM side ended after the Expert job: {late_side} of {len(rows)}")
    returns = sum(row["returns"] for row in rows)
    if any(run["mode"] == "return" for run in runs):
        print(f"    returns                          {returns} sub-block(s) ran on all TPCs after the Expert completed, in "
              f"{sum(row['returns'] > 0 for row in rows)} of {len(rows)} periods; periods with two or more sub-blocks "
              f"{sum(int(row['n_blocks']) >= 2 for row in rows)}")
    if any(run["mode"] != "serial" for run in runs):
        print(f"    restricted per sub-block         "
              f"{dict(sorted(Counter(row['restricted'] for row in rows).items()))}")
    groups = {}
    for row in rows:
        groups.setdefault(row["blocks"], []).append(row)
    for blocks in sorted(groups, key=chain_order):
        group = groups[blocks]
        f = figures([row[MAIN] for row in group])
        vlm = statistics.median(row["vlm_ms"] for row in group)
        name = "SigLIP's periods" if blocks == "siglip" else f"periods of {composition(blocks, layers)} [{blocks}]"
        print(f"    {name:46s} n {f['n']:5d}   sub-blocks together {vlm:5.1f}   response median {f['median']:6.2f}   p99 {f['p99']:6.2f}"
              f"   max {f['max']:6.2f}   slack p99 {period - f['p99']:6.2f}   smallest {period - f['max']:6.2f}"
              f"   violations {sum(row['on_time'] != 'True' for row in group)}")
    print(f"    complete refresh ready    median {ready['median']:.2f}   p99 {ready['p99']:.2f}   max {ready['max']:.2f} ms"
          f"   (per window p99 {min(w['p99'] for w in ready_window):.2f}-{max(w['p99'] for w in ready_window):.2f});"
          f"   k {dict(sorted(Counter(int(r['k']) for run in runs for r in run['refresh']).items()))}")
    vlm_ready = [float(r["ready_vlm_wall_ms"]) for run in runs for r in run["refresh"] if r.get("ready_vlm_wall_ms") is not None]
    if vlm_ready and any(abs(a - b) > 0.05 for a, b in zip(vlm_ready, [float(r["ready_wall_ms"]) for run in runs for r in run["refresh"]])):
        v = figures(vlm_ready)
        after = figures([float(r["ready_wall_ms"]) - float(r["ready_vlm_wall_ms"]) for run in runs for r in run["refresh"]])
        print(f"    the same at the VLM's end  median {v['median']:.2f}   p99 {v['p99']:.2f}   max {v['max']:.2f} ms — when all the VLM's "
              f"work is done (§7.2: a waiter on the VLM side, on the host's clock); the period's Expert job outlasted the "
              f"last sub-block by median {after['median']:.2f} ms (least {after['min']:.2f}, most {after['max']:.2f})")
    print(f"    VLM progress              sub-blocks a period {dict(sorted(Counter(int(row['n_blocks']) for row in rows).items()))},"
          f" PaliGemma layers a period "
          f"{dict(sorted(Counter(sum(layers[int(n[2:])] for n in row['blocks'].split('+') if n != 'siglip') for row in rows).items()))}")
    # W(D), the task book's §6.1: the VLM work done within the budget — here the layers and sub-blocks of the periods
    # that ended within P; a late period's work is there, but not on time
    on_time = [row for row in rows if row["on_time"] == "True"]
    work_all, work_ontime = sum(int(row["layers"]) for row in rows), sum(int(row["layers"]) for row in on_time)
    blocks_all, blocks_ontime = sum(int(row["n_blocks"]) for row in rows), sum(int(row["n_blocks"]) for row in on_time)
    print(f"    VLM work on time           PaliGemma layers {work_ontime} of {work_all} ({100 * work_ontime / work_all:.2f} %), "
          f"sub-blocks {blocks_ontime} of {blocks_all} ({100 * blocks_ontime / blocks_all:.2f} %): the periods that ended within P;"
          f" a late period's work is done, but late")


def side_by_side(runs):
    """Sections 3 and 3b: one line per configuration under each budget — the interferences apart — and the complete
    refresh's ready time of each against the serial schemes at the same budget and under the same interference (the
    task book's §2.3 B1 reads it against the serial scheme that is allowed the same tuning: its own split)."""
    cases = sorted({(run["period"], run["interference"]) for run in runs}, key=lambda c: (c[0], c[1] or ""))
    for budget, interference in cases:
        runs = [run for run in ALL if run["period"] == budget and run["interference"] == interference]
        print(f"\n  P = {budget:g} ms" + (f", under {interference}" if interference else ", no interference"))
        print("    configuration                                      k  viol./periods      response p99      max"
              "   smallest slack   Expert job p99      max   VLM side max   returns   refresh ready median      p99      max"
              "   at the VLM's end")
        order = []
        for run in runs:
            if run["config"] not in order:
                order.append(run["config"])
        for config in sorted(order, key=order_key):
            group = [run for run in runs if run["period"] == budget and run["config"] == config]
            rows = [row for run in group for row in run["rows"]]
            response = figures([row[MAIN] for row in rows])
            expert = figures([row["expert_ms"] for row in rows])
            spans = [row["vlm_span_ms"] for row in rows if row["vlm_span_ms"] is not None]
            ready = figures([float(r["ready_wall_ms"]) for run in group for r in run["refresh"]])
            vlm_ready = [float(r["ready_vlm_wall_ms"]) for run in group for r in run["refresh"]
                         if r.get("ready_vlm_wall_ms") is not None]
            vlm = f"{statistics.median(vlm_ready):16.2f}" if vlm_ready else "                —"
            late = sum(row["on_time"] != "True" for row in rows)
            side = f"{max(spans):8.2f}" if spans else "       —"
            ret = f"{sum(row['returns'] for row in rows):5d}" if config[0] == "return" else "    —"
            print(f"    {short(config):48s} {periods_a_refresh(config):2d}  {late:5d} / {len(rows):5d}   {response['p99']:12.2f}"
                  f" {response['max']:9.2f}   {budget - response['max']:13.2f}   {expert['p99']:12.2f} {expert['max']:8.2f}"
                  f"   {side}   {ret}   {ready['median']:13.2f} {ready['p99']:9.2f} {ready['max']:8.2f}   {vlm}"
                  + (f"   ({len(group)} windows)" if len(group) > 1 else ""))
        serial = {}
        for run in runs:
            if run["period"] == budget and run["config"][0] == "serial":
                ready = figures([float(r["ready_wall_ms"]) for r in run["refresh"]])
                serial.setdefault(run["config"], []).append(ready["median"])
        if serial:
            print("    the complete refresh ready, median, against the serial schemes at the same budget (negative: sooner);"
                  " the first figure at the period's end, in brackets at the VLM's end where they differ:")
            for config in order:
                group = [run for run in runs if run["period"] == budget and run["config"] == config]
                ready = figures([float(r["ready_wall_ms"]) for run in group for r in run["refresh"]])["median"]
                vlm_ready = [float(r["ready_vlm_wall_ms"]) for run in group for r in run["refresh"]
                             if r.get("ready_vlm_wall_ms") is not None]
                vlm = statistics.median(vlm_ready) if vlm_ready else None
                against = "  ".join(
                    f"{(ready / statistics.median(values) - 1) * 100:+6.1f} %"
                    + (f" [{(vlm / statistics.median(values) - 1) * 100:+6.1f} %]" if vlm and abs(vlm - ready) > 0.05 else "")
                    + f" vs serial {'+'.join(map(str, c[2]))}" for c, values in sorted(serial.items(), key=lambda item: item[0][2]))
                print(f"      {short(config):46s} {ready:8.2f} ms   {against}")


def interference_table(runs):
    """Section 5: for each configuration and budget, one line per interference, the clean windows first."""
    keys = sorted({(run["config"][:4], run["period"]) for run in runs}, key=lambda c: (order_key(c[0] + (None,)), c[1]))
    print("\n5. Per configuration and budget, the interferences side by side (the windows pooled)")
    print("    configuration                         P    interference      windows  viol./periods      rate   response"
          " median      p99      max   Expert job median      p99      max   wake late      p99   launch+notif    p99"
          "   refresh ready median   vs clean")
    for config, budget in keys:
        cases = sorted({run["interference"] for run in runs if run["config"][:4] == config and run["period"] == budget},
                       key=lambda i: i or "")
        clean = None
        for interference in cases:
            group = [run for run in runs if run["config"][:4] == config and run["period"] == budget
                     and run["interference"] == interference]
            rows = [row for run in group for row in run["rows"]]
            response = figures([row[MAIN] for row in rows])
            expert = figures([row["expert_ms"] for row in rows])
            wake = figures([row["wake_late_ms"] for row in rows])
            after = figures([row[MAIN] - row["period_response_ms"] for row in rows])
            ready = figures([float(r["ready_wall_ms"]) for run in group for r in run["refresh"]])["median"]
            late = sum(row["on_time"] != "True" for row in rows)
            if interference is None:
                clean = ready
            against = f"{(ready / clean - 1) * 100:+6.1f} %" if clean and interference else "       —"
            print(f"    {short(config + (None,)):36s} {budget:5.0f}  {(interference or 'none')[:22]:22s} {len(group):7d}  "
                  f"{late:6d} / {len(rows):5d}  {late / len(rows):9.5f}   {response['median']:8.2f} {response['p99']:9.2f} "
                  f"{response['max']:8.2f}   {expert['median']:10.2f} {expert['p99']:9.2f} {expert['max']:8.2f}   "
                  f"{wake['median']:8.3f} {wake['p99']:9.3f}   {after['median']:8.3f} {after['p99']:9.3f}   "
                  f"{ready:10.2f}   {against}")


def main():
    runs = [run for folder in sys.argv[1:] for run in read(pathlib.Path(folder))]
    global ALL
    ALL = runs
    if not runs:
        raise SystemExit("no run folders given")
    for run in runs:
        run["config"] = configuration(run)
    env = runs[0]["environment"]
    names = ", ".join(run["window"] + f" (P = {run['period']:g} ms)" for run in runs)
    print(f"{len(runs)} replay(s): {names}")
    layouts = {(e["token_layout"], e["positions_computed"], tuple(e["prefix_positions"].values()), e["expert_steps"])
               for e in (run["environment"] for run in runs)}
    print(f"token layout {env['token_layout']}, {env['positions_computed']} positions computed, prefix "
          f"{env['prefix_positions']['vlm']} in the VLM's graphs and {env['prefix_positions']['expert']} in the Expert's; "
          f"Expert job {env['expert_steps']} steps; the main mark {env['main_mark']}"
          + ("" if len(layouts) == 1 else f"  — NOT ALIKE OVER THE RUNS: {sorted(layouts)}"))
    print("\n  configurations")
    for config in sorted({run["config"] for run in runs}, key=order_key):
        print(f"    {short(config):48s} {label(config)}" + (f"  — under {config[4]}" if config[4] else ""))
    print("\n1. Per window")
    print(WINDOW_HEAD)
    for run in sorted(runs, key=lambda r: (r["period"], order_key(r["config"]), r["window"])):
        print(window_line(run))
    print("\n2. Per budget and configuration, the windows pooled")
    for budget in sorted({run["period"] for run in runs}):
        for config in sorted({run["config"] for run in runs if run["period"] == budget}, key=order_key):
            print(f"\n  {label(config)}" + (f", under {config[4]}" if config[4] else "") + ": "
                  + ", ".join(run["window"] for run in runs if run["period"] == budget and run["config"] == config))
            budget_block(budget, [run for run in runs if run["period"] == budget and run["config"] == config])
    print("\n3. Per budget, the configurations side by side")
    side_by_side(runs)
    print("\n4. The lead-in of each window (the cold start, not counted): periods, the response's max, by events and by the host's clock")
    for run in runs:
        if run["lead"]:
            print(f"  {run['window'][:14]:14s} P = {run['period']:g} ms: {len(run['lead'])} periods; max "
                  f"{max(float(r['period_response_ms']) for r in run['lead']):.2f} ms by events, "
                  f"{max(float(r[MAIN]) for r in run['lead']):.2f} ms by the host's clock")
    if any(run["interference"] for run in runs):
        interference_table(runs)


if __name__ == "__main__":
    main()
