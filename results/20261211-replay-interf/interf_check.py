#!/usr/bin/env python3
"""What a window's interference load did, read from the load's own folder (pi05/interf_load.py and with_load.sh
write it): that the load was whole from before the replay started until after it ended, and how much it did a second.

Usage: interf_check.py <load folder> <type>       (type: cpu, mem or camera)
Exits 1 when the load is not what the window names: a process of it was lost, it did not run the whole window,
its rate or its CPU time fell in it, or the replay did not end well."""
import csv
import json
import pathlib
import re
import statistics
import sys
from datetime import datetime

folder, kind = pathlib.Path(sys.argv[1]), sys.argv[2]
problems, parts = [], []


def want(condition, message):
    if not condition:
        problems.append(message)


def clock(text):   # "2026-12-11 02:10:00" on the host's clock -> seconds
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").timestamp()


notes = [line.strip() for line in open(folder / "with_load.txt")] if (folder / "with_load.txt").exists() else []
want(len(notes) == 5, f"{len(notes)} notes of with_load.sh, 5 expected: {notes}")
if problems:
    print("  LOAD CHECK FAILED: " + "; ".join(problems))
    sys.exit(1)
times = [clock(re.search(r"at (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)[1]) for line in notes]
began, ready, start, end, stopped = times
code = int(re.search(r"with exit (-?\d+)", notes[3])[1])
want(code == 0, f"the replay under the load ended with exit {code}: {notes[3][:120]}")
want(began <= ready <= start < end <= stopped, f"the times do not follow each other: {[notes[i][:40] for i in range(5)]}")
settings = json.load(open(folder / "interf_settings.json"))
summary = json.load(open(folder / "interf_summary.json")) if (folder / "interf_summary.json").exists() else {}
want(settings["type"] == kind, f"the load is {settings['type']}, the window names {kind}")
want(summary.get("whole") is True, f"the load was not whole: {summary.get('ended_processes')}")
want(summary.get("ended_by") == "stop file", f"the load ended by {summary.get('ended_by')}, not by the wrapper's stop file")
rows = list(csv.DictReader(open(folder / "interf.csv")))
middle = [r for r in rows if start + 1 <= began + float(r["t_s"]) <= end]
seconds = sum(float(r["seconds"]) for r in middle)
want(seconds >= 0.93 * (end - start - 2), f"the load logged {seconds:.0f} s of rows in the replay's {end - start:.0f} s")
want(len(middle) >= 10, f"{len(middle)} rows of the load inside the replay")
threads = int(settings.get("threads", 1))
rates = [float(r["work_per_s"]) for r in middle]
cpus = [float(r["cpu_s"]) / float(r["seconds"]) for r in middle]
unit = {"mem": 1 << 30, "cpu": 1e9, "camera": 1}.get(kind, 1)
if kind == "camera":
    want(statistics.median(rates) >= 0.9 * 1000 / float(settings["period_ms"]),
         f"the camera load made {statistics.median(rates):.1f} bursts a second, {1000 / float(settings['period_ms']):.1f} named")
else:
    # the rate may wander with the GPU's own memory traffic (a copying process: 12.8-17 GiB/s a second in the sweeps);
    # a stall is what is looked for
    want(min(rates) >= 0.6 * statistics.median(rates),
         f"the load's rate fell: least {min(rates) / unit:.3g}, median {statistics.median(rates) / unit:.3g}")
    want(min(cpus) >= 0.9 * threads, f"a process of the load idled: {min(cpus):.2f} CPU s in a second of {threads} processes")
rounds = settings.get("rounds")
name = {"cpu": f"{threads} processes on cores {settings['cores']}" + (f", {rounds} operations a round" if rounds else ""),
        "mem": f"{threads} processes, a copy of 2 x {settings['mib']} MiB each time",
        "camera": f"{settings['frames']} frames of {settings['width']} x {settings['height']} every {settings['period_ms']} ms, "
                  "copied to the GPU and preprocessed there"}[kind]
shown = {"mem": (lambda v: f"{v / (1 << 30):.2f} GiB/s"), "cpu": (lambda v: f"{v / 1e9:.3f} Gop/s"),
         "camera": (lambda v: f"{v:.1f} bursts/s")}[kind]
extra = ""
if kind == "camera":
    burst_max = max(float(re.search(r"max (\d+)", r["note"])[1]) for r in middle)
    burst_mid = statistics.median(float(re.search(r"median (\d+)", r["note"])[1]) for r in middle)
    gap_max = max(float(re.search(r"gap ms max ([\d.]+)", r["note"])[1]) for r in middle)
    extra = f"; a burst {burst_mid:.0f} us at the median, {burst_max:.0f} us at the most; the longest time from one burst to the next {gap_max:.1f} ms"
else:
    extra = f"; {min(cpus):.2f}-{max(cpus):.2f} CPU s a second of {threads}"
if problems:
    print("  LOAD CHECK FAILED: " + "; ".join(problems))
    sys.exit(1)
print(f"  load check passed: {kind}, {name}; whole for {summary['seconds']:.1f} s around the replay "
      f"({datetime.fromtimestamp(start):%H:%M:%S}-{datetime.fromtimestamp(end):%H:%M:%S}, {end - start:.0f} s; "
      f"{seconds:.0f} s of rows in it, {len(middle)}); per second "
      f"{shown(statistics.median(rates))} (least {shown(min(rates))}, most {shown(max(rates))}){extra}")
