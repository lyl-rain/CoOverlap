#!/usr/bin/env python3
"""Sense-to-action latency of a refresh, per run folder of pi05/replay_run.py, from the files already written:
T_E2E = t3 − t0, with t0 the refresh's release (the snapshot fixed), t1 the new KV's publish, t2 the release of the
first Expert period that reads it, t3 that Expert's completion (the host's clock, as the main mark).
  t1: the period's end (ready_wall_ms, the tool's stamp) and §7.2's reading (the VLM's end / t_publish), both;
  t2, t3: under a fixed period clock the first period launched after the publish is the first that can read the new
      version — its release and its Expert response as measured. In a run with --lifecycle the period that bound the
      refresh's build version (reader_version) is the measured one and is used instead.
Plain python3, no torch.   Usage: e2e_table.py <run folder>...   (numbers only; what they mean is the student's)"""
import statistics
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import replay_table as rt  # noqa: E402


def first_reader(rows, publish):
    """The first period launched after the publish: (release, expert response)."""
    for row in rows:
        launch = float(row["release_ms"]) + float(row["wake_late_ms"])
        if launch > publish:
            return float(row["release_ms"]), float(row["expert_response_ms"])
    return None


def measured_reader(rows, version, publish):
    """In a --lifecycle run: the first period launched after the publish that bound this version. The versions in
    the files are the buffers' indices (two or three, taken again by every later refresh), so the first row with the
    right index is not the reader of this refresh: it has to be the first such row after this publish."""
    for row in rows:
        if str(row.get("reader_version")) == str(version) and float(row["release_ms"]) + float(row["wake_late_ms"]) > publish:
            return row
    return None


def e2e_of_run(run):
    rows, out = run["rows"], []
    for rec in run["refresh"]:
        # the refresh's release on the counted periods' clock; a refresh record's times are relative to it
        t0 = float(rec["release_period"]) * run["period"]
        ends = {"period's end": t0 + float(rec["ready_wall_ms"])}
        if rec.get("ready_vlm_wall_ms") not in (None, ""):
            ends["VLM's end"] = t0 + float(rec["ready_vlm_wall_ms"])
        if rec.get("t_publish_ms") not in (None, ""):
            ends["t_publish"] = t0 + float(rec["t_publish_ms"])
        life = rec.get("build_version") not in (None, "")
        for name, t1 in ends.items():
            got = measured_reader(rows, rec["build_version"], t1) if life else first_reader(rows, t1)
            if got is None:
                continue
            row = got if life else {"release_ms": got[0], "expert_response_ms": got[1]}
            t2, expert = float(row["release_ms"]), float(row["expert_response_ms"])
            t3 = t2 + expert
            out.append((name, t1 - t0, t2 - t1, t3 - t2, t3 - t0, int(t2 / run["period"]) - int(rec["release_period"])))
    return out


def fig(values):
    """(median, p99, max) as replay_table figures them: the nearest-rank p99."""
    values = sorted(values)
    at = min(len(values) - 1, int(round(0.99 * (len(values) - 1))))
    return statistics.median(values), values[at], values[-1]


def cell(run):
    """(configuration tag, budget, load) of a run: s1 the serial baseline, s2 the serial re-split, c3 a co-run."""
    mode, quota, split, plan, text = rt.configuration(run)
    tag_ = "s1" if mode == "serial" and split == rt.BASELINE else "s2" if mode == "serial" else "c3"
    load = (text or "none").split(":")[0].split(" ")[0].lower()
    return tag_, run["period"], load


def pooled(parts):
    """(median, p99, max) of T_E2E and the medians of its three parts over a cell's windows."""
    whole = fig([x[4] for x in parts])
    return whole, statistics.median(x[1] for x in parts), statistics.median(x[2] for x in parts), statistics.median(x[3] for x in parts)


if __name__ == "__main__":
    args = sys.argv[1:]
    pool = "--pool" in args
    args = [a for a in args if a != "--pool"]
    runs = [(pathlib.Path(a).name, run) for a in args for run in rt.read(pathlib.Path(a)) if run["refresh"]]
    NAME = {"s1": "serial baseline, k = 8", "s2": "serial re-split, k = 6", "c3": "fixed 2/6, k = 4"}
    if not pool:
        for name, run in runs:
            by = {}
            for part in e2e_of_run(run):
                by.setdefault(part[0], []).append(part)
            mode, quota, split, plan, text = rt.configuration(run)
            print(f"{name}: P = {run['period']:g} ms, {len(run['refresh'])} refreshes, {mode} {','.join(map(str, split))}"
                  + (f" under {text}" if text else ""))
            for kind, items in by.items():
                (whole, refresh, wait, expert) = pooled(items)
                periods = statistics.median(i[5] for i in items)
                print(f"    at the publish = {kind:13s} T_refresh {refresh:8.2f}  T_wait {wait:6.2f}  T_expert {expert:7.2f}  |  "
                      f"T_E2E median {whole[0]:8.2f}  p99 {whole[1]:8.2f}  max {whole[2]:8.2f}  "
                      f"(periods from release to first read: {periods:g})")
    else:
        cells = {}
        for name, run in runs:
            tag_, budget, load = cell(run)
            for kind, items in ((k, [x for x in e2e_of_run(run) if x[0] == k]) for k in ("period's end", "VLM's end", "t_publish")):
                if items:
                    cells.setdefault((kind, tag_, budget, load), []).append(pooled(items))
        kinds = sorted({k[0] for k in cells})
        print("T_E2E = snapshot fixed -> the first action that uses the new KV: the publish, then the next period's release under the")
        print("fixed clock, then that period's Expert response (events; the host's notification adds about 0.5 ms). Per cell: the")
        print("median over the windows of (T_E2E median, p99, max) and of the medians of T_refresh, T_wait, T_expert; n = windows.")
        for kind in kinds:
            print(f"  publish at the {kind}")
            print("    P    load    configuration            n   T_refresh    T_wait   T_expert  |  T_E2E median      p99      max   vs re-split   vs baseline")
            for budget in sorted({k[2] for k in cells if k[0] == kind}):
                for load in ("none", "cpu", "camera", "mem"):
                    here = {t: cells.get((kind, t, budget, load)) for t in ("s1", "s2", "c3")}
                    if not any(here.values()):
                        continue
                    med = {t: statistics.median(w[0][0] for w in v) for t, v in here.items() if v}
                    for t in ("s1", "s2", "c3"):
                        if not here[t]:
                            continue
                        v = here[t]
                        whole = statistics.median(w[0][0] for w in v), max(w[0][1] for w in v), max(w[0][2] for w in v)
                        text = ""
                        if t == "c3":
                            text = "  ".join(f"{(med['c3'] / med[r] - 1) * 100:+.1f} %" if r in med else "—" for r in ("s2", "s1"))
                        elif t == "s2":
                            text = f"{(med['s2'] / med['s1'] - 1) * 100:+.1f} % vs baseline" if "s1" in med else ""
                        print(f"    {budget:g}  {load:6s}  {NAME[t]:22s} {len(v):d}  {statistics.median(w[1] for w in v):9.2f}  "
                              f"{statistics.median(w[2] for w in v):7.2f}  {statistics.median(w[3] for w in v):8.2f}  |  "
                              f"{whole[0]:9.2f}  {whole[1]:8.2f}  {whole[2]:8.2f}   {text}")
