#!/usr/bin/env python3
"""A window of a plan (M3 step 5, pi05/replay_run.py --co-run select) as files: the window tests/m3_fixture.py
writes for a run at the fixed conditions, made a plan's — the summary's co_run with the plan and the witness of each
quota, and the plan's three columns on every period's row. The figures come from the pairing grid: a period of
sub-block b costs what the grid measured for b's plan entry (the cell's expert_done_ms, vlm_done_ms and joint), and
the replay adds 0.7 ms between its last event and the host's notice of it (the M3 controls' 0.5-0.9). So the real
checks pass on stub data and the selector's comparison has real shapes to read. They are not measurements.

    write_select(folder, plan_file, grid, period_ms=180, periods=2000, lead_in=8, locked=True, foreign=0,
                 change=None, fault=None)        -> the folder; `periods` is a multiple of k = 8
        change   {dotted key: value} in the summary (a numeric piece indexes a list), as m3_fixture.write's
        fault    what to break, for a check's test, in one counted period of the third sub-block (pg1):
                 "execution" (its execution column says the other execution), "quota" (its vlm_tpcs lies),
                 "restricted" (a serial period's restricted says 1 — a plan with a serial pg1), "witness" (a graph of
                 the 2-TPC side ran outside its SMs), "nowitness" (the 2-TPC side's witness is missing), "record"
                 (the plan the summary records differs from the file), "few" (a sub-block has one period too few)

    plan_fixture.py <folder> <plan file> <pair_grid.csv>     one window, 2000 periods, locked
"""
import csv
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import m3_fixture  # noqa: E402

m3 = m3_fixture.m3
NOTICE = 0.7   # ms between a period's last event and the host's notice of it
PLAN_COLUMNS = ["execution", "vlm_tpcs", "expert_tpcs"]


def cells_of(grid):
    """The pairing grid's cells a plan's entries name: {(block, 'serial' | 'co-run:q'): the row, its figures floats}."""
    cells = {}
    for row in csv.DictReader(open(grid)):
        if row["mode"] == "dual":
            continue
        entry = "serial" if row["mode"] == "serial" else f"co-run:{row['vlm_tpcs']}"
        cells[row["block_id"], entry] = {k: v if k in ("block_id", "mode", "expert_tpcs", "window") else float(v)
                                         for k, v in row.items()}
    return cells


def entry_name(entry):
    return "serial" if entry["execution"] == "serial" else f"co-run:{entry['vlm_tpcs']}"


def period_rows(plan, cells, period_ms, count, refresh_at, fault=None, first=0):
    """One row a period, as the replay tool writes them under a plan. refresh_at(index): the refresh a period builds
    ("" for the lead-in's); first: the index the rows are numbered from."""
    late, shown = 0.0, False
    for index in range(count):
        block = m3_fixture.BLOCKS[index % m3.K]
        entry = plan[block]
        cell = cells[block, entry_name(entry)]
        expert = cell["expert_done_ms"] + (0.3 if index % 7 == 0 else 0.0)
        serial = entry["execution"] == "serial"
        joint = cell["joint_done_ms"] + (0.3 if serial and index % 7 == 0 else 0.0)
        vlm_end = cell["vlm_done_ms"] + (0.3 if index % 7 == 0 and cell["vlm_done_ms"] > cell["expert_done_ms"] else 0.0)
        wall, response = late + joint + NOTICE, late + joint + NOTICE - 0.5
        row = {"period": first + index, "release_ms": index * period_ms, "wake_late_ms": 0.1 + late, "expert_ms": expert,
               "expert_response_ms": 0.1 + late + expert + 0.3,
               "vlm_start_ms": "" if serial else 0.5,
               "vlm_ms": cell["vlm_done_ms"] - cell["expert_done_ms"] if serial else vlm_end - 0.5,
               "vlm_span_ms": "" if serial else vlm_end,
               "period_response_ms": response, "period_response_wall_ms": wall,
               "on_time": wall <= period_ms, "on_time_events": response <= period_ms,
               "expert_on_time": 0.1 + late + expert + 0.3 <= period_ms, "expert_step_end_ms": "",
               "blocks": block, "layers": 0 if block == "siglip" else m3.SPLIT[int(block[2:])], "block": block, "n_blocks": 1,
               "returns": 0, "restricted": "0" if serial else "1", "refresh": refresh_at(index),
               "reader_version": (index // m3.K) % 2, "build_version": (index // m3.K + 1) % 2, "xt_ok": True,
               "execution": entry["execution"], "vlm_tpcs": entry["vlm_tpcs"], "expert_tpcs": entry["expert_tpcs"]}
        if fault in ("execution", "quota", "restricted") and not shown and index == first + 2 * m3.K + 2:
            shown = True  # one counted period of the third sub-block (pg1: serial in SEL-1, co-run 1/7 in SEL-2) lies
            if fault == "execution":
                row["execution"] = "serial" if not serial else "co-run"
            elif fault == "quota":
                row["vlm_tpcs"] = entry["vlm_tpcs"] % 8 + 1
            else:
                row["restricted"] = "1"
        yield row
        late = max(0.0, wall - period_ms)


def refresh_rows(plan, cells, period_ms, refreshes):
    """One row a refresh, as the tool writes them under a plan (the shape of the M3 controls' files): the KV is
    published when the last sub-block is — the serial joint, or the VLM's own end beside the Expert job (§7.2) —
    and the refresh is over when the last period's notice is in; between them the Expert job runs on."""
    end = (m3.K - 1) * period_ms
    last = plan[m3_fixture.BLOCKS[-1]]
    cell = cells[m3_fixture.BLOCKS[-1], entry_name(last)]
    publish = end + (cell["joint_done_ms"] if last["execution"] == "serial" else cell["vlm_done_ms"])
    ready = end + cell["joint_done_ms"] + NOTICE
    late = ready > m3.K * period_ms
    for r in range(refreshes):
        y = 0.4 if r % 5 == 0 else 0.0   # the 5th refresh reads 0.4 ms longer, as m3_fixture's windows do
        yield [r, r * m3.K, r * m3.K + m3.K - 1, m3.K, ready + y, ready + y - 0.8, ready - 100.0, 0, (r + 1) % 2, "A",
               publish + y, publish + y + 0.5, 0.5, 12.0, 0.02, str(late), 0]


def write_csv(path, rows):
    rows = list(rows)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_select(folder, plan_file, grid, period_ms=180, periods=2000, lead_in=8, locked=True, foreign=0,
                 change=None, fault=None):
    folder = pathlib.Path(folder)
    assert periods % m3.K == 0, "the fixture's periods are whole refreshes"
    plan_rows = m3.plan_of(plan_file)
    plan = {e["block"]: e for e in plan_rows}
    cells = cells_of(grid)
    co_run = any(e["execution"] == "co-run" for e in plan_rows)
    # the window as the fixture writes it for the run's nearest single mode, then everything a plan changes
    m3_fixture.write(folder, "fixed" if co_run else "serial", period_ms, periods, lead_in, locked, foreign, log=False)
    tag = f"P{period_ms:g}"
    columns = m3_fixture.PERIOD_COLUMNS + PLAN_COLUMNS
    counted = list(period_rows(plan, cells, period_ms, periods, lambda index: index // m3.K, fault))
    if fault == "few":
        counted.remove([r for r in counted if r["block"] == "pg4"][-1])
    write_csv(folder / f"periods_{tag}.csv", counted)
    write_csv(folder / f"leadin_{tag}.csv", period_rows(plan, cells, period_ms, lead_in, lambda index: ""))
    per_refresh = list(refresh_rows(plan, cells, period_ms, periods // m3.K))
    with open(folder / f"refreshes_{tag}.csv", "w", newline="") as f:   # the single-mode rows m3_fixture wrote, over again
        writer = csv.writer(f)
        writer.writerow(m3_fixture.REFRESH_COLUMNS)
        writer.writerows(per_refresh)
    summary = json.loads((folder / "summary_replay.json").read_text())
    run = summary["runs"][f"P={period_ms:g}"]
    run["periods"] = len(counted)
    run["lifecycle"]["readers_checked"] = len(counted)   # a reader check a period, as the tool counts them
    run["period_violations"] = sum(not r["on_time"] for r in counted)
    run["event_violations"] = sum(not r["on_time_events"] for r in counted)
    run["expert_violations"] = sum(not r["expert_on_time"] for r in counted)

    def d(values):
        return m3_fixture.d(statistics.median(values))

    run["expert_ms"] = d([r["expert_ms"] for r in counted])
    run["period_response_wall_ms"] = d([r["period_response_wall_ms"] for r in counted])
    run["period_response_ms"] = d([r["period_response_ms"] for r in counted])
    run["restricted_histogram"] = {k: sum(r["restricted"] == k for r in counted) for k in ("0", "1")
                                   if any(r["restricted"] == k for r in counted)}
    run["by_block"] = {}
    for block in m3_fixture.BLOCKS:
        rows = [r for r in counted if r["block"] == block]
        span = [r["vlm_span_ms"] for r in rows if r["vlm_span_ms"] != ""]
        run["by_block"][block] = {"period_response_wall_ms": d([r["period_response_wall_ms"] for r in rows]),
                                  "period_response_ms": d([r["period_response_ms"] for r in rows]),
                                  "expert_ms": d([r["expert_ms"] for r in rows]), "vlm_ms": d([r["vlm_ms"] for r in rows]),
                                  "vlm_span_ms": m3_fixture.d(statistics.median(span)) if span else None,
                                  "n": len(rows), "violations": sum(not r["on_time"] for r in rows)}
    at = m3_fixture.REFRESH_COLUMNS.index
    ready = statistics.median(r[at("ready_wall_ms")] for r in per_refresh)   # release -> the period's end noticed
    publish = statistics.median(r[at("t_publish_ms")] for r in per_refresh)   # release -> the KV published
    run["ready_wall_ms"], run["ready_ms"] = m3_fixture.d(ready), m3_fixture.d(ready - 0.8)
    run["lifecycle"]["refresh_t_publish_ms"] = m3_fixture.d(publish)
    run["lifecycle"]["refresh_t_vlm_done_ms"] = m3_fixture.d(publish - 0.3)
    run["warm_up"] = {"expert_ms": {"median": run["expert_ms"]["median"], "max": max(r["expert_ms"] for r in counted)},
                      "by_execution": {f"{e['execution']} {e['vlm_tpcs']}/{e['expert_tpcs']}": {
                          "median": statistics.median(r["expert_ms"] for r in counted
                                                      if (r["execution"], r["vlm_tpcs"], r["expert_tpcs"])
                                                      == (e["execution"], e["vlm_tpcs"], e["expert_tpcs"])),
                          "max": max(r["expert_ms"] for r in counted
                                     if (r["execution"], r["vlm_tpcs"], r["expert_tpcs"])
                                     == (e["execution"], e["vlm_tpcs"], e["expert_tpcs"]))}
                          for e in plan_rows}}
    sides = {}
    serial = [b for b in m3_fixture.BLOCKS if plan[b]["execution"] == "serial"]
    if serial:
        one = {"names": serial, "sms": {"expert": list(range(16)), **{b: list(range(16)) for b in serial}},
               "vlm_sms": [], "expert_sms": [], "wrong": {}, "expert_done_ms": 137.8,
               "vlm_block_end_ms": [cells[b, "serial"]["joint_done_ms"] for b in serial]}
        sides["serial"] = one
    for q in sorted({e["vlm_tpcs"] for e in plan_rows if e["execution"] == "co-run"}):
        names = [b for b in m3_fixture.BLOCKS if entry_name(plan[b]) == f"co-run:{q}"]
        one = {"names": names, "sms": {"expert": list(range(2 * q, 16)), **{b: list(range(2 * q)) for b in names}},
               "vlm_sms": list(range(2 * q)), "expert_sms": list(range(2 * q, 16)), "wrong": {},
               "expert_done_ms": cells[names[0], f"co-run:{q}"]["expert_done_ms"],
               "vlm_block_end_ms": [cells[b, f"co-run:{q}"]["vlm_done_ms"] for b in names],
               "versions": {"1": {"sms": {"expert": list(range(2 * q, 16)), **{b: list(range(2 * q)) for b in names}},
                                  "wrong": {}}}}
        sides[str(q)] = one
    if fault == "witness" and "2" in sides:
        sides["2"]["wrong"] = {sides["2"]["names"][0]: [0, 1, 2, 3, 5]}
    wrong = {f"{label}:{name}": sms for label, one in sides.items() for name, sms in one["wrong"].items()}
    if fault == "nowitness" and "2" in sides:
        del sides["2"]
    recorded = [dict(e) for e in plan_rows]
    if fault == "record":
        recorded[1] = {**recorded[1], "execution": "serial", "vlm_tpcs": 8, "expert_tpcs": 8}
    summary["environment"]["co_run"] = {
        "mode": "select", "vlm_tpcs": None, "expert_tpcs": None, "plan_file": str(plan_file),
        "plan": recorded, "quotas": sorted(int(k) for k in sides if k != "serial"),
        "launch": "after r_j one host thread launches the Expert job, then the period's sub-blocks; no start gate",
        "expert_job": "one graph of the 10 steps, one launch, under each side of the plan",
        "proof": {"sides": sides, "wrong": wrong}}
    for dotted, value in (change or {}).items():
        m3_fixture.set_path(summary, dotted, value)
    (folder / "summary_replay.json").write_text(json.dumps(summary, indent=1))
    # the log every window has — where a locked one locked the board — and a locked window's samples (the fixture
    # wrote neither above)
    (folder.with_name(folder.name + ".log")).write_text(m3_fixture.log_text(locked))
    if locked:
        (folder.with_name(folder.name + ".clock")).write_text(m3_fixture.clock_text())
    return folder


if __name__ == "__main__" and len(sys.argv) == 4:
    print(write_select(sys.argv[1], sys.argv[2], sys.argv[3]))
