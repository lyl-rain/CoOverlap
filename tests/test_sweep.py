#!/usr/bin/env python3
"""The budget sweep's reader and its table, without torch or a board (results/20261214-budget-sweep).

1. results/20261214-budget-sweep/sweep_check.py on plan_fixture windows: a clean window passes at any budget
   (the GPU events' cycle is its cell's whatever P says); a window whose sub-block's cycle the fixture shifted
   fails its own row; a period's Expert above 1.08x the median fails; the backlog lines report what the fixture
   built (at a tight D the fixture's lateness carries: slope > 0, a run of violations; at 180 none); the plan
   reader agrees with m3.py's.
2. the same script's sweep_table.py over a fixture batch (4 schemes x 2 budgets, the offline reference pointed at
   the plan batch's real windows): the cells' rows, the focus sections, the offline miss beside the board's, the
   per-refresh needs (the plan batch's sums / 8).

Usage: test_sweep.py [path to the sweep's folder]  (default results/20261214-budget-sweep)"""
import csv
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import plan_fixture  # noqa: E402

SWEEP = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "20261214-budget-sweep"
GRID = ROOT / "results" / "20261213-pair-grid" / "pair_grid.csv"
PLANS = SWEEP / "plans"
failures = []


def want(condition, message):
    print(("  ok   " if condition else "  FAIL ") + message)
    if not condition:
        failures.append(message)


def run_check(folder, plan, m3=True):
    command = [sys.executable, str(SWEEP / "sweep_check.py"), str(folder), str(plan), str(GRID)]
    if m3:
        command += ["--m3", str(ROOT / "pi05" / "m3.py")]
    return subprocess.run(command, capture_output=True, text=True)


def shift_cycle(folder, block, delta):
    """one sub-block's periods' response shifted, its cycle with it (a period whose GPU work is not the cell's)"""
    path = next(folder.glob("periods_P*.csv"))
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        if r["block"] == block:
            r["period_response_ms"] = float(r["period_response_ms"]) + delta
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bump_expert(folder, block, factor):
    path = next(folder.glob("periods_P*.csv"))
    rows = list(csv.DictReader(open(path)))
    one = [r for r in rows if r["block"] == block]
    rows[int(one[len(one) // 2]["period"])]["expert_ms"] = float(one[len(one) // 2]["expert_ms"]) * factor
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def wake_of(folder):
    return [float(r["wake_late_ms"]) for r in csv.DictReader(open(next(folder.glob("periods_P*.csv"))))]


def viol_of(folder, period):
    return [float(r["period_response_wall_ms"]) > period
            for r in csv.DictReader(open(next(folder.glob("periods_P*.csv"))))]


print("1. sweep_check.py on fixture windows")
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    clean = plan_fixture.write_select(scratch / "clean-SEL-2-D180", PLANS / "plan_SEL-2.csv", GRID, period_ms=180, periods=64)
    run = run_check(clean, PLANS / "plan_SEL-2.csv")
    want(run.returncode == 0 and "select check passed" in run.stdout,
         "a clean window at P = 180 passes (the GPU events' cycle is its cell's)"
         + ("" if run.returncode == 0 else " — " + (run.stdout + run.stderr)[-300:]))
    want("violations of P: 0 of 64" in run.stdout and "the longest run of consecutive violations 0" in run.stdout
         and "slope +0 ns a period" in run.stdout, "at 180 the fixture queues nothing: the report says so")
    tight = plan_fixture.write_select(scratch / "tight-SEL-2-D158", PLANS / "plan_SEL-2.csv", GRID, period_ms=158, periods=64)
    run = run_check(tight, PLANS / "plan_SEL-2.csv")
    wake = wake_of(tight)
    want(run.returncode == 0 and "backlog, wake_late_ms" in run.stdout,
         "the tight window's check passes (the gates are on the GPU events, not on P) and reports the backlog")
    want(max(wake) > 5 and viol_of(tight, 158).count(True) > 20,
         f"the fixture at D = 158 queues: max wake_late {max(wake):.2f} ms, {viol_of(tight, 158).count(True)} of 64 late")
    want("slope +" in run.stdout and "the longest run of consecutive violations" in run.stdout,
         "the backlog lines are in the report")
    shifted = plan_fixture.write_select(scratch / "shifted", PLANS / "plan_F.csv", GRID, period_ms=160, periods=64)
    shift_cycle(shifted, "pg2", 20.0)
    run = run_check(shifted, PLANS / "plan_F.csv")
    want(run.returncode == 1 and "cycle off the cell" in run.stdout and "pg2" in run.stdout,
         "a sub-block whose cycle is 20 ms off its cell fails its own row" + ("" if run.returncode else " — " + run.stdout[-200:]))
    bumped = plan_fixture.write_select(scratch / "bumped", PLANS / "plan_F.csv", GRID, period_ms=160, periods=64)
    bump_expert(bumped, "pg4", 1.2)
    run = run_check(bumped, PLANS / "plan_F.csv")
    want(run.returncode == 1 and "1.200" in run.stdout and "Expert off" not in run.stdout.split("the window's own")[0].split("pg4")[-1],
         "a period's Expert at 1.2x its median fails the 1.08 row")
    reader = plan_fixture.write_select(scratch / "reader", PLANS / "plan_SEL-1.csv", GRID, period_ms=165, periods=64)
    run = run_check(reader, PLANS / "plan_SEL-1.csv")
    want(run.returncode == 0, "the plan reader agrees with m3.py's (SEL-1: serial and 2/6 sides)")
    short_plan = scratch / "plan_short.csv"
    short_plan.write_text("\n".join(x for x in (PLANS / "plan_SEL-1.csv").read_text().splitlines() if not x.startswith("pg1,")) + "\n")
    run = run_check(reader, short_plan)
    want(run.returncode != 0 and "are not the plan's" in (run.stdout + run.stderr),
         "a plan that names one sub-block too few is refused: the window's periods are not its plan's")

print("2. sweep_table.py over a fixture batch")
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    batch = scratch / "batch"
    (batch / "plans").mkdir(parents=True)
    for name in ("S", "F", "SEL-1", "SEL-2"):
        (batch / "plans" / f"plan_{name}.csv").write_text((PLANS / f"plan_{name}.csv").read_text())
        for d in (158, 167):
            plan_fixture.write_select(batch / f"sweep-{name}-D{d}", PLANS / f"plan_{name}.csv", GRID, period_ms=d, periods=64)
            (batch / f"sweep-{name}-D{d}.passed").touch()
    plan_fixture.write_select(batch / "sweep-F-D158.attempt1", PLANS / "plan_F.csv", GRID, period_ms=158, periods=64)  # not read
    run = subprocess.run([sys.executable, str(SWEEP / "sweep_table.py"), str(batch), "--grid", str(GRID),
                          "--offline", str(ROOT / "results" / "20261213-m3-select")], capture_output=True, text=True)
    lines = run.stdout.splitlines()
    want(run.returncode == 0, "the table runs over the fixture batch" + ("" if run.returncode == 0 else " — " + run.stderr.strip()[-300:]))
    want("8 windows" in lines[0] and "attempt" not in run.stdout, "eight passed cells; the failed attempt is not read")
    cellrows = [x for x in lines if len(x.split()) > 10 and x.split()[0] in ("158", "167")]
    want(len(cellrows) == 8, f"section 1: one row a cell (got {len(cellrows)})")
    s158 = next(x for x in cellrows if x.split()[0] == "158" and x.split()[1] == "S")
    want(s158.split()[2] == f"{viol_of(batch / 'sweep-S-D158', 158).count(True)}/64" and s158.split()[3] == "64",
         f"section 1: S at 158 misses {viol_of(batch / 'sweep-S-D158', 158).count(True)} of 64, the run of 64 beside")
    want(any(x.startswith("3.  D = 160") for x in lines) is False and any(x.startswith("3.  D = 158") for x in lines),
         "section 3: only the budgets that ran (158 here; 160 when the real batch brings it)")
    gains = [x for x in lines if "F − S" in x and (x.startswith("  158") or x.startswith("  167"))]
    want(len(gains) == 2, "section 4: F − S at both budgets (beside SEL-1 − F and SEL-2 − F)")
    off = [x for x in lines if x.split()[:1] and x.split()[0] in ("158", "167") and x.split()[1:2] and x.split()[1].endswith("%/")]
    want(len(off) == 2 and "62.28%" in off[-1],
         "section 6: the board's miss beside the offline one, the offline recomputed from the plan batch (S at 167: 62.28%)")
    head = next(x for x in lines if "165.66" in x)
    want("161.09" in head and "161.00" in head and "159.23" in head,
         "the header: the schemes' refresh needs, the plan batch's sums / 8")
    last = [x for x in lines if x.lstrip().startswith("sweep-")]
    want(len(last) == 8 and all(x.rstrip().endswith("0") for x in last), "section 7: the eight windows, no reader mismatch")

print("all checks passed" if not failures else f"{len(failures)} FAILED:\n  " + "\n  ".join(failures))
sys.exit(1 if failures else 0)
