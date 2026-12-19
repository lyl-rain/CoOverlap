#!/usr/bin/env python3
"""The schedulers of Step 7.2, without torch or a board (pi05/schedulers.py, tools/pi05_scheduler.py).

1. the frozen timing table: its sha256, the A3 grid, the hand-written plan's edges
2. every scheduler against Codex's compiler (tools/pi05_full_tpc.py) and the comparison script's table
   (results/20261218-step72-schedulers/reference/screen.csv) on the 701 budgets of the scan — the paths, k, the
   publication, the slack, the comparison's four counts; the scan's 485 feasible budgets
3. the exhaustive optimum against dp in every candidate set on the same 701 budgets, and on random tables; two small
   tables where the greedy scheduler is not dp (it fails where dp has a plan; it gets a later plan of equal length)
4. the plan table of the request, the replayer's plan file and option list through the executor's own parser and
   reader (pi05/replay_run.py's parse_args and read_plan, read out of its source); wrong files refused
5. one budget's records and timings; the adaptive table's bytes = Codex's compiler's, and its reference copy
6. identical plans measured once (dedup)
7. the entry: one budget, a small scan, the refusals

Usage: test_schedulers.py   (the checks that need Codex's files are skipped, saying so, where those files are not)"""
import contextlib
import csv
import importlib.util
import io
import json
import pathlib
import random
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pi05"))
sys.path.insert(0, str(ROOT / "tools"))
import schedulers as S   # noqa: E402
import pi05_scheduler as cli   # noqa: E402

STEP = ROOT / "results" / "20261218-step72-schedulers"
SCREEN = STEP / "reference" / "screen.csv"
failures, checks = [], 0


def want(condition, message):
    global checks
    checks += 1
    print(("  ok   " if condition else "  FAIL ") + message)
    if not condition:
        failures.append(message)


def skip(message):
    print("  skip " + message + " (not in this tree)")


def quiet(argv):
    """The entry with its output swallowed -> (the exit code or None, what it printed)."""
    out = io.StringIO()
    code = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = cli.main(argv)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue()


def ids(path):
    return tuple(e.id for e in path) if path is not None else None


# ---- 1. the table -------------------------------------------------------------------------------------------
print("1. the frozen timing table")
edges, table_path = S.load_timing()
want(len(edges) == 1520 and table_path.name == "timing.csv", "the default table loads: 1,520 A3 edges")
want(table_path == STEP / "codex" / "timing.csv" or table_path == ROOT / S.TIMING_SOURCES[-1],
     f"it comes from {table_path.relative_to(ROOT)}")
rows = list(csv.DictReader(table_path.read_text().splitlines()))
want(all(float(r["max_expert"]) >= float(r["expert"]) - 1e-12 and float(r["max_joint"]) >= float(r["joint"]) - 1e-12
         for r in rows), "the times are the five fits' maximum: never below the first fit")
want(sum(int(r["known"]) for r in rows) == 105, "105 edges have a measurement of the same configuration; 1,415 are the model's")
by_id = {e.id: e for e in edges}
want(all(edge in by_id for edge in S.MANUAL_PLAN) and all(by_id[edge].q == 2 for edge in S.MANUAL_PLAN),
     "the hand-written plan SigLIP+2 | 6 | 6 | 4 at 2/6 is in the table")
want(all(e.need == max(e.expert, e.joint + 3.0) for e in edges), "an edge's need = max(E, J + 3): D = P and the 3 ms margin")
with tempfile.TemporaryDirectory() as scratch:
    bad = pathlib.Path(scratch) / "timing.csv"
    bad.write_text(table_path.read_text().replace("138.74328300000002", "138.74328300000003", 1))
    try:
        S.load_timing(bad)
        refused = False
    except ValueError:
        refused = True
    want(refused, "a table with one digit changed is refused (the sha256)")
    want(S.load_timing(table_path)[0] == edges, "an explicit --timing path gives the same edges")

# ---- 2. every scheduler against Codex's compiler and the comparison script ------------------------------------
print("2. the schedulers against Codex's compiler and the comparison script on the grid")
periods = S.periods_of("150:220:0.1")
want(len(periods) == 701 and periods == [n / 10 for n in range(1500, 2201)] and periods[0] == 150.0 and periods[-1] == 220.0,
     "the grid 150:220:0.1 is 701 budgets, each the same double as n / 10")
have_codex = S.FULL_TPC.is_file() and SCREEN.is_file()
if have_codex:
    spec = importlib.util.spec_from_file_location("pi05_full_tpc", S.FULL_TPC)
    ft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ft)
    theirs = ft.load()
    screen = {float(r["period_ms"]): r for r in csv.DictReader(SCREEN.open())}
    want(len(screen) == 701, "the comparison script's table has the same 701 budgets")
    wrong = {"dp": 0, "serial": 0, "fixed-q2": 0, "best-fixed": 0, "screen": 0}
    feasible = greedy_same = 0
    count = {"fewer": 0, "earlier": 0, "slack": 0, "equal": 0}
    for p in periods:
        adj = S.candidates(edges, p)
        mine = {"dp": S.dp(adj, p)[0], "serial": S.dp(adj, p, ())[0], "fixed-q2": S.dp(adj, p, (2,))[0],
                "best-fixed": S.best_fixed(adj, p)[0], "greedy": S.greedy(adj, p)[0]}
        wrong["dp"] += ids(mine["dp"]) != ids(ft.plan(ft.graph(theirs, p), p))
        wrong["serial"] += ids(mine["serial"]) != ids(ft.plan(ft.graph(theirs, p, ()), p))
        wrong["fixed-q2"] += ids(mine["fixed-q2"]) != ids(ft.plan(ft.graph(theirs, p, (2,)), p))
        single = min(filter(bool, [ft.plan(ft.graph(theirs, p, (q,)), p) for q in range(1, 8)]),
                     key=lambda w: (len(w), w[-1].publish, max(e.need for e in w)), default=None)
        wrong["best-fixed"] += ids(mine["best-fixed"]) != ids(single)
        row = screen[p]
        for name, column in (("serial", "serial"), ("fixed-q2", "q2"), ("best-fixed", "single"), ("greedy", "greedy"), ("dp", "dp")):
            path = mine[name]
            if path is None:
                wrong["screen"] += row[column + "_path"] != ""
                continue
            f = S.facts(path, p)
            wrong["screen"] += (row[column + "_path"] != f["path"] or int(row[column + "_k"]) != f["k"]
                                or abs(float(row[column + "_publish_ms"]) - round(f["publish_ms"], 5)) > 1e-9
                                or abs(float(row[column + "_slack_ms"]) - round(f["min_slack_ms"], 5)) > 1e-9)
        if mine["dp"] is None:
            wrong["screen"] += row["vs_best_single_quota"] != "unavailable"
            continue
        feasible += 1
        greedy_same += mine["greedy"] == mine["dp"]
        wrong["screen"] += int(row["greedy_path_matches_dp"]) != int(mine["greedy"] == mine["dp"])
        fa, fb = S.facts(mine["best-fixed"], p), S.facts(mine["dp"], p)
        # the script's statuses name what the all-quota path (dp) gains over the best single quota
        if fa["k"] > fb["k"]:
            status, key = "fewer_ticks", "fewer"
        elif fa["publish_ms"] - fb["publish_ms"] > 1e-8:
            status, key = "earlier_publication", "earlier"
        elif fb["min_slack_ms"] - fa["min_slack_ms"] > 1e-8:
            status, key = "more_slack", "slack"
        else:
            status, key = "equal", "equal"
        count[key] += 1
        wrong["screen"] += row["vs_best_single_quota"] != status
        wrong["screen"] += abs(float(row["pub_gain_vs_best_single_ms"])
                               - round((fa["k"] - fb["k"]) * p + fa["publish_ms"] - (fa["k"] - 1) * p
                                       - (fb["publish_ms"] - (fb["k"] - 1) * p), 5)) > 1e-9
    want(wrong["dp"] == 0, "dp gives Codex's plan over the whole candidate set on the 701 budgets (the paths)")
    want(wrong["serial"] == 0 and wrong["fixed-q2"] == 0, "serial and fixed-q2 give Codex's plan in their own sets on the 701 budgets")
    want(wrong["best-fixed"] == 0, "best-fixed is the comparison script's best single quota on the 701 budgets")
    want(wrong["screen"] == 0, "serial, fixed-q2, best-fixed, greedy, dp: path, k, publication and slack = screen.csv on the 701 budgets")
    want(feasible == 485 and greedy_same == 485, "dp has a plan at 485 budgets; greedy's plan is dp's at all 485")
    want(count == {"fewer": 0, "earlier": 293, "slack": 3, "equal": 189},
         f"dp against best-fixed: dp publishes earlier at {count['earlier']}, only keeps more slack at {count['slack']}, uses fewer "
         f"periods at {count['fewer']}, equal at {count['equal']} (the plan's 293 / 3 / 0 / 189)")
else:
    skip("the cross-checks against tools/pi05_full_tpc.py and reference/screen.csv")

# ---- 3. the exhaustive optimum ------------------------------------------------------------------------------
print("3. the exhaustive optimum against dp")
wrong = 0
worst = 0
for p in periods:
    adj = S.candidates(edges, p)
    best, n = S.exhaustive(adj)
    worst = max(worst, n)
    wrong += ids(best) != ids(S.dp(adj, p)[0])
    for quotas in ((), (2,), (1,)):
        wrong += ids(S.exhaustive(adj, quotas)[0]) != ids(S.dp(adj, p, quotas)[0])
want(wrong == 0, "the enumerated optimum and dp give the same plan in the whole set and the serial, quota-2 and quota-1 sets, on the 701 budgets")
want(worst <= 2000, f"at most {worst} shortest plans at one budget: the enumeration stays small")


def synth(i, j, q, expert, joint, publish, known=1):
    return S.Edge(f"{i}-{j}/{j - i}/{q}/{'Serial' if q == 8 else 'Fixed'}", i, j, q, known, float(expert), float(joint),
                  float(publish), float(joint - expert) if q == 8 else 0.0)


rng = random.Random(20261218)
wrong = tried = with_plan = untied = 0
for _ in range(400):
    table = []
    for i in range(S.END):
        for j in range(i + 1, min(S.END, i + 4) + 1):
            for q in rng.sample([*S.QUOTAS, 8], rng.randint(1, 3)):
                expert = rng.uniform(80, 190)
                table.append(synth(i, j, q, expert, rng.uniform(0.6, 1.05) * expert + rng.uniform(-6, 6), rng.uniform(40, 185),
                                   rng.randint(0, 1)))
    period = rng.uniform(100, 200)
    adj = S.candidates(tuple(table), period)
    for quotas in ((), (2,), S.QUOTAS):
        tried += 1
        paths = S.shortest_paths(adj, quotas)
        best = min(paths, key=S.rank, default=None)
        mine = S.dp(adj, period, quotas)[0]
        with_plan += best is not None
        top = lambda w: None if w is None else (len(w), w[-1].publish, max(e.need for e in w))   # noqa: E731
        wrong += top(best) != top(mine)
        if len({top(w) for w in paths}) == 1 and len({S.rank(w) for w in paths}) == 1:   # one plan on every count of the ranking
            untied += 1
            wrong += ids(best) != ids(mine)
want(wrong == 0 and with_plan > 100 and untied > 20, f"on 400 random tables ({tried} candidate sets, {with_plan} with a plan) the enumerated "
    f"optimum and dp agree on periods, publication and smallest slack; on the {untied} sets with a single best plan on every count, on the plan")
table = (synth(0, 10, 2, 90, 80, 0), synth(10, 19, 2, 105, 80, 90), synth(0, 6, 2, 80, 70, 0), synth(6, 13, 2, 80, 70, 0),
         synth(13, 19, 2, 80, 70, 90))
adj = S.candidates(table, 100.0)
want(S.greedy(adj, 100.0)[0] is None and ids(S.dp(adj, 100.0)[0]) == (table[2].id, table[3].id, table[4].id),
     "a table where greedy has no plan and dp a three-period one (the furthest edge is a dead end)")
table = (synth(0, 10, 2, 90, 80, 0), synth(10, 19, 2, 91, 80, 80), synth(0, 9, 2, 60, 50, 0), synth(9, 19, 2, 60, 50, 20))
adj = S.candidates(table, 100.0)
solved = S.solve_budget(table, 100.0, schedulers=("greedy", "dp"), repeats=3)
want(solved["records"]["greedy"]["gap_ticks"] == 0 and solved["records"]["greedy"]["gap_publish_ms"] == 60.0
     and solved["records"]["greedy"]["gap_slack_ms"] == 31.0 and solved["records"]["greedy"]["same_as_optimum"] == 0
     and solved["records"]["dp"]["same_as_optimum"] == 1,
     "a table where greedy gets a two-period plan 60 ms later with 31 ms less slack: the record says so; dp is the optimum")
want(ids(S.best_fixed(adj, 100.0)[0]) == ids(S.dp(adj, 100.0)[0]), "best-fixed over one quota is dp over that quota")

# ---- 4. the plan table, the replayer's plan file and option list ---------------------------------------------
print("4. the plan table and the executor's own reading of the plan file and the options")
period = 185.0
manual = S.manual_fixed(by_id, period)[0]
rows = S.plan_rows(manual, period)
want([(r["period"], r["start_layer"], r["end_layer"], r["vlm_tpcs"], r["expert_tpcs"]) for r in rows]
     == [(1, "SigLIP", 2, 2, 6), (2, 3, 8, 2, 6), (3, 9, 14, 2, 6), (4, 15, 18, 2, 6)],
     "the hand-written plan at 185 ms is the request's example table: SigLIP–2, 3–8, 9–14, 15–18, 2 and 6 TPCs")
f = S.facts(manual, period)
want(f["k"] == 4 and abs(f["publish_ms"] - 666.17789) < 1e-5 and abs(f["min_slack_ms"] - 6.82275) < 1e-5 and f["extrapolated_edges"] == 0,
     "k = 4, the publication 666.178 ms, the smallest slack 6.823 ms, no extrapolated edge")
first = by_id[S.MANUAL_PLAN[0]]
want(all(abs(r["slack_ms"] - round(period - e.need, 3)) < 1e-9 for r, e in zip(rows, manual))
     and first.joint + S.MARGIN > first.expert and abs(rows[0]["slack_ms"] - round(185 - 175.177 - 3, 3)) < 2e-3,
     "a period's 剩余余量 = P − max(E, J + 3): the first period's is bound by the joint gate (6.823 ms)")
want(all(abs(r["slack_ms"] - min(r["joint_slack_ms"], r["expert_slack_ms"])) < 1.1e-3 for r in rows),
     "the slack left is the smaller of the joint side's and the Expert side's")
want(S.takes(manual) == [3, 6, 6, 4] and S.lead_in(4) == 8 and S.lead_in(3) == 9 and S.lead_in(6) == 12 and S.lead_in(9) == 9
     and S.lead_in(12) == 12 and S.lead_in(5) == 10, "--plan 3,6,6,4 (the first period takes siglip too); --lead-in a multiple of k, at least 8")
selected = S.select_rows(manual)
want([r[0] for r in selected] == ["siglip"] + [f"pg{n}" for n in range(18)] and all(r[1:] == ("co-run", 2, 6) for r in selected),
     "the replayer's plan file: siglip, pg0 … pg17, each with its period's entry")
serial185 = S.dp(S.candidates(edges, 185.0), 185.0, ())[0]
want(all(row[1:] == ("serial", 8, 8) for row in S.select_rows(serial185)), "a serial plan's rows are serial, 8 and 8")
parse, read_plan = S.executor()
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    checked = 0
    bad = []
    for p in periods[::17] + [177.0, 180.0, 185.0, 188.0, 190.0, 191.0, 200.0, 218.0, 220.0]:
        adj = S.candidates(edges, p)
        for quotas in (S.QUOTAS, (), (2,)):
            path = S.dp(adj, p, quotas)[0]
            if path is None:
                continue
            file = scratch / "plan.csv"
            file.write_text(S.select_text(path))
            args = S.check_static(S.replay_args_static(path, p, file, scratch / "out", 250), file)
            plan = read_plan(file)
            checked += 1
            if (args.co_run != "select" or args.arrive != len(path) or sum(args.plan) != len(plan)
                    or len(args.block_layers.split(",")) != 18 or float(args.period_ms[0]) != p or args.lead_in % len(path)
                    or args.lead_in < 8 or not args.lifecycle or args.layout != "contract" or args.steps != 10):
                bad.append((p, quotas))
    want(checked > 100 and not bad, f"{checked} static plans of the grid pass the replayer's own parse_args and read_plan (the select path, single-layer graphs)")
    at = {(e.i, e.j, e.q): e for e in edges}
    mixed = (at[0, 1, 2], at[1, 5, 8], at[5, 9, 8], at[9, 19, 2])
    file = scratch / "mixed.csv"
    file.write_text(S.select_text(mixed))
    want(len(read_plan(file)) == 19 and read_plan(file)[1][1] == "serial" and read_plan(file)[-1][1] == "co-run",
         "a plan with serial periods and co-run ones reads as the replayer wants it")
    file.write_text(S.select_text(mixed).replace("pg0,serial,8,8", "pg0,serial,2,6"))
    try:
        read_plan(file)
        refused = False
    except SystemExit:
        refused = True
    want(refused, "a plan file that calls a serial period 2/6 is refused by read_plan")
    file.write_text(S.select_text(mixed).replace("pg0,serial,8,8\n", ""))
    want(len(read_plan(file)) == 18 and not S.same_plan(file.read_text(), manual) and S.same_plan(S.select_text(manual, "whoever"), manual),
         "a plan file with a sub-block missing reads as 18 rows (the replayer's replay checks the count against the split); "
         "same_plan looks at the rows, not at who chose the plan")

# ---- 5. one budget's records; the adaptive table ------------------------------------------------------------
print("5. the records of one budget and the adaptive table")
solved = S.solve_budget(edges, 185.0, schedulers=S.SCHEDULERS, repeats=5, with_table=True)
want(list(solved["records"]) == list(S.SCHEDULERS) and all(set(r) == set(S.RECORD_COLUMNS) for r in solved["records"].values())
     and all(set(r) == set(S.TIMING_COLUMNS) for r in solved["timing"].values()) and "exhaustive-optimum" in solved["timing"],
     "a record and a timing row a scheduler, every column there, and the exhaustive optimum's cost beside")
r = solved["records"]
want(all(r[n]["status"] == "RUN" for n in S.SCHEDULERS), "at 185 ms every scheduler has a plan")
want(r["manual-fixed"]["path"] == r["fixed-q2"]["path"] == r["best-fixed"]["path"] == "SigLIP+2@2|6@2|6@2|4@2"
     and r["greedy"]["path"] == r["dp"]["path"] == r["adaptive"]["path"] == "SigLIP+2@2|6@2|6@2|4@3",
     "at 185 ms: manual-fixed = fixed-q2 = best-fixed; greedy = dp = adaptive")
serial_f, dp_f = S.facts(solved["plans"]["serial"], 185.0), S.facts(solved["plans"]["dp"], 185.0)
want(all(r[n]["gap_ticks"] == 0 and r[n]["same_as_optimum"] == 1 for n in S.SCHEDULERS) and r["serial"]["full_gap_ticks"] == 2
     and abs(r["serial"]["full_gap_publish_ms"] - (serial_f["publish_ms"] - dp_f["publish_ms"])) < 1e-5
     and abs(serial_f["publish_ms"] - dp_f["publish_ms"] - 450.71655) < 1e-4
     and abs(r["manual-fixed"]["full_gap_publish_ms"] - 33.27257) < 1e-5
     and abs(r["manual-fixed"]["full_gap_slack_ms"] + 0.95578) < 1e-5 and r["greedy"]["same_as_full_optimum"] == 1,
     "the gaps: every scheduler is its own set's optimum; serial is 2 periods and 450.7 ms behind the whole set's; "
     "the hand-written plan 33.3 ms behind it with 0.96 ms more slack")
want(r["greedy"]["extrapolated_edges"] == 1 and r["manual-fixed"]["extrapolated_edges"] == 0,
     "dp's plan at 185 ms uses one edge without a measurement (4 layers at 3/5): the record says so")
t = solved["timing"]
want(all(float(t[n]["plan_us"]) > 0 and int(t[n]["repeats"]) == 5 for n in S.SCHEDULERS) and t["best-fixed"]["dp_calls"] == 7
     and t["dp"]["dp_calls"] == 1 and t["manual-fixed"]["examined"] == 4, "the planning time and the compute of every scheduler are recorded")
want(t["adaptive"]["nominal_path_reproduced"] is True and t["adaptive"]["decide_us"] > 0 and t["adaptive"]["table_compile_us"] > 0
     and len(t["adaptive"]["table_sha256"]) == 64, "the adaptive scheduler: the table compiled, one decision timed, the nominal path reproduces dp's plan")
none = S.solve_budget(edges, 170.0, schedulers=S.SCHEDULERS, repeats=3)
want(all(none["records"][n]["status"] == "NO_PLAN" and none["plans"][n] is None for n in S.SCHEDULERS)
     and none["timing"]["adaptive"]["table_sha256"] == "" and none["full_optimum"] is None and none["full_shortest_paths"] == 0,
     "at 170 ms no scheduler has a plan: NO_PLAN rows, no table")
need = by_id[S.MANUAL_PLAN[0]].need
low = S.solve_budget(edges, 173.1, schedulers=("manual-fixed", "dp"), repeats=3)
want(178 < need < 179 and low["records"]["manual-fixed"]["status"] == "NO_PLAN"
     and f"{S.MANUAL_PLAN[0]} needs {need:.2f} ms" == low["records"]["manual-fixed"]["why"]
     and low["records"]["dp"]["status"] == "RUN",
     f"at 173.1 ms the hand-written plan is refused by its SigLIP edge ({S.MANUAL_PLAN[0]} needs {need:.2f} ms = its joint + 3); dp has another")
just = S.solve_budget(edges, round(need + 0.1, 1), schedulers=("manual-fixed",), repeats=3)
want(just["records"]["manual-fixed"]["status"] == "RUN", f"…and from {need + 0.1:.1f} ms on it has a plan")
if have_codex:
    text = json.dumps(ft.compile_table(ft.load(), 185.0), allow_nan=False, indent=1) + "\n"
    want(solved["table"] == text, "the adaptive table's bytes are Codex's compiler's own output")
    reference = STEP / "reference" / "P185.0_publish_adaptive.json"
    want(reference.is_file() and reference.read_text() == solved["table"], "…and the reference copy of 2026-12-18 (Codex's tables/)")
    want(json.loads(text)["plan"] == {str(e.i): e.id for e in solved["plans"]["dp"]}, "the table's plan is dp's plan")
else:
    skip("the adaptive table's bytes against Codex's compiler and its reference copy")
_table180, text180 = S.online_table(edges, 180.0)
want(abs(json.loads(text180)["period_ms"] - 180.0) < 1e-9, "the online table compiles at 180 ms too")

# ---- 6. identical plans measured once -----------------------------------------------------------------------
print("6. identical plans measured once")
measured = S.dedup([solved])
want(len(measured) == 3 and sorted(m["n_schedulers"] for m in measured) == [1, 2, 3]
     and next(m for m in measured if m["n_schedulers"] == 3)["schedulers"] == "manual-fixed|fixed-q2|best-fixed"
     and next(m for m in measured if m["n_schedulers"] == 2)["schedulers"] == "greedy|dp"
     and sum(m["online_twin"] for m in measured) == 1,
     "at 185 ms the six static schedulers' plans are three windows: three share one, two another; the adaptive initial plan is one of them")
want(S.dedup([none]) == [], "no plan at all: no window")

# ---- 7. the entry -------------------------------------------------------------------------------------------
print("7. the entry (tools/pi05_scheduler.py)")
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    code, printed = quiet(["--scheduler", "greedy", "--period-ms", "185", "--out", str(scratch), "--repeats", "3"])
    want(code == 0 and "SigLIP+2@2|6@2|6@2|4@3" in printed and "回放命令" in printed and "632.905" in printed,
         "one budget prints the plan, the six items and the replay command")
    files = sorted(p.name for p in scratch.rglob("*") if p.is_file())
    want(files == ["P185.0_greedy_plan.csv", "P185.0_greedy_record.json", "SigLIP+2@2_6@2_6@2_4@3.csv"],
         "the files of one budget: the plan table, the record, the replayer's plan file")
    record = json.loads((scratch / "P185.0_greedy_record.json").read_text())
    want(record["record"]["k"] == 4 and record["record"]["publish_ms"] == 632.90532 and record["record"]["min_slack_ms"] == 5.86697
         and record["record"]["extrapolated_edges"] == 1 and record["timing"]["plan_us"] > 0
         and record["replay_static"][:3] == ["bash", str(cli.REPLAY), "--layout"] and "gap_ticks" in record["record"],
         "the record carries the six items of the request: k, the publication, the smallest slack, the extrapolation flag, the planning time, the gap")
    plan_table = (scratch / "P185.0_greedy_plan.csv").read_text().splitlines()
    want(plan_table[0] == "# " + " | ".join(S.PLAN_COLUMNS_ZH) and plan_table[1] == ",".join(S.PLAN_COLUMNS) and len(plan_table) == 6,
         "the plan table file: the Chinese names of the request's columns, the column ids, one row a period")
    chosen = read_plan(scratch / "select" / "SigLIP+2@2_6@2_6@2_4@3.csv")
    want(chosen[0] == ("siglip", "co-run", 2, 6) and chosen[1:3] == [("pg0", "co-run", 2, 6), ("pg1", "co-run", 2, 6)]
         and chosen[15:] == [(f"pg{n}", "co-run", 3, 5) for n in range(14, 18)] and chosen[14] == ("pg13", "co-run", 2, 6),
         "the written plan file: SigLIP and the first two layers at 2/6, the last four layers at 3/5 (the replayer's reader reads it)")
    code, _printed = quiet(["--scheduler", "dp", "--period-ms", "185", "--out", str(scratch), "--repeats", "3"])
    want(code == 0 and sorted(p.name for p in (scratch / "select").iterdir()) == ["SigLIP+2@2_6@2_6@2_4@3.csv"],
         "dp at the same budget has the same plan: the plan file is written once")
    (scratch / "select" / "SigLIP+2@2_6@2_6@2_4@3.csv").write_text("# another\nblock,execution,vlm_tpcs,expert_tpcs\nsiglip,co-run,1,7\n")
    code, _printed = quiet(["--scheduler", "dp", "--period-ms", "185", "--out", str(scratch), "--repeats", "3"])
    want(isinstance(code, str) and "another plan" in code, "a plan file of the same name with another plan is refused")
    code, printed = quiet(["--scheduler", "adaptive", "--period-ms", "185", "--out", str(scratch / "adaptive"), "--repeats", "3"])
    text = (scratch / "adaptive" / "table_P185.0_publish_adaptive.json").read_text()
    want(code == 0 and text == solved["table"] and "在线机制的回放命令" in printed,
         "the adaptive scheduler writes its online table (the compiler's bytes) and prints the online replay command")
    record = json.loads((scratch / "adaptive" / "P185.0_adaptive_record.json").read_text())
    online, static = record["replay_adaptive"], record["replay_static"]
    want(online[online.index("--co-run") + 1] == "online" and online[online.index("--policy") + 1] == "full"
         and online[online.index("--online-quotas") + 1] == "1,2,3,4,5,6,7" and online[online.index("--append") + 1] == "none"
         and static[static.index("--co-run") + 1] == "select",
         "the adaptive record names both replays: the online mechanism, and its initial plan's static counterpart")
    code, printed = quiet(["--scheduler", "all", "--scan", "185:186:0.5", "--out", str(scratch / "scan"), "--repeats", "3"])
    made = sorted(p.name for p in (scratch / "scan").iterdir())
    expected = sorted(["conditions.json", "measurements.csv", "measurement_plan.txt", "records.csv", "summary.txt", "timing.csv",
                       "select"]
                      + [f"plans_{n}.{ext}" for n in S.SCHEDULERS for ext in ("csv", "txt")])
    want(code == 0 and made == expected and "3 budgets" in printed and "checked by the executor's own code: all 4 plan files" in printed
         and "P = 185 ms — 3 windows" in (scratch / "scan" / "measurement_plan.txt").read_text(), "a three-budget scan writes the records, the timings, the plan books, the plan files, the measurement plan, the conditions and the summary")
    scan_records = list(csv.DictReader((scratch / "scan" / "records.csv").open()))
    want(len(scan_records) == 21 and {r["scheduler"] for r in scan_records} == set(S.SCHEDULERS), "the scan's records.csv: a row a scheduler and budget")
    long = list(csv.DictReader((scratch / "scan" / "plans_dp.csv").open()))
    want(len(long) == 12 and long[0]["period"] == "1" and long[0]["start_layer"] == "SigLIP" and long[4]["start_layer"] == "SigLIP"
         and all(int(row["period"]) <= 4 for row in long), "the scan's plan tables: one row a period of every budget's plan")
    plan_files = sorted((scratch / "scan" / "select").iterdir())
    want([p.name for p in plan_files] == ["SigLIP+1@3_6@3_6@3_5@3.csv", "SigLIP+2@2_6@2_6@2_4@2.csv", "SigLIP+2@2_6@2_6@2_4@3.csv",
                                          "SigLIP@S_4@S_4@S_4@S_4@S_2@S.csv"] and all(len(read_plan(p)) == 19 for p in plan_files),
         "the three budgets' plans are four plan files (at 186 ms best-fixed leaves quota 2 for quota 3), each read by the replayer's reader")
    cells = list(csv.DictReader((scratch / "scan" / "measurements.csv").open()))
    want(len(cells) == 10 and sum(int(m["n_schedulers"]) for m in cells) == 18 and sum(int(m["online_twin"]) for m in cells) == 3,
         "measurements.csv: the 18 static cells of the three budgets are 10 windows; each budget has the adaptive twin")
    conditions = json.loads((scratch / "scan" / "conditions.json").read_text())
    want(conditions["conditions"]["quota_range_tpcs"] == [1, 2, 3, 4, 5, 6, 7] and conditions["conditions"]["margin_ms"] == 3.0
         and "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1" in conditions["conditions"]["cuda_graph"]
         and conditions["code_sha256"]["pi05/schedulers.py"] == cli.sha256_of(ROOT / "pi05" / "schedulers.py"),
         "conditions.json: the fixed conditions of the request and the code's sha256")
    refusals = []
    for argv in (["--scheduler", "dp"], ["--scheduler", "dp", "--period-ms", "185", "--scan", "185:186:1"],
                 ["--scheduler", "all", "--scan", "185:186:1"], ["--scheduler", "dp", "--period-ms", "185", "--run"],
                 ["--scheduler", "dp", "--period-ms", "185", "--scan", "150:120:1", "--out", str(scratch)],
                 ["--scheduler", "dp", "--period-ms", "185", "--timing", str(scratch / "nope.csv")],
                 ["--scheduler", "manual-fixed", "--period-ms", "170", "--out", str(scratch / "low")]):
        refusals.append(quiet(argv)[0])
    want(refusals == [2, 2, 2, 2, 2, 2, 0], "refused (exit 2): no budget; a budget and a scan; a scan without --out; --run without --replay-out; a scan that runs backwards; a missing table — and a scheduler without a plan at a budget is said, not refused")

# ---- a single-quota table (Step 7.3's Smoke-1, results/20261218-step73-acceptance): the compiler over one quota's co-run edges
# and the serial ones — the best single quota on the executor's online path
Policy = S.policy_class()
for period in (180.0, 188.0, 190.0, 192.5, 200.0):
    res = S.solve_budget(edges, period)
    best = res["plans"]["best-fixed"]
    q = sorted({e.q for e in best if e.q != S.TPCS})
    one, text = S.online_table(edges, period, quotas=q)
    pol = Policy(one)
    want(len(q) == 1 and one["menu_quotas"] == q and one["plan_quotas"] == q and len(one["edges"]) == 190 * 2
         and {e["q"] for e in one["edges"]} == {q[0], S.TPCS} and one["dispatch_rule"] == "best_publish_suffix"
         and one["source"]["timing_rows"] == 380 and json.loads(text) == one,
         f"P = {period}: a table of quota {q}'s edges and the serial ones alone (380), menu_quotas {q}, the publish rule kept")
    want([one["plan"][str(i)] for i in sorted(one["plan"], key=int)] == [e.id for e in best] and S.nominal_trace(one, best)[0],
         f"P = {period}: the single-quota table's plan is best-fixed's ({S.label(best)}) and its lookups walk it when nothing is lost")
    want(pol.policies == ("fixed", "layers", "full") and pol.menu == q and pol.best_publish_suffix
         and {e.q for edges_ in pol.allowed.values() for e in edges_} == {q[0], S.TPCS},
         f"P = {period}: the policy reads it — three policies, the menu one quota, nothing else launchable")
    prefix, edges_run = 0, set()
    for d in (0.0, 3.0, 10.0, 25.0):
        decision = pol.decide("full", 9, d)
        edges_run |= {decision["edge"].q} if decision["status"] == "RUN" else set()
    want(edges_run <= {q[0], S.TPCS}, f"P = {period}: whatever the delay, only quota {q[0]} or a serial edge is launched ({sorted(edges_run)})")
for bad in ((), (8,), (0,), (1, 8), (2, 9)):
    try:
        S.online_table(edges, 180.0, quotas=bad)
        want(False, f"quotas {bad} are refused")
    except ValueError:
        want(True, f"quotas {bad} are refused (the co-run quotas are 1..7)")
want(S.online_table(edges, 180.0)[1] == text180, "the table of all seven quotas is what it was: byte for byte Codex's compiler's")

print(f"all {checks} checks passed" if not failures else f"{len(failures)} of {checks} FAILED:\n  " + "\n  ".join(failures))
sys.exit(1 if failures else 0)
