#!/usr/bin/env python3
"""Checks of Step 6.5.3's own pieces (results/20261218-step653-l2): the decision table and its six policies (what
on_tables.py compiles from Codex's frozen copies where they are beside: the Mac; the frozen hashes everywhere), the
loss sequences (L2: every period a loss drawn independently and uniformly from 0 to 20 ms — three new seeds of Step
6.5's rule, the rule checked against that batch's own L2 file; the three test sequences), the window list with what
each sequence gives on the frozen times (on.expect) — Full above Full-Q2 in both calibres, the first action's median
one period's worth apart where the k medians differ, the given-up refreshes —, on.py's options and what
replay_run.py's own parse_args makes of them (exec'd from the source), its check on stub windows (on_fixture.py: the
real loop on a virtual clock) — the six windows clean and untimed, with or without a refresh given up, every fault
caught by its row, and Step 6.5.1's tests of the row of every refresh's work: a stub in which a refresh is given up
after some layers, after an append, with nothing advanced — the faults of the layers each refused —, the statistics the
user asked for with this batch (the first action's mean and tail, the refreshes of the first 180 s and its boundary,
the runs of pauses, the given-up refreshes' layers, the longest KV interval and what it spans), the gates at their
edges, the commands the driver calls, and the table script on stub windows — with Step 6.5's first L2 round read from
its records as the user's message quotes it. No GPU, no torch, no board.

    python3 -B test_on.py        (on the Mac and on the board, the system python)
"""
import argparse
import ast
import contextlib
import csv
import hashlib
import io
import json
import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402
import on_fixture as fx  # noqa: E402

online_policy, m3 = on.online_policy, on.m3
checks = 0
TABLE = "table_P180.json"
ROUNDS, LABELS, TESTS = on.ROUNDS, on.LABELS, on.TESTS
ORDER = (("N1", "Full-Q2"), ("N1", "Full"), ("N2", "Full"), ("N2", "Full-Q2"), ("N3", "Full-Q2"), ("N3", "Full"))
NAMES = [f"s653-{r}-{on.TAGS[l]}" for r, l in ORDER]
SEQUENCES = {"N1": "seq_N1.txt", "N2": "seq_N2.txt", "N3": "seq_N3.txt"}
SEEDS = (20261224, 20261225, 20261226)
ORIGINAL, ORIGINAL_SEED = "seq_L2.txt", 20261219           # Step 6.5's L2 file: the rule checked against it; its windows read in the table
ORIGINAL_SHA = "fc900f7009ec19b0d935b6e0b8f63e589e047d6ee93cfd0acf9ebbaca94e64a2"
S65 = HERE.parent / "20261217-step65-random"
FROZEN = {TABLE, "on_windows_frozen.csv", "on_sequences.json", *SEQUENCES.values(), "seq_T1.txt", "seq_T2.txt", "seq_T3.txt", "on_expectations.txt"}
NEW = ("action_mean_ms", "action_p95_ms", "in_180s_completed", "in_180s_ontime_five", "longest_pause_run", "unfinished_layers_total",
       "kv_gap_over_patience", "kv_gap_over_patience_given_up", "within_by_limit")     # what Step 6.5.3 adds to a row of on_results.csv


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL: {what}")


def failed_names(rows, failed):
    return [r[1] for r in rows if r in failed]


def parse_args_of(argv):
    """replay_run.py's parse_args on `argv`, read out of its source (the module imports torch), as tests/test_m3.py
    does: with the constants and the helpers it reads (CO_RUN, the policies' names, APPENDABLE, tick_losses,
    loss_sequence) and blocks_run.py's add_split_options, which it calls."""
    pi05 = fx.REPLAY.parent

    def parts_of(path, keep):
        source = path.read_text()
        return [ast.get_source_segment(source, n) for n in ast.parse(source).body if keep(n)]
    ns = {"argparse": argparse, "pathlib": pathlib, "hashlib": hashlib, "__doc__": ast.get_docstring(ast.parse(fx.REPLAY.read_text())),
          "HERE": pi05, "POLICIES": online_policy.POLICIES, "APPENDABLE": online_policy.APPENDABLE}
    exec("\n\n".join(
        parts_of(fx.REPLAY, lambda n: isinstance(n, ast.FunctionDef) and n.name in ("parse_args", "tick_losses", "loss_sequence")
                 or isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "CO_RUN" for t in n.targets))
        + parts_of(pi05 / "layout.py", lambda n: isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "LAYOUTS" for t in n.targets))
        + parts_of(pi05 / "blocks_run.py", lambda n: isinstance(n, ast.FunctionDef) and n.name == "add_split_options")), ns)
    sys.argv = ["replay_run.py"] + argv
    return ns["parse_args"]()


def runs_of(values, wanted):
    """The lengths of the runs of `wanted` in `values`."""
    out, run = [], 0
    for v in values + [None]:
        if v == wanted:
            run += 1
        elif run:
            out.append(run)
            run = 0
    return out


def lag1(values):
    """The correlation of a sequence with itself one period later (near 0 where the draws are independent)."""
    mean = sum(values) / len(values)
    return sum((a - mean) * (b - mean) for a, b in zip(values, values[1:])) / sum((a - mean) ** 2 for a in values)


def rows_in(out, kind):
    """A stub's rows of one kind: periods, refreshes, incomplete ([] where the file is not written: nothing given up)."""
    path = out / f"{kind}_P{on.PERIODS[0]:g}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def given_up(out):
    return rows_in(out, "incomplete")


def main():
    root = pathlib.Path(tempfile.mkdtemp(prefix="on653-test-"))
    try:
        # ---- the table, the policies ------------------------------------------------------------------------------------------------
        one = online_policy.Policy(on.table(TABLE))
        ok(one.period == one.deadline == 180 and one.margin == 3.0 and one.menu == [1, 2], f"{TABLE}: P = D = 180 ms, δ = 3 ms, the capture menu {one.menu}")
        ok(one.plan == {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"}
           and one.plan_quotas == {2} and len(one.edges) == 1520, f"{TABLE}: the original plan SigLIP+2 | 6 | 6 | 4 at 2/6 over the 1,520 edges")
        ok(set(one.tables) == set(one.allowed) == {"quota", "menu", "fixedq"} and one.policies == ("fixed", "quota", "layers", "full", "fixedq")
           and tuple(LABELS) == ("Full-Q2", "Full") and {on.POLICIES[l][0] for l in LABELS} == {"fixedq", "full"},
           f"{TABLE}: three tables — quota, menu, fixedq — the five policies that run on it {one.policies}; this batch's two {LABELS}")
        ok(set(one.append_rules) == {"R2", "R3"} and all(len(v) == 18 for v in one.append_rules.values())
           and one.append_rules["R2"]["3"][0] == [1, 9.77933333333334] and one.table.get("step") == "6.5",
           "the append rules R2 and R3 as Step 6.2 compiled them; the table is Step 6.5's (unchanged)")
        if (S65 / TABLE).exists():
            ok((S65 / TABLE).read_bytes() == on.table(TABLE).read_bytes(), "the table is Step 6.5's file, byte for byte (all parameters unchanged)")
        if (HERE / "codex" / "schedule.py").exists():      # Codex's frozen copies are beside: the Mac
            import on_tables
            ok(on_tables.build() == one.table, f"{TABLE} is what on_tables.py compiles from the frozen copies")
            checked = on_tables.check(one)
            ok(all(c["feasible"] == c["admitted"] == c["reachable"] for k, c in checked.items() if k != "binned_vs_dispatch")
               and all(c["other_status"] == 0 for c in checked["binned_vs_dispatch"].values()),
                   "the six policies on the tables: every admitted launch feasible with a path remaining; the tables' status = exact dispatch's")
            ok(checked["Full-Q2"]["quotas"] == [2, 8] and checked["Full"]["quotas"] == [1, 2] and checked["Full-Q2"]["forced"] == checked["Full"]["forced"] == 0,
               "Full-Q2 launches quota 2 and the serial side; Full those and the quota-1 side; neither forces an edge")

        # ---- the sequences -------------------------------------------------------------------------------------------------------------
        meta = json.loads(on.table(on.SEQUENCES).read_text())
        ok(set(meta["files"]) == set(SEQUENCES.values()) | {"seq_T1.txt", "seq_T2.txt", "seq_T3.txt"} and meta["length"] == 4096
           and meta["top_ms"] == 20.0 and meta["rule"] == "every period independently uniformly 0–20 ms"
           and meta["rounds"] == {r: {"file": SEQUENCES[r], "seed": s} for r, s in zip(ROUNDS, SEEDS)}
           and meta["original_checked"]["seed"] == ORIGINAL_SEED and meta["original_checked"]["file"] == ORIGINAL
           and meta["original_checked"]["sha256"] == ORIGINAL_SHA,
           f"three sequences' files and three test files, {meta['length']} periods each; the L2 rule and the seeds as the user's table of 2026-12-18 says; "
           f"the rule checked against Step 6.5's {ORIGINAL}")
        ok(len({meta["files"][f]["seed"] for f in SEQUENCES.values()}) == 3, "the three seeds are three different numbers")
        values = {}
        for r, filename in SEQUENCES.items():
            raw = on.table(filename).read_bytes()
            values[r] = on.sequence_values(f"s653-{r}-Full")
            mean = sum(values[r]) / len(values[r])
            quarters = [sum(lo <= x < hi for x in values[r]) / len(values[r]) for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 20.0001))]
            ok(len(values[r]) == 4096 and hashlib.sha256(raw).hexdigest() == meta["files"][filename]["sha256"] == on.sequence_meta(f"s653-{r}-FullQ2")["sha256"]
               == on.sequence_meta(f"s653-{r}-Full")["sha256"],
               f"{filename}: 4096 values; its sha256 is on_sequences.json's, and both of the sequence's windows read it")
            ok(all(0.0 <= v <= 20.0 and abs(v * 1000 - round(v * 1000)) < 1e-6 for v in values[r]), f"{r}: every period a loss from 0 to 20 ms, to a thousandth")
            ok(abs(mean - 10.0) < 0.3 and all(abs(q - 0.25) < 0.04 for q in quarters) and abs(lag1(values[r])) < 0.1,
               f"{r}: uniform — mean {mean:.3f} ms, a quarter in each 5 ms ({', '.join(f'{q:.3f}' for q in quarters)}), one period's lag correlation {lag1(values[r]):+.3f}")
        ok(all(values[a] != values[b] for a, b in (("N1", "N2"), ("N1", "N3"), ("N2", "N3"))), "the three new sequences are not each other's")
        if (S65 / ORIGINAL).exists():
            theirs = [float(l.split("#", 1)[0]) for l in (S65 / ORIGINAL).read_text().splitlines() if l.split("#", 1)[0].strip()]
            ok(hashlib.sha256((S65 / ORIGINAL).read_bytes()).hexdigest() == ORIGINAL_SHA and len(theirs) == 4096
               and all(abs(sum(v > 0 for v in values[r]) / 4096 - sum(v > 0 for v in theirs) / 4096) < 0.01 for r in ROUNDS),
                   "Step 6.5's L2 file is there with its frozen sha256; the new files carry a loss as often as it does")
        if (HERE / "make_sequences.py").exists():
            import make_sequences
            files = {**{SEQUENCES[r]: r for r in ROUNDS}, **{f"seq_T{t}.txt": f"T{t}" for t in (1, 2, 3)}}
            ok(all([float(l.split("#", 1)[0]) for l in on.table(f).read_text().splitlines() if l.split("#", 1)[0].strip()] == make_sequences.make(n)
                    for f, n in files.items()), "every sequence file is what make_sequences.py gives for its sequence or test")
            if (S65 / ORIGINAL).exists():
                ok(make_sequences.uniform(ORIGINAL_SEED) == theirs, "make_sequences.py's rule, on Step 6.5's seed, gives that batch's L2 file value for value")
        t1, t2, t3 = (on.sequence_values(n) for n in (TESTS["T1"], TESTS["T2"], TESTS["T3"]))
        ok(all(v == (30.0 if 9 <= i <= 22 else 0.0) for i, v in enumerate(t1)) and all(v == (12.0 if i == 9 else 30.0 if 10 <= i <= 23 else 0.0) for i, v in enumerate(t2))
           and all(v == (20.0 if 8 <= i <= 22 else 0.0) for i, v in enumerate(t3)), "the test sequences are as this batch defines them")
        frozen = {}
        if (HERE / "on_frozen.sha256").exists():
            for line in (HERE / "on_frozen.sha256").read_text().splitlines():
                want, name_ = line.split()
                ok(hashlib.sha256((HERE / name_).read_bytes()).hexdigest() == want, f"{name_} sha256 {want[:16]}")
                frozen[name_] = want
            ok(set(frozen) == FROZEN, "the frozen files are the table, the window list, the sequences with their record, and the expectations")

        # ---- the windows and what the sequences give on the frozen times -------------------------------------------------------------
        windows, board = on.windows(), on.formal()
        ok(len(board) == 6 and [w["window"] for w in board] == NAMES and all(w["group"] == on.FORMAL for w in board)
           and [int(w["order"]) for w in board] == list(range(1, 7)), "the batch: the six windows of the frozen order")
        ok([(w["round"], on.label(w["window"])) for w in board] == list(ORDER),
           "sequence by sequence the two policies alternate, the pair's order mirrored from one sequence to the next")
        ok(all(int(w["refreshes"]) == on.REFRESHES == 250 and int(w["lead_in"]) == on.LEAD_IN == 8 and w["loss_ms"] == "0" and w["tick_loss"] == ""
               and w["release"] == "after" and float(w["overhead"]) == 1.0 and w["sequence"] == SEQUENCES[w["round"]] and w["table"] == TABLE
               and w["env"] == "L2" and float(w["budget_ms"]) == 180.0 and (int(w["expert_lo"]), int(w["expert_hi"])) == on.EXPERT_GATE for w in board),
           "every window: 250 refreshes, lead-in 8, P = 180 ms, no first-period or named-period loss, release after, h = 1 ms, its sequence's file, the Expert gate 150-160 ms")
        ok(all((w["policy"], w["append"]) == on.POLICIES[on.label(w["window"])] for w in board), "every window runs its label's policy and append (the append off: none)")
        ok(all(on.quotas(w["window"]) == [1, 2] for w in windows), "every window captures the graphs of quotas 1 and 2 (8 is the serial side)")
        tests = on.windows(on.TEST)
        ok([w["window"] for w in tests] == list(TESTS.values()) and [(w["policy"], w["append"]) for w in tests] == [("full", "none"), ("full", "R2"), ("full", "none")]
           and [w["sequence"] for w in tests] == ["seq_T1.txt", "seq_T2.txt", "seq_T3.txt"] and [w["round"] for w in tests] == ["T1", "T2", "T3"]
           and [w["env"] for w in tests] == ["test"] * 3,
           "the three test windows: Full over T1, Full with the append R2 over T2, Full over T3 — never on the board")
        expect = {}
        for w in windows:
            e = expect[w["window"]] = on.expect(w["window"])
            ok(e["refreshes_started"] == 250 and f"{e['k_median']:.1f}" == w["k_median"] and f"{e['within_four_rate']:.1f}" == w["within_four"]
               and f"{e['within_five_rate']:.1f}" == w["within_five"] and f"{e['within_five_of_started']:.1f}" == w["within_five_started"]
               and f"{e['first_tick']['expert_rate']:.1f}" == w["first_expert_late"] and f"{e['periods']['expert_rate']:.1f}" == w["expert_late"]
               and f"{e['periods']['joint_rate']:.1f}" == w["joint_late"] and str(sum(e["pauses"].values())) == w["pauses"]
               and str(e["appended_layers"]) == w["appended_layers"] and f"{e['completion_rate']:.1f}" == w["completed"]
               and str(e["refreshes_started"] - e["refreshes_completed"]) == w["unfinished"]
               and "+".join(str(x) for x in e["unfinished_layers"]) == w["unfinished_layers"]
               and f"{e['kv_ready_ms']['median']:.2f}" == w["kv_p50"] and f"{e['t_action_ms']['median']:.2f}" == w["action_p50"]
               and f"{e['t_action_ms']['mean']:.2f}" == w["action_mean"] and f"{e['t_action_ms']['p95']:.2f}" == w["action_p95"]
               and str(e["in_180s_completed"]) == w["in_180s_completed"] and str(e["in_180s_ontime_five"]) == w["in_180s_ontime_five"]
               and str(e["longest_pause_run"]) == w["longest_pause_run"]
               and f"{e['kv_gap_ms']['median']:.2f}" == w["kv_gap_median"] and f"{e['kv_gap_ms']['max']:.2f}" == w["kv_gap_max"]
               and f"{e['window_span_s']:.2f}" == w["span_s"] and f"{e['effective_per_s']:.3f}" == w["effective_per_s"]
               and e["within_by_limit"]["4"] == e["within_four_rate"] and e["within_by_limit"]["5"] == e["within_five_rate"]
               and e["within_started_by_limit"]["5"] == e["within_five_of_started"] and e["unfinished_layers_total"] == sum(e["unfinished_layers"])
               and len(e["unfinished_where"]) == len(e["unfinished_layers"]) and e["in_180s_ontime_five"] <= e["in_180s_completed"] <= e["refreshes_completed"]
               and e["kv_gap_span"]["ms"] == e["kv_gap_ms"]["max"] and e["kv_gap_span"]["refreshes_between"] <= len(e["unfinished_where"]),
               f"{w['window']}: the window list's expectation is on.expect's (k median {e['k_median']:g}, on time within five {e['within_five_rate']:.1f} %, "
               f"KV ready {e['kv_ready_ms']['median']:.2f}, first action {e['t_action_ms']['median']:.2f}, {len(e['unfinished_where'])} given up)")
        by = {(w["round"], on.label(w["window"])): w for w in board}
        cell = lambda r, l: expect[by[(r, l)]["window"]]   # noqa: E731
        for r in ROUNDS:
            a, b = cell(r, "Full"), cell(r, "Full-Q2")
            dmed = a["t_action_ms"]["median"] - b["t_action_ms"]["median"]
            ok(a["within_five_rate"] > b["within_five_rate"] and a["within_five_of_started"] > b["within_five_of_started"]
               and a["kv_ready_ms"]["median"] < b["kv_ready_ms"]["median"] and a["t_action_ms"]["mean"] < b["t_action_ms"]["mean"]
               and a["t_action_ms"]["p99"] > b["t_action_ms"]["p99"]
               and ((b["k_median"] - a["k_median"] == 1 and -on.PERIODS[0] <= dmed <= -90.0) or (a["k_median"] == b["k_median"] and abs(dmed) < 5.0))
               and a["in_180s_completed"] >= b["in_180s_completed"] and a["in_180s_ontime_five"] > b["in_180s_ontime_five"]
               and a["effective_per_s"] > b["effective_per_s"] and a["kv_gap_ms"]["max"] < b["kv_gap_ms"]["max"]
               and a["periods"]["joint_rate"] == b["periods"]["joint_rate"] == 0 and a["periods"]["expert_rate"] == b["periods"]["expert_rate"] == 0,
               f"{r} on the frozen times: Full above Full-Q2 by {a['within_five_rate'] - b['within_five_rate']:.1f} points on time within five "
               f"({a['within_five_of_started'] - b['within_five_of_started']:+.1f} of the started), KV ready {a['kv_ready_ms']['median'] - b['kv_ready_ms']['median']:+.2f} ms, "
               f"first action {dmed:+.2f} ms by the median (k medians {a['k_median']:g} against {b['k_median']:g}), {a['t_action_ms']['mean'] - b['t_action_ms']['mean']:+.2f} by the mean, "
               f"p99 {a['t_action_ms']['p99'] - b['t_action_ms']['p99']:+.2f}; the first 180 s {a['in_180s_ontime_five']} against {b['in_180s_ontime_five']} on time; "
               f"{a['effective_per_s'] - b['effective_per_s']:+.3f} /s; the longest KV interval {a['kv_gap_ms']['max'] - b['kv_gap_ms']['max']:+.2f} ms; neither overruns")
            ok(abs(a["within_five_of_started"] * a["refreshes_started"] - a["within_five_rate"] * a["refreshes_completed"]) < 1e-9
               and abs(b["within_five_of_started"] * b["refreshes_started"] - b["within_five_rate"] * b["refreshes_completed"]) < 1e-9
               and (a["within_five_rate"] != a["within_five_of_started"]) == (len(a["unfinished_where"]) > 0)
               and (b["within_five_rate"] != b["within_five_of_started"]) == (len(b["unfinished_where"]) > 0) and len(a["unfinished_where"]) + len(b["unfinished_where"]) > 0
               and a["layers_total"] == 18 * a["refreshes_completed"] + a["unfinished_layers_total"],
               f"{r}: the two calibres part exactly where the sequence gives a refresh up (Full {len(a['unfinished_where'])}, Full-Q2 {len(b['unfinished_where'])}); the layers conserved")
        # an interval between two publishes lasts the next published refresh's periods plus those of any refresh given up in between: one longer
        # than 14 periods holds a refresh given up, or a refresh that ran its full 15 — two sources, counted apart; no direction is claimed for the total
        long_of = lambda l, key: [cell(r, l)[key] for r in ROUNDS]   # noqa: E731
        ok(all(y <= x for l in LABELS for x, y in zip(long_of(l, "kv_gap_over_patience"), long_of(l, "kv_gap_over_patience_given_up")))
           and all(max(long_of(l, "kv_gap_over_patience")) > 0 for l in LABELS),
           f"KV intervals over 14 periods on the frozen times (in brackets those with a refresh given up inside): Full-Q2 "
           + " / ".join(f"{x} ({y})" for x, y in zip(long_of("Full-Q2", "kv_gap_over_patience"), long_of("Full-Q2", "kv_gap_over_patience_given_up")))
           + "; Full " + " / ".join(f"{x} ({y})" for x, y in zip(long_of("Full", "kv_gap_over_patience"), long_of("Full", "kv_gap_over_patience_given_up")))
           + " — the total is not lower for Full in every sequence, the longest interval is")
        ok(len({(cell(r, "Full")["within_five_rate"], cell(r, "Full-Q2")["within_five_rate"]) for r in ROUNDS}) == 3
           and all(cell(r, "Full")["k"] != cell(q, "Full")["k"] for r, q in (("N1", "N2"), ("N2", "N3"), ("N1", "N3"))),
           "the three sequences give three different frozen-time figures — three new sequences, not three copies")
        ok(all(expect[n]["refreshes_started"] - expect[n]["refreshes_completed"] == 1 for n in TESTS.values())
           and expect[TESTS["T2"]]["appended_layers"] == 1 and expect[TESTS["T1"]]["appended_layers"] == expect[TESTS["T3"]]["appended_layers"] == 0
           and [expect[TESTS[t]]["unfinished_layers_total"] for t in ("T1", "T2", "T3")] == [2, 5, 0]
           and [expect[TESTS[t]]["longest_pause_run"] for t in ("T1", "T2", "T3")] == [14, 14, 15],
           "on the frozen times each test sequence gives one refresh up in its first counted refresh (T2 after one appended layer), with 2 / 5 / 0 layers in it")
        if (HERE / "on_expectations.txt").exists():     # the smoke stage as the frozen expectations name it
            text = (HERE / "on_expectations.txt").read_text()
            ok(all(window in text for window in on.SMOKES) and set(on.SMOKES) <= {w["window"] for w in board} and all(r in text for r in ROUNDS),
                   "the smoke stage's windows are those of the frozen expectations, and are windows of this batch")
            ok(all(s in text for s in ("问题 1", "问题 2", "问题 3")) and text.index("问题 1") < text.index("问题 2") < text.index("问题 3"),
                   "the frozen expectations carry the reading of the user's three questions, written before the run")
        ok(sorted({on.window(n)["round"] for n in on.SMOKES}) == list(ROUNDS) and len(on.SMOKES) == 4
           and sorted(on.label(n) for n in on.SMOKES) == ["Full", "Full", "Full-Q2", "Full-Q2"],
           "the smoke stage: four smokes, each new sequence at least once, each policy twice")
        if (HERE / "make_windows.py").exists():
            import make_windows
            with open(HERE / "on_windows_frozen.csv") as f:
                listed = list(csv.DictReader(f))
            base_columns = make_windows.COLUMNS[:len(make_windows.windows()[0])]
            ok([{k: str(v) for k, v in r.items()} for r in make_windows.windows()] == [{k: l[k] for k in base_columns} for l in listed]
               and set(listed[0]) == set(make_windows.COLUMNS)
               and {"action_mean", "action_p95", "in_180s_completed", "in_180s_ontime_five", "longest_pause_run", "unfinished_layers"} <= set(listed[0]),
               "on_windows_frozen.csv: its columns are make_windows', and its first nineteen are what make_windows writes; the user's statistics are columns")

        # ---- the options, and replay_run.py's own reading of them -----------------------------------------------------------------
        for w in windows:
            text = " ".join(on.arguments(w["window"]))
            for piece in ("--layout contract", "--num-steps 10", "--steps 10", f"--block-layers {','.join(['1'] * 18)}", "--period-ms 180",
                          "--lifecycle --versions 2", "--co-run online", f"--online-table {on.table(TABLE)}",
                          f"--policy {w['policy']}", "--first-tick-loss 0", "--online-quotas 1,2", "--refresh-release after",
                          f"--append {w['append']}", "--append-overhead 1.0", f"--loss-sequence {on.table(w['sequence'])}", "--expect-clocks 2201600,1300500000,3199000000"):
                ok(piece in text, f"the options of {w['window']} carry {piece!r}")
            ok(text.count("--block-layers") == 1 and text.count(" --append ") == 1 and text.count("--loss-sequence") == 1 and "--tick-loss" not in text,
               f"{w['window']}: the split, the append and the sequence are named once; no --tick-loss")
            args = parse_args_of(["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments(w["window"]))
            ok(args.co_run == "online" and args.policy == w["policy"] and args.first_tick_loss == 0.0 and args.online_quotas == [1, 2]
               and args.release_every is None and args.refresh_release == "after" and args.append == w["append"] and args.tick_losses == {}
               and args.lifecycle and args.block_layers == ",".join(["1"] * 18) and args.period_ms == [180.0]
               and str(args.online_table) == str(on.table(TABLE)) and args.expect_clocks
               and args.loss_sequence["sha256"] == on.sequence_meta(w["window"])["sha256"] and len(args.loss_sequence["values"]) == 4096
               and args.loss_sequence["values"] == on.sequence_values(w["window"]),
               f"{w['window']}: replay_run.py reads the options as this batch means them (the sequence {args.loss_sequence['name']})")
        n1, n1full = "s653-N1-FullQ2", "s653-N1-Full"
        ok("--expect-clocks" not in " ".join(on.arguments(n1full, locked=False)), "an unlocked smoke carries no --expect-clocks")
        base = ["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments(n1full, locked=False)
        TAKES = ("--online-table", "--co-run", "--first-tick-loss", "--tick-loss", "--loss-sequence", "--online-quotas", "--refresh-release",
                 "--append", "--append-overhead", "--period-ms", "--policy")
        seq_path = str(on.table("seq_N1.txt"))
        bad_file = root / "bad.txt"
        cases = [(["--online-table"], [], "online without a table"),
                 (["--online-table", "--co-run", "--first-tick-loss", "--tick-loss", "--loss-sequence", "--append", "--policy", "--online-quotas", "--refresh-release", "--append-overhead"],
                  ["--co-run", "fixed", "--loss-sequence", seq_path], "a loss sequence outside the online mode"),
                 (["--first-tick-loss"], ["--first-tick-loss", "2"], "a first-period's loss beside the sequence"),
                 (["--tick-loss"], ["--tick-loss", "2:20"], "a named period's loss beside the sequence"),
                 (["--first-tick-loss"], ["--first-tick-loss", "-1"], "a negative first loss"),
                 (["--loss-sequence"], ["--loss-sequence", str(root / "nowhere.txt")], "a sequence file that is not there"),
                 (["--online-quotas"], ["--online-quotas", "2,8"], "a quota of 8 TPCs for the VLM"),
                 (["--online-quotas"], ["--online-quotas", "4"], "a quota over the half of the board"),
                 (["--refresh-release"], ["--refresh-release", "every:0"], "an arrival every 0 periods"),
                 (["--append"], ["--append", "R1"], "the append R1 (not implemented)"),
                 (["--append-overhead"], ["--append-overhead", "-1"], "a negative append overhead"),
                 (["--period-ms"], ["--period-ms", "180", "200"], "two budgets in one online run"),
                 ([], ["--plan", "2,2,6,6,2"], "a plan beside the policy"),
                 ([], ["--select-plan", "p.csv"], "a select plan beside the policy"),
                 ([], ["--policy", "dynq"], "a policy whose table this file does not carry")]
        for text, what in (("# L2\n12.5\n0\n", "a number without a unit is a number of ms"), ("", "an empty sequence file"),
                           ("20\n-1\n", "a negative loss in the sequence"), ("20\nabc\n", "a line that is not a number"),
                           ("20\ninf\n", "an infinite loss"), ("20\nnan\n", "a loss that is not a number (nan)")):
            if text.startswith("# L2"):
                bad_file.write_text(text)
                ok(parse_args_of(["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x", "--co-run", "online", "--lifecycle",
                                  "--online-table", str(on.table(TABLE)), "--loss-sequence", str(bad_file)]).loss_sequence["values"] == [12.5, 0.0],
                   "a sequence file with a comment line and blank lines: read as its numbers, a thousandth kept")
                continue
            bad_file.write_text(text)
            cases.append((["--loss-sequence"], ["--loss-sequence", str(bad_file)], what))
        for gone, added, what in cases:
            argv = list(base)
            for option in gone:        # an option's value goes with it
                if option in argv:
                    at = argv.index(option)
                    del argv[at:at + (2 if option in TAKES else 1)]
            with contextlib.redirect_stderr(io.StringIO()):      # argparse's usage text is not this test's output
                try:
                    parse_args_of(argv + added)
                    ok(False, f"{what}: accepted")
                except SystemExit:
                    ok(True, f"{what}: refused")
        fixed_base = ["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + [("fixed" if a == "fixedq" else a) for a in on.arguments(n1, locked=False)]     # Full-Q2's options under the fixed policy
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                parse_args_of(fixed_base + ["--append", "R2"])      # beside the window's own --append none: the last one wins
                ok(False, "the append with the fixed policy: accepted")
            except SystemExit as why:
                ok("takes --policy" in str(why), f"the append with a policy that cannot leave the plan's prefixes: refused ({str(why)[:60]})")
        every = [("every:4" if i and base[i - 1] == "--refresh-release" else a) for i, a in enumerate(base)]
        ok(parse_args_of(every).release_every == 4, "--refresh-release every:4 is read as 4")
        untimed = [a for a in base if a != "--expect-clocks" and (a == base[0] or base[base.index(a) - 1] != "--expect-clocks")]
        ok(parse_args_of(untimed).expect_clocks is None, "without --expect-clocks the run does not expect the locked clocks")

        # ---- the check on stub windows ---------------------------------------------------------------------------------------------
        sides_allowed = {"Full-Q2": {"co-run 2/6", "serial 8/8"}, "Full": {"co-run 1/7", "co-run 2/6", "serial 8/8"}}

        def stub(out, name, refreshes, **more):
            fx.write(out, name, refreshes, **more)
            return on.check(out, name)

        given = {}
        for w in board:
            out = root / w["window"]
            rows, failed, figures = stub(out, w["window"], 6)
            ref, inc = rows_in(out, "refreshes"), given_up(out)
            given[w["window"]] = len(inc)
            ok(not failed, f"{out.name}: a clean stub window passes (failed: {failed_names(rows, failed)})")
            ok(len(rows) == 36 and [r[1] for r in rows[20:32]] == list(on.OWN) and [r[1] for r in rows[32:]] == list(on.SHOWN)
               and all(not r[5] for r in rows[32:]), "m3's 20 rows, then this step's 12 judged and 4 shown")
            ok(figures["refreshes_started"] == 6 and figures["refreshes_completed"] == len(ref) and figures["unfinished"] == len(inc) and len(ref) + len(inc) == 6
               and figures["periods_run"] == 8 + sum(int(r["k"]) for r in ref + inc)
               and figures["layers_total"] == 18 * len(ref) + sum(int(r["layers"]) for r in inc),
               f"{out.name}: six refreshes started, {len(ref)} completed, {len(inc)} given up; every period of the replay carried the sequence ({figures['periods_run']})")
            ok(set(figures["quotas_run"]) <= sides_allowed[on.label(w["window"])], f"{out.name}: the sides the periods ran {sorted(figures['quotas_run'])} are its policy's")
            ok(abs(figures["within_five_of_started"] * 6 - figures["within_five_rate"] * len(ref)) < 1e-9 and figures["kv_gap_ms"]["n"] == len(ref) - 1
               and figures["window_span_s"] > 0 and abs(figures["effective_per_s"] * figures["window_span_s"] - len(ref)) < 1e-6
               and 0 <= figures["ontime_per_s"] <= figures["effective_per_s"] and figures["unfinished_layers_total"] == sum(int(r["layers"]) for r in inc)
               and [u["refresh"] for u in figures["unfinished_where"]] == [int(r["refresh"]) for r in inc]
               and all(u["pauses"] == sum(1 for x in rows_in(out, "periods") if x["refresh"] == str(u["refresh"]) and x["pause"] == "1") for u in figures["unfinished_where"]),
               f"{out.name}: the two calibres count the same on-time refreshes over {len(ref)} completed and 6 started ({figures['within_five_rate']:.1f} % and {figures['within_five_of_started']:.1f} %); "
               f"{len(ref) - 1} KV intervals; {len(ref)} refreshes over {figures['window_span_s']:.1f} s; each given-up refresh's pauses as its period rows count them")
            # the longest KV interval and what it spans, counted here once more from the stub's own rows
            pubs = sorted((int(r["release_period"]) * on.PERIODS[0] + float(r["t_publish_ms"]), int(r["release_period"]), int(r["refresh"])) for r in ref)
            gaps_ = [y[0] - x[0] for x, y in zip(pubs, pubs[1:])]
            at = max(range(len(gaps_)), key=lambda i: gaps_[i]) if gaps_ else None
            span = {"from": pubs[at][1], "to": pubs[at + 1][1], "ms": gaps_[at],
                    "refreshes_between": sum(1 for r in inc if pubs[at][2] < int(r["refresh"]) < pubs[at + 1][2])} if at is not None else None
            said = (f"{span['ms']:.0f} ms between the refreshes released at periods {span['from']} and {span['to']}, {span['refreshes_between']} given up inside"
                    if span else "none (a single publish)")
            ok(figures["in_180s_completed"] == len(ref) and figures["longest_pause_run"] == max(figures["pause_runs"], default=0)
               and sum(int(k) * n for k, n in figures["pause_runs"].items()) == sum(int(r["pause"]) for r in rows_in(out, "periods"))
               and list(figures["within_by_limit"]) == list(figures["within_started_by_limit"]) == ["4", "5", "6", "7", "8"]
               and all(figures["within_by_limit"][x] <= figures["within_by_limit"][y] and figures["within_started_by_limit"][x] <= figures["within_started_by_limit"][y]
                       for x, y in (("4", "5"), ("5", "6"), ("6", "7"), ("7", "8")))
               and figures["within_by_limit"]["5"] == figures["within_five_rate"] and figures["within_started_by_limit"]["5"] == figures["within_five_of_started"]
               and figures["kv_gap_span"] == span and figures["kv_gap_ms"]["max"] == (max(gaps_) if gaps_ else None)
               and figures["kv_gap_over_patience"] == sum(1 for g in gaps_ if g > on.PATIENCE * on.PERIODS[0])
               and figures["kv_gap_over_patience_given_up"] == sum(1 for g, x, y in zip(gaps_, pubs, pubs[1:]) if g > on.PATIENCE * on.PERIODS[0] and y[2] - x[2] > 1),
               f"{out.name}: the statistics of this step against the stub's own rows — every refresh published inside the first {on.WINDOW_S:g} s; the runs of pauses {figures['pause_runs']} "
               f"count the periods paused; on time at every limit {figures['within_by_limit']}, monotone, the fifth the five-period rate; the longest KV interval {said}")
        ok(any(given.values()), f"L2 is where refreshes are given up: the stubs gave up {sum(given.values())} among their first six refreshes ({given})")
        ok(not given[n1] and not given[n1full], "N1's two windows give nothing up in a six-refresh stub: the windows for the fixture's refusals")
        rows, failed, _ = on.check(root / n1full, n1full, untimed=True)
        ok(not failed, "the same window read as untimed passes as well")
        ok("首个动作 均值" in rows[-1][2] and "前 180 s 完成的刷新" in rows[-1][3] and "最长连续暂停" in rows[-1][3] and "配额的周期" in rows[-1][3]
           and f"KV 间隔超过 {on.PATIENCE} 拍的" in rows[-1][3],
           "the check's last row shows the statistics the user asked for, measured and expected (row 36)")

        # the first 180 s, at its boundary: a refresh counts by its publish instant on the release clock
        out = root / "first-180s"
        fx.write(out, "s653-N3-Full", 12)       # twelve refreshes, none given up, some of them on time within five
        ref, inc = rows_in(out, "refreshes"), given_up(out)
        whole = on.figures_of(rows_in(out, "periods"), ref, inc)
        ok(not inc and len(ref) == 12 and whole["in_180s_completed"] == 12 and whole["in_180s_ontime_five"] >= 2,
           f"twelve refreshes of a stub window all publish inside the first 180 s, {whole['in_180s_ontime_five']} of them on time within five")
        cut = len(ref) // 2
        late = [dict(r, t_publish_ms=str(float(r["t_publish_ms"]) + on.WINDOW_S * 1000.0)) if i >= cut else dict(r) for i, r in enumerate(ref)]
        clean = {r["refresh"]: all(x["on_time"] == "True" and x["expert_on_time"] == "True" for x in rows_in(out, "periods") if x["refresh"] == r["refresh"]) for r in ref}
        half = on.figures_of(rows_in(out, "periods"), late, inc)
        want = sum(1 for r in ref[:cut] if int(r["k"]) <= 5 and clean[r["refresh"]])
        ok(half["in_180s_completed"] == cut and half["in_180s_ontime_five"] == want and want >= 1
           and half["kv_gap_ms"]["n"] == whole["kv_gap_ms"]["n"] and half["k"] == whole["k"] and half["t_action_ms"] == whole["t_action_ms"]
           and half["within_five_rate"] == whole["within_five_rate"],
           f"the later six published after 180 s: {cut} counted, {half['in_180s_ontime_five']} of them on time within five (the rows say {want}); the intervals, the k's and the actions unmoved")
        one_row = lambda rel, t: {"k": "4", "release_period": str(rel), "t_publish_ms": str(t), "refresh": "0", "t_consume_ms": "", "t_action_ms": "",   # noqa: E731
                                  "first_action_period": "", "first_action_expert_response_ms": "", "seq_loss_ms": "", "pauses": "0", "status": "ok"}
        ok(on.figures_of([], [one_row(0, on.WINDOW_S * 1000.0), one_row(1001, 0.0)], [])["in_180s_completed"] == 1
           and on.figures_of([], [one_row(0, on.WINDOW_S * 1000.0 + 0.01), one_row(1001, 0.0)], [])["in_180s_completed"] == 0,
           "a refresh published at exactly 180 000 ms counts; one 0.01 ms later does not")
        bare = on.figures_of([], [one_row(0, 1.0)], [dict(one_row(0, 1.0), layers="0", k="15", status="stuck")])
        ok(bare["unfinished_layers_total"] == 0 and bare["unfinished_where"] == [{"refresh": 0, "release_period": 0, "layers": 0, "pauses": 0, "k": 15, "status": "stuck"}]
           and bare["kv_gap_span"] is None and bare["kv_gap_ms"] is None and bare["longest_pause_run"] == 0,
           "a given-up refresh that advanced nothing carries 0 layers; with one publish there is no interval to span")

        # Step 6.5.1's: the row of every refresh's work where a refresh is given up
        print("the check's row of every refresh's work on stubs in which the first counted refresh is given up (Step 6.5's frozen row held the total as 18 × the completed refreshes):")
        for test, name, layers, appended, pauses in (("T1", TESTS["T1"], 2, 0, 14), ("T2", TESTS["T2"], 5, 1, 13), ("T3", TESTS["T3"], 0, 0, 15)):
            out = root / name
            rows, failed, figures = stub(out, name, 3)
            unfinished, refresh = given_up(out), rows_in(out, "refreshes")
            periods_ = [r for r in rows_in(out, "periods") if r["refresh"] != ""]
            summary = list(json.load(open(out / "summary_replay.json"))["runs"].values())[0]
            mine = {r["refresh"]: 0 for r in periods_}
            for r in periods_:
                mine[r["refresh"]] += int(r["layers"])
            total = sum(mine.values())
            old_clause = summary["layers_completed"] == 18 * len(refresh)
            ok(not failed, f"{name} ({test}): a stub in which the first counted refresh is given up passes the whole check (failed: {failed_names(rows, failed)})")
            ok(len(unfinished) == 1 and unfinished[0]["status"] == "stuck" and int(unfinished[0]["k"]) == 15 and int(unfinished[0]["layers"]) == layers
               and unfinished[0]["refresh"] == "0" and len(refresh) == 2 and all(int(r["status"] != "stuck") for r in refresh),
               f"{name}: the loop gives the first counted refresh up as stuck after 15 periods with {layers} of 18 layers; the two after it complete")
            ok(mine["0"] == layers and all(mine[r["refresh"]] == 18 for r in refresh) and summary["layers_completed"] == total == 18 * 2 + layers
               and figures["refreshes_started"] == 3 and figures["refreshes_completed"] == 2 and figures["incomplete"] == {"stuck": 1},
               f"{name}: each refresh's period rows sum to its row's layers; L_total {total} = 18 × 2 + {layers}; the summary says {summary['layers_completed']}")
            ok(old_clause == (layers == 0), f"{name}: Step 6.5's clause (18 × completed) {'holds' if old_clause else 'does not hold'} here — it would have refused {'no such window' if layers == 0 else 'exactly such a window'}")
            ok(figures["appended_layers"] == appended and sum(len(r["appended"].split("+")) for r in periods_ if r["refresh"] == "0" and r["appended"]) == appended,
               f"{name}: {appended} layer(s) appended inside the given-up refresh, inside its {layers} layers")
            ok(figures["within_five_rate"] == 100.0 and abs(figures["within_five_of_started"] - 200.0 / 3) < 1e-9
               and abs(figures["completion_rate"] - 200.0 / 3) < 1e-9 and figures["kv_gap_ms"]["n"] == 1,
               f"{name}: the two calibres part here — on time within five {figures['within_five_rate']:.1f} % of the completed, {figures['within_five_of_started']:.1f} % of the started; one KV interval between two publishes")
            ok(figures["unfinished_layers_total"] == layers and figures["unfinished_where"] == [{"refresh": 0, "release_period": 0, "layers": layers, "pauses": pauses, "k": 15, "status": "stuck"}]
               and figures["longest_pause_run"] == (15 if test == "T3" else 14) and figures["pause_runs"] == {(15 if test == "T3" else 14): 1}
               and abs(figures["kv_gap_ms"]["max"] - 720.0) < 5.0 and figures["kv_gap_span"]["refreshes_between"] == 0 and figures["kv_gap_over_patience"] == 0
               and figures["kv_gap_span"]["to"] - figures["kv_gap_span"]["from"] == (5 if test == "T2" else 4)
               and figures["in_180s_completed"] == 2 and figures["in_180s_ontime_five"] == 2,
               f"{name}: the given-up refresh as the figures carry it — {layers} layers, {pauses} pauses of its own; the longest run of pauses "
               f"{figures['longest_pause_run']} periods ({'its own' if test != 'T2' else 'its own 13 and the first period of the refresh after it'}); "
               f"the only KV interval {figures['kv_gap_ms']['max']:.0f} ms, 14 periods at most; both refreshes inside the first 180 s")
            given[test] = (total, layers)
        ok(given["T1"] == (38, 2) and given["T2"] == (41, 5) and given["T3"] == (36, 0), f"the three totals: {given}")

        # every fault, caught by its row
        print("the faults, each refused by its row:")
        faults = (("decision", "查: 每拍按策略执行", (n1, n1full)),
                  ("decision_ms", "查: 决策开销", (n1full,)),
                  ("witness", "查: 分区的见证", (n1,)),
                  ("work", "每次刷新的工作量", (n1, TESTS["T1"])),
                  ("k", "每次刷新的工作量", (n1full, TESTS["T1"])),
                  ("reader", "查: 读者与新 KV 的首次使用", (n1,)),
                  ("xt", "查: 读者与新 KV 的首次使用", (n1,)),
                  ("tail", "查: Expert 任务的尾", (n1,)),
                  ("table", "执行方式", (n1,)),
                  ("policy", "执行方式", (n1full,)),
                  ("lead", "预热段（lead-in）", (n1,)),
                  ("quota", "查: 每拍按策略执行", (n1full,)),
                  ("seq_value", "查: 扰动序列", (n1, n1full)),
                  ("seq_missing", "查: 扰动序列", (n1,)),
                  ("seq_index", "查: 扰动序列", (n1, n1full)),
                  ("seq_wait", "查: 扰动序列", (n1,)),
                  ("seq_d", "查: 扰动序列", (n1,)),
                  ("seq_load", "查: 扰动序列", (n1,)),
                  ("seq_sha", "执行方式", (n1,)),
                  ("seq_name", "执行方式", (n1,)),
                  ("append_rule", "查: 追加的层", (TESTS["T2"],)),
                  ("append_unasked", "查: 追加的层", (TESTS["T2"],)),
                  # Step 6.5.1's: the layers
                  ("unfinished_layers", "每次刷新的工作量", (TESTS["T1"], TESTS["T2"], TESTS["T3"])),
                  ("unfinished_full", "每次刷新的工作量", (TESTS["T1"],)),
                  ("unfinished_appended", "每次刷新的工作量", (TESTS["T2"],)),
                  ("discarded", "每次刷新的工作量", (TESTS["T1"],)),
                  ("period_layers", "每次刷新的工作量", (TESTS["T1"], n1full)),
                  ("layers_summary", "每次刷新的工作量", (TESTS["T1"], n1full)))
        ok(set(f for f, _w, _n in faults) == set(fx.FAULTS), "every fault the fixture knows is tried")
        for fault, want, names in faults:
            for name in names:
                out = root / f"fault-{fault}"
                rows, failed, _ = stub(out, name, 12 if fault == "tail" else 3, fault=fault)     # the tail: a kind needs its tenths
                got = failed_names(rows, failed)
                ok(want in got, f"{fault} on {name}: {want} fails (failed: {got})")
        rows, failed, _ = on.check(root / "fault-xt", n1)
        ok("KV" in failed_names(rows, failed), "a reader's x_t mismatch fails m3's KV row too")
        # the faults of a given-up refresh on a window that gives none up (N1's two give none up in a stub of three or six refreshes): the fixture refuses — it does not invent a row
        for fault, name in (("unfinished_layers", n1), ("unfinished_full", n1full), ("unfinished_appended", n1), ("unfinished_appended", TESTS["T1"])):
            try:
                fx.write(root / f"no-{fault}", name, 3, fault=fault)
                ok(False, f"the fault {fault} on {name} (nothing given up there): the fixture wrote a stub")
            except SystemExit as why:
                ok("gives none up" in str(why) or "appended none" in str(why), f"the fault {fault} on {name}: the fixture refuses it ({str(why)[:70]})")

        # the gates at their edges
        def over_loss(delta):
            out = root / "gate-loss"
            fx.write(out, n1, 4)
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            hit = [r for r in rows_ if float(r["seq_ms"]) > 0]
            ok(bool(hit), "the gate's stub carries periods at a loss")
            for r in hit:
                r["loss_ms"] = str(float(r["seq_ms"]) + delta)
            hit = []
            fx.write_csv(path, rows_)
            return "查: 扰动序列" in failed_names(*on.check(out, n1)[:2])

        ok(not over_loss(1.9), "a waited loss 1.9 ms over its value: inside value..value+2")
        ok(over_loss(2.1), "2.1 ms over: outside")

        def slow(share, ms):
            out = root / "gate-decision"
            fx.write(out, n1, 30)             # about 250 periods: one in 200 is under the p99, one in 50 over it
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            for r in rows_[::int(round(1 / share))]:
                r["decision_ms"] = str(ms)
            fx.write_csv(path, rows_)
            return "查: 决策开销" in failed_names(*on.check(out, n1)[:2])

        ok(not slow(0.005, 3.0), "one period in 200 decided in 3 ms: the p99 stays inside 0.5 ms")
        ok(slow(0.02, 3.0), "one period in 50 decided in 3 ms: the p99 is outside")

        def tail(ms):
            out = root / "gate-tail"
            fx.write(out, n1, 40)             # about 300 periods, more than twenty kinds of period: the most frequent one stands for the gate
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            mine = {}
            for r in rows_:                    # a kind is its sub-blocks and its quota (the gate's own key); a pause is no kind
                if r["refresh"] != "" and r["blocks"]:
                    mine.setdefault((r["blocks"], r["execution"], r["vlm_tpcs"]), []).append(r)
            members = max(mine.values(), key=len)
            ok(len(members) >= 12, f"the gate's stub: its most frequent kind of period has {len(members)} members")
            for r in members[::3]:            # a third of the kind: the kind's median stays, its p99 rises
                r["expert_ms"] = str(float(r["expert_ms"]) + ms)
            fx.write_csv(path, rows_)
            return "查: Expert 任务的尾" in failed_names(*on.check(out, n1)[:2])

        ok(not tail(14.0), "a third of a kind's Expert jobs 14 ms over the median: inside the 15 ms")
        ok(tail(16.0), "16 ms over: outside")

        # ---- the commands the driver calls, through on.py's main() -------------------------------------------------------------------
        def run_on(*argv):
            old_argv, out = sys.argv, io.StringIO()
            sys.argv = ["on.py", *argv]
            try:
                with contextlib.redirect_stdout(out):
                    on.main()
            finally:
                sys.argv = old_argv
            return out.getvalue()

        ok(run_on("gate").strip() == "150,160" and run_on("lead-in").strip() == "8", "on.py gate and lead-in: what the driver reads")
        ok(run_on("smokes").splitlines() == list(on.SMOKES), "on.py smokes: the smoke stage's windows")
        ok(run_on("window-list").splitlines() == [f"{w['window']} {w['policy']} {w['budget_ms']} {w['refreshes']} {w['lead_in']}" for w in board],
           "on.py window-list: what the driver reads, a board's window a line — the test windows are not in it")
        for w in windows:
            described = run_on("describe", "--window", w["window"])
            expected = run_on("expect", "--window", w["window"])
            ok(described.startswith(f"window {w['window']}: ") and f"第 {w['round']} 轮" in described and f"the sequence {w['sequence']}" in described
               and run_on("arguments", "--window", w["window"]).split() == on.arguments(w["window"])
               and all(f'"{key}"' in expected for key in ("within_five_of_started", "kv_gap_ms", "effective_per_s", "in_180s_completed", "in_180s_ontime_five",
                                                          "longest_pause_run", "unfinished_where", "kv_gap_span", "kv_gap_over_patience", "kv_gap_over_patience_given_up", "within_by_limit"))
               and w["sequence"] in run_on("table"),
               f"on.py describe, arguments, expect and table on {w['window']}")
        ok(TABLE in run_on("table") and len(run_on("windows").splitlines()) == 6 and len(run_on("windows", "--group", on.TEST).splitlines()) == 3,
           "on.py table names the table; on.py windows lists the six board's windows, and with --group test the three test windows")
        # ---- the table on stub windows --------------------------------------------------------------------------------------
        import on_table
        base_ = root / "table"
        for w in board:
            fx.write(base_ / w["window"], w["window"], 6)
        text, tablerows = on_table.table(base_)
        ok(len(tablerows) == 6 and all(r["check"] == "PASS" for r in tablerows) and [w["window"] for w in board] == [r["window"] for r in tablerows]
           and "Full − Full-Q2" in text and all(r in text for r in ROUNDS),
           "on_table reads the stub windows: six rows in the list's order, a table a sequence, the difference Full − Full-Q2")
        ok("三个问题的读数" in text and "问题 1" in text and "问题 2" in text and "问题 3" in text and "首轮对照" in text and "三条序列合起来" in text
           and "为正的序列：完成口径" in text and "差为负（Full 早）的序列" in text and "Full 的最长间隔比 Full-Q2 长过一拍" in text,
           "the table carries the reading of the three questions over the three pairs, the first round beside, and the three sequences together")
        byrow = {r["window"]: r for r in tablerows}
        ok(all(k in byrow[n1full] for k in ("within_five_started_pct", "within_five_pct", "kv_gap_median_ms", "kv_gap_max_ms", "effective_per_s", "ontime_per_s", *NEW))
           and "1/7" in byrow[n1full]["quotas_run"] and "1/7" not in byrow[n1]["quotas_run"]
           and all(r["unfinished_layers_total"] == sum(int(x["layers"]) for x in given_up(base_ / r["window"])) for r in tablerows),
           "a row's figures carry both calibres, the two metrics and the user's statistics; Full ran the quota-1 side and Full-Q2 did not; the given-up layers from the stubs' rows")
        # Step 6.5's first L2 round from its records, as the user's message quotes it, and the same sequence on the frozen times
        if (S65 / "s65-L2-Full-r1.attempt1").is_dir() and (S65 / "s65-L2-FullQ2-r1.attempt1").is_dir() and on.REPLAY:
            first, original = on_table.first_figures(), on_table.original_figures()
            a, b = first["Full"][1][0], first["Full-Q2"][1][0]
            ok(abs(a["within_five_rate"] - b["within_five_rate"] - 2.0) < 0.1 and abs(a["within_five_of_started"] - b["within_five_of_started"] - 2.0) < 0.1
               and abs(on_table.kv(a) - on_table.kv(b) + 122.37) < 0.02 and abs(on_table.act(a) - on_table.act(b) + 154.89) < 0.02,
               f"the first round from its records: Full − Full-Q2 {a['within_five_rate'] - b['within_five_rate']:+.2f} points, KV ready {on_table.kv(a) - on_table.kv(b):+.2f} ms, "
               f"the first action's median {on_table.act(a) - on_table.act(b):+.2f} ms — the user's 2.0 / 122 / 155")
            ok(abs(on_table.act(a, "mean") - on_table.act(b, "mean") + 34.69) < 0.02 and abs(on_table.act(a, "p95") - on_table.act(b, "p95") + 1.02) < 0.02
               and abs(on_table.act(a, "p99") - on_table.act(b, "p99") + 12.85) < 0.02,
               f"… and the first action by the mean {on_table.act(a, 'mean') - on_table.act(b, 'mean'):+.2f} ms, p95 {on_table.act(a, 'p95') - on_table.act(b, 'p95'):+.2f}, "
               f"p99 {on_table.act(a, 'p99') - on_table.act(b, 'p99'):+.2f}: the 155 is the median's jump, not the mean's")
            oa, ob = original["Full"], original["Full-Q2"]
            ok(abs(oa["within_five_rate"] - ob["within_five_rate"] - 2.0) < 0.1 and abs(on_table.kv(oa) - on_table.kv(ob) + 50.04) < 0.02
               and abs(on_table.act(oa) - on_table.act(ob) + 1.81) < 0.02 and b["k_median"] == 8 and ob["k_median"] == oa["k_median"] == a["k_median"] == 7,
               f"the same sequence on the frozen times: {oa['within_five_rate'] - ob['within_five_rate']:+.2f} points, KV ready {on_table.kv(oa) - on_table.kv(ob):+.2f} ms, the first action "
               f"{on_table.act(oa) - on_table.act(ob):+.2f} ms — the user's 2.0 / 50 / 1.8; Full-Q2's k median 8 on the board where the frozen times give 7")
            ok([first["Full"][n][1] > on.LOSS_OVER for n in (2, 3, 4)] == [True, True, True]
               and [first["Full-Q2"][n][1] > on.LOSS_OVER for n in (2, 3, 4)] == [False, True, False]
               and [f"{first['Full'][n][0]['within_five_rate']:.2f}" for n in (2, 3, 4)] == ["12.50", "12.90", "13.31"]
               and [f"{first['Full-Q2'][n][0]['within_five_rate']:.2f}" for n in (2, 3, 4)] == ["11.29", "11.69", "11.29"],
               "the first round's kept attempts: Full's three later ones were refused by the wait's overshoot alone, Full-Q2's third; their on-time rates as recorded")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"test_on.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
