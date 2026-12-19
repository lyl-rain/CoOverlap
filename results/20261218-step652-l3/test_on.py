#!/usr/bin/env python3
"""Checks of Step 6.5.2's own pieces (results/20261218-step652-l3): the decision table and its six policies (what
on_tables.py compiles from Codex's frozen copies where they are beside: the Mac; the frozen hashes everywhere), the
loss sequences (the original of Step 6.5 byte for byte and by its rule; three new seeds of the same rule; the three test
sequences), the window list with what each sequence gives on the frozen times (on.expect), on.py's options and what
replay_run.py's own parse_args makes of them (exec'd from the source), its check on stub windows (on_fixture.py: the
real loop on a virtual clock) — the eight windows clean and untimed, every fault caught by its row, and Step 6.5.1's
tests of the row of every refresh's work: a stub in which a refresh is given up after some layers, after an append,
with nothing advanced, each passing where Step 6.5's frozen row refused it; the faults of the layers each refused — the
gates at their edges, the commands the driver calls, and the table script on stub windows. No GPU, no torch, no board.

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
ORDER = (("R2", "Full-Q2"), ("R2", "Full"), ("R3", "Full"), ("R3", "Full-Q2"), ("R4", "Full-Q2"), ("R4", "Full"), ("R5", "Full"), ("R5", "Full-Q2"))
NAMES = [f"s652-{r}-{on.TAGS[l]}" for r, l in ORDER]
SEQUENCES = {"R2": "seq_L3.txt", "R3": "seq_R3.txt", "R4": "seq_R4.txt", "R5": "seq_R5.txt"}
ORIGINAL = "f8beb4d58ce83b0bf34970040dcaaa07ad53f63de13556c69959222baaef4cc5"     # Step 6.5's seq_L3.txt, as its on_frozen.sha256 froze it
S65 = HERE.parent / "20261217-step65-random"
FROZEN = {TABLE, "on_windows_frozen.csv", "on_sequences.json", *SEQUENCES.values(), "seq_T1.txt", "seq_T2.txt", "seq_T3.txt", "on_expectations.txt"}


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


def main():
    root = pathlib.Path(tempfile.mkdtemp(prefix="on652-test-"))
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
           and meta["burst_ms"] == 20.0 and (meta["gap_min"], meta["gap_max"]) == (2, 10)
           and meta["rounds"] == {r: {"file": SEQUENCES[r], "seed": s} for r, s in zip(ROUNDS, (20261220, 20261221, 20261222, 20261223))},
           f"four rounds' sequence files and three test files, {meta['length']} periods each; the rule and the seeds as the batch says")
        ok(len({meta["files"][f]["seed"] for f in SEQUENCES.values()}) == 4, "the four rounds' seeds are four different numbers")
        values = {}
        for r, filename in SEQUENCES.items():
            raw = on.table(filename).read_bytes()
            values[r] = on.sequence_values(f"s652-{r}-Full")
            ok(len(values[r]) == 4096 and hashlib.sha256(raw).hexdigest() == meta["files"][filename]["sha256"] == on.sequence_meta(f"s652-{r}-FullQ2")["sha256"]
               == on.sequence_meta(f"s652-{r}-Full")["sha256"],
               f"{filename}: 4096 values; its sha256 is on_sequences.json's, and both of the round's windows read it")
            ok(set(values[r]) == {0.0, 20.0} and set(runs_of(values[r], 20.0)) <= {2, 3, 4} and set(runs_of(values[r], 0.0)[:-1]) <= set(range(2, 11)),
               f"{r}: bursts of 2–4 periods at 20 ms, gaps of 2–10 quiet periods (bursts {len(runs_of(values[r], 20.0))})")
        ok(hashlib.sha256(on.table("seq_L3.txt").read_bytes()).hexdigest() == ORIGINAL and on.sequence_meta("s652-R2-Full")["seed"] == 20261220,
           "R2's file is Step 6.5's original sequence, sha256 as that batch froze it")
        if (S65 / "seq_L3.txt").exists():
            ok((S65 / "seq_L3.txt").read_bytes() == on.table("seq_L3.txt").read_bytes(), "R2's file is Step 6.5's, byte for byte (the same sequence run again)")
        ok(all(values[a] != values[b] for a, b in (("R2", "R3"), ("R2", "R4"), ("R2", "R5"), ("R3", "R4"), ("R3", "R5"), ("R4", "R5"))),
           "the new sequences are not the original's and not each other's")
        ok(all(330 <= sum(v > 0 for v in values[r][:1000]) <= 360 for r in ROUNDS), "each round's first 1000 periods carry 330–360 at a loss (the rule's share)")
        if (HERE / "make_sequences.py").exists():
            import make_sequences
            files = {**{SEQUENCES[r]: r for r in ROUNDS}, **{f"seq_T{t}.txt": f"T{t}" for t in (1, 2, 3)}}
            ok(all([float(l.split("#", 1)[0]) for l in on.table(f).read_text().splitlines() if l.split("#", 1)[0].strip()] == make_sequences.make(n)
                    for f, n in files.items()), "every sequence file is what make_sequences.py gives for its round or test")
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
        ok(len(board) == 8 and [w["window"] for w in board] == NAMES and all(w["group"] == on.FORMAL for w in board)
           and [int(w["order"]) for w in board] == list(range(1, 9)), "the batch: the eight windows of the frozen order")
        ok([(w["round"], on.label(w["window"])) for w in board] == list(ORDER),
           "round by round the two policies alternate, the pair's order mirrored from one round to the next")
        ok(all(int(w["refreshes"]) == on.REFRESHES == 250 and int(w["lead_in"]) == on.LEAD_IN == 8 and w["loss_ms"] == "0" and w["tick_loss"] == ""
               and w["release"] == "after" and float(w["overhead"]) == 1.0 and w["sequence"] == SEQUENCES[w["round"]] and w["table"] == TABLE
               and w["env"] == "L3" and float(w["budget_ms"]) == 180.0 and (int(w["expert_lo"]), int(w["expert_hi"])) == on.EXPERT_GATE for w in board),
           "every window: 250 refreshes, lead-in 8, P = 180 ms, no first-period or named-period loss, release after, h = 1 ms, its round's sequence, the Expert gate 150-160 ms")
        ok(all((w["policy"], w["append"]) == on.POLICIES[on.label(w["window"])] for w in board), "every window runs its label's policy and append")
        ok(all(on.quotas(w["window"]) == [1, 2] for w in windows), "every window captures the graphs of quotas 1 and 2 (8 is the serial side)")
        tests = on.windows(on.TEST)
        ok([w["window"] for w in tests] == list(TESTS.values()) and [(w["policy"], w["append"]) for w in tests] == [("full", "none"), ("full", "R2"), ("full", "none")]
           and [w["sequence"] for w in tests] == ["seq_T1.txt", "seq_T2.txt", "seq_T3.txt"] and [w["round"] for w in tests] == ["T1", "T2", "T3"],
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
               and f"{e['kv_ready_ms']['median']:.2f}" == w["kv_p50"] and f"{e['t_action_ms']['median']:.2f}" == w["action_p50"]
               and f"{e['kv_gap_ms']['median']:.2f}" == w["kv_gap_median"] and f"{e['kv_gap_ms']['max']:.2f}" == w["kv_gap_max"]
               and f"{e['window_span_s']:.2f}" == w["span_s"] and f"{e['effective_per_s']:.3f}" == w["effective_per_s"],
               f"{w['window']}: the window list's expectation is on.expect's (k median {e['k_median']:g}, on time within five {e['within_five_rate']:.1f} %, KV ready {e['kv_ready_ms']['median']:.2f})")
        by = {(w["round"], on.label(w["window"])): w for w in board}
        cell = lambda r, l: expect[by[(r, l)]["window"]]   # noqa: E731
        for r in ROUNDS:
            a, b = cell(r, "Full"), cell(r, "Full-Q2")
            ok(a["within_five_rate"] > b["within_five_rate"] and a["kv_ready_ms"]["median"] < b["kv_ready_ms"]["median"]
               and abs(a["t_action_ms"]["median"] - b["t_action_ms"]["median"] + 180.0) < 0.01
               and a["effective_per_s"] > b["effective_per_s"] and a["kv_gap_ms"]["max"] < b["kv_gap_ms"]["max"]
               and a["periods"]["joint_rate"] == b["periods"]["joint_rate"] == 0 and a["refreshes_completed"] == b["refreshes_completed"] == 250,
               f"{r} on the frozen times: Full above Full-Q2 by {a['within_five_rate'] - b['within_five_rate']:.1f} points on time within five, KV ready "
               f"{a['kv_ready_ms']['median'] - b['kv_ready_ms']['median']:+.2f} ms, first action {a['t_action_ms']['median'] - b['t_action_ms']['median']:+.2f} ms, "
               f"{a['effective_per_s'] - b['effective_per_s']:+.3f} /s, the longest KV interval {a['kv_gap_ms']['max'] - b['kv_gap_ms']['max']:+.2f} ms; neither overruns, nothing given up")
        ok(len({(cell(r, "Full")["within_five_rate"], cell(r, "Full-Q2")["within_five_rate"]) for r in ROUNDS}) == 4
           and all(cell(r, "Full")["k"] != cell(q, "Full")["k"] for r, q in (("R2", "R3"), ("R3", "R4"), ("R4", "R5"))),
           "the four rounds give four different frozen-time figures — three new sequences, not three copies")
        if (S65 / "on_windows_frozen.csv").exists():
            with open(S65 / "on_windows_frozen.csv") as f:
                old = {r["window"]: r for r in csv.DictReader(f)}
            same = ("k_median", "k_hist", "within_four", "within_five", "first_expert_late", "expert_late", "joint_late", "pauses",
                    "appended_layers", "completed", "unfinished", "kv_p50", "kv_p99", "action_p50", "action_p99")
            ok(all(by[("R2", "Full-Q2")][k] == old["s65-L3-FullQ2-r1"][k] and by[("R2", "Full")][k] == old["s65-L3-Full-r1"][k] for k in same),
               "R2's frozen-time expectations are Step 6.5's for the same sequence and policies, figure for figure")
        ok(all(expect[n]["refreshes_started"] - expect[n]["refreshes_completed"] == 1 for n in TESTS.values())
           and expect[TESTS["T2"]]["appended_layers"] == 1 and expect[TESTS["T1"]]["appended_layers"] == expect[TESTS["T3"]]["appended_layers"] == 0,
           "on the frozen times each test sequence gives one refresh up in its first counted refresh (T2 after one appended layer)")
        if (HERE / "on_expectations.txt").exists():     # the smoke stage as the frozen expectations name it
            text = (HERE / "on_expectations.txt").read_text()
            ok(all(window in text for window in on.SMOKES) and set(on.SMOKES) <= {w["window"] for w in board} and all(r in text for r in ROUNDS),
                   "the smoke stage's windows are those of the frozen expectations, and are windows of this batch")
        ok([on.window(n)["round"] for n in on.SMOKES] == list(ROUNDS) and sorted(on.label(n) for n in on.SMOKES) == ["Full", "Full", "Full-Q2", "Full-Q2"],
           "the smoke stage: a smoke over each round's sequence, each policy twice")
        if (HERE / "make_windows.py").exists():
            import make_windows
            with open(HERE / "on_windows_frozen.csv") as f:
                listed = list(csv.DictReader(f))
            base_columns = make_windows.COLUMNS[:len(make_windows.windows()[0])]
            ok([{k: str(v) for k, v in r.items()} for r in make_windows.windows()] == [{k: l[k] for k in base_columns} for l in listed]
               and set(listed[0]) == set(make_windows.COLUMNS),
               "on_windows_frozen.csv: its columns are make_windows', and its first nineteen are what make_windows writes")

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
        r2, r2full = "s652-R2-FullQ2", "s652-R2-Full"
        ok("--expect-clocks" not in " ".join(on.arguments(r2full, locked=False)), "an unlocked smoke carries no --expect-clocks")
        base = ["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments(r2full, locked=False)
        TAKES = ("--online-table", "--co-run", "--first-tick-loss", "--tick-loss", "--loss-sequence", "--online-quotas", "--refresh-release",
                 "--append", "--append-overhead", "--period-ms", "--policy")
        seq_path = str(on.table("seq_L3.txt"))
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
        for text, what in (("# L3\n20\n0\n", "a number without a unit is a number of ms"), ("", "an empty sequence file"),
                           ("20\n-1\n", "a negative loss in the sequence"), ("20\nabc\n", "a line that is not a number"),
                           ("20\ninf\n", "an infinite loss"), ("20\nnan\n", "a loss that is not a number (nan)")):
            if text.startswith("# L3"):
                bad_file.write_text(text)
                ok(parse_args_of(["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x", "--co-run", "online", "--lifecycle",
                                  "--online-table", str(on.table(TABLE)), "--loss-sequence", str(bad_file)]).loss_sequence["values"] == [20.0, 0.0],
                   "a sequence file with a comment line and blank lines: read as its numbers")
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
        fixed_base = ["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + [("fixed" if a == "fixedq" else a) for a in on.arguments(r2, locked=False)]     # Full-Q2's options under the fixed policy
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
        sides_allowed = {"Full-Q2": {"co-run 2/6", "serial 8/8"}, "Full": {"co-run 1/7", "co-run 2/6", "serial 8/8"},
                         "Full+Return": {"co-run 1/7", "co-run 2/6", "serial 8/8"}}

        def stub(out, name, refreshes, **more):
            fx.write(out, name, refreshes, **more)
            return on.check(out, name)

        for w in board:
            out = root / w["window"]
            rows, failed, figures = stub(out, w["window"], 6)
            ok(not failed, f"{out.name}: a clean stub window passes (failed: {failed_names(rows, failed)})")
            ok(len(rows) == 36 and [r[1] for r in rows[20:32]] == list(on.OWN) and [r[1] for r in rows[32:]] == list(on.SHOWN)
               and all(not r[5] for r in rows[32:]), "m3's 20 rows, then this step's 12 judged and 4 shown")
            ok(figures["refreshes_started"] == 6 and figures["completion_rate"] == 100.0 and figures["unfinished"] == 0
               and figures["periods_run"] == 8 + sum(int(k) * n for k, n in figures["k"].items()),
               f"{out.name}: six refreshes, all completed; every period of the replay carried the sequence ({figures['periods_run']})")
            ok(set(figures["quotas_run"]) <= sides_allowed[on.label(w["window"])], f"{out.name}: the sides the periods ran {sorted(figures['quotas_run'])} are its policy's")
            ok(figures["within_five_of_started"] == figures["within_five_rate"] and figures["kv_gap_ms"]["n"] == 5 and figures["window_span_s"] > 0
               and abs(figures["effective_per_s"] * figures["window_span_s"] - 6) < 1e-6 and 0 <= figures["ontime_per_s"] <= figures["effective_per_s"],
               f"{out.name}: the two calibres agree with nothing given up; five KV intervals between six publishes; six refreshes over {figures['window_span_s']:.1f} s")
        rows, failed, _ = on.check(root / r2full, r2full, untimed=True)
        ok(not failed, "the same window read as untimed passes as well")

        # Step 6.5.1's: the row of every refresh's work where a refresh is given up
        print("the check's row of every refresh's work on stubs in which the first counted refresh is given up (Step 6.5's frozen row held the total as 18 × the completed refreshes):")
        given = {}
        for test, name, layers, appended in (("T1", TESTS["T1"], 2, 0), ("T2", TESTS["T2"], 5, 1), ("T3", TESTS["T3"], 0, 0)):
            out = root / name
            rows, failed, figures = stub(out, name, 3)
            with open(out / "incomplete_P180.csv") as f:
                unfinished = list(csv.DictReader(f))
            with open(out / "periods_P180.csv") as f:
                periods_ = [r for r in csv.DictReader(f) if r["refresh"] != ""]
            with open(out / "refreshes_P180.csv") as f:
                refresh = list(csv.DictReader(f))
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
            given[test] = (total, layers)
        ok(given == {"T1": (38, 2), "T2": (41, 5), "T3": (36, 0)}, f"the three totals: {given}")

        # every fault, caught by its row
        print("the faults, each refused by its row:")
        faults = (("decision", "查: 每拍按策略执行", (r2, r2full)),
                  ("decision_ms", "查: 决策开销", (r2full,)),
                  ("witness", "查: 分区的见证", (r2,)),
                  ("work", "每次刷新的工作量", (r2, TESTS["T1"])),
                  ("k", "每次刷新的工作量", (r2full, TESTS["T1"])),
                  ("reader", "查: 读者与新 KV 的首次使用", (r2,)),
                  ("xt", "查: 读者与新 KV 的首次使用", (r2,)),
                  ("tail", "查: Expert 任务的尾", (r2,)),
                  ("table", "执行方式", (r2,)),
                  ("policy", "执行方式", (r2full,)),
                  ("lead", "预热段（lead-in）", (r2,)),
                  ("quota", "查: 每拍按策略执行", (r2full,)),
                  ("seq_value", "查: 扰动序列", (r2, r2full)),
                  ("seq_missing", "查: 扰动序列", (r2,)),
                  ("seq_index", "查: 扰动序列", (r2, r2full)),
                  ("seq_wait", "查: 扰动序列", (r2,)),
                  ("seq_d", "查: 扰动序列", (r2,)),
                  ("seq_load", "查: 扰动序列", (r2,)),
                  ("seq_sha", "执行方式", (r2,)),
                  ("seq_name", "执行方式", (r2,)),
                  ("append_rule", "查: 追加的层", (TESTS["T2"],)),
                  ("append_unasked", "查: 追加的层", (TESTS["T2"],)),
                  # Step 6.5.1's: the layers
                  ("unfinished_layers", "每次刷新的工作量", (TESTS["T1"], TESTS["T2"], TESTS["T3"])),
                  ("unfinished_full", "每次刷新的工作量", (TESTS["T1"],)),
                  ("unfinished_appended", "每次刷新的工作量", (TESTS["T2"],)),
                  ("discarded", "每次刷新的工作量", (TESTS["T1"],)),
                  ("period_layers", "每次刷新的工作量", (TESTS["T1"], r2full)),
                  ("layers_summary", "每次刷新的工作量", (TESTS["T1"], r2full)))
        ok(set(f for f, _w, _n in faults) == set(fx.FAULTS), "every fault the fixture knows is tried")
        for fault, want, names in faults:
            for name in names:
                out = root / f"fault-{fault}"
                rows, failed, _ = stub(out, name, 3, fault=fault)
                got = failed_names(rows, failed)
                ok(want in got, f"fault {fault} on {name}: {want} fails (failed: {got})")
        rows, failed, _ = on.check(root / "fault-xt", r2)
        ok("KV" in failed_names(rows, failed), "a reader's x_t mismatch fails m3's KV row too")
        # the faults of a given-up refresh on a window that gives none up: the fixture refuses — it does not invent a row
        for fault, name in (("unfinished_layers", r2), ("unfinished_full", r2full), ("unfinished_appended", r2), ("unfinished_appended", TESTS["T1"])):
            try:
                fx.write(root / f"no-{fault}", name, 3, fault=fault)
                ok(False, f"the fault {fault} on {name} (nothing given up there): the fixture wrote a stub")
            except SystemExit as why:
                ok("gives none up" in str(why) or "appended none" in str(why), f"the fault {fault} on {name}: the fixture refuses it ({str(why)[:70]})")

        # the gates at their edges
        def over_loss(delta):
            out = root / "gate-loss"
            fx.write(out, r2, 4)
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            hit = [r for r in rows_ if float(r["seq_ms"]) > 0]
            ok(bool(hit), "the gate's stub carries periods at a loss")
            for r in hit:
                r["loss_ms"] = str(float(r["seq_ms"]) + delta)
            fx.write_csv(path, rows_)
            return "查: 扰动序列" in failed_names(*on.check(out, r2)[:2])

        ok(not over_loss(1.9), "a waited loss 1.9 ms over its value: inside value..value+2")
        ok(over_loss(2.1), "2.1 ms over: outside")

        def slow(share, ms):
            out = root / "gate-decision"
            fx.write(out, r2, 30)             # about 250 periods: one in 200 is under the p99, one in 50 over it
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            for r in rows_[::int(round(1 / share))]:
                r["decision_ms"] = str(ms)
            fx.write_csv(path, rows_)
            return "查: 决策开销" in failed_names(*on.check(out, r2)[:2])

        ok(not slow(0.005, 3.0), "one period in 200 decided in 3 ms: the p99 stays inside 0.5 ms")
        ok(slow(0.02, 3.0), "one period in 50 decided in 3 ms: the p99 is outside")

        def tail(ms):
            out = root / "gate-tail"
            fx.write(out, r2, 6)              # Full-Q2's first periods: one kind, six of them
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            first = [r for r in rows_ if r["tick"] == "1"]
            for r in first[::3]:               # two of the six refreshes: the kind's median stays, its tail grows
                r["expert_ms"] = str(float(r["expert_ms"]) + ms)
            fx.write_csv(path, rows_)
            return "查: Expert 任务的尾" in failed_names(*on.check(out, r2)[:2])

        ok(not tail(14.0), "an Expert job 14 ms over its median now and then: inside the 15 ms")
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
            ok(described.startswith(f"window {w['window']}: ") and f"第 {w['round']} 轮" in described and f"the sequence {w['sequence']}" in described
               and run_on("arguments", "--window", w["window"]).split() == on.arguments(w["window"])
               and '"within_five_of_started"' in run_on("expect", "--window", w["window"]) and '"kv_gap_ms"' in run_on("expect", "--window", w["window"])
               and '"effective_per_s"' in run_on("expect", "--window", w["window"]) and w["sequence"] in run_on("table"),
               f"on.py describe, arguments, expect and table on {w['window']}")
        ok(TABLE in run_on("table") and len(run_on("windows").splitlines()) == 8 and len(run_on("windows", "--group", on.TEST).splitlines()) == 3,
           "on.py table names the table; on.py windows lists the eight board's windows, and with --group test the three test windows")
        # ---- the table on stub windows --------------------------------------------------------------------------------------
        import on_table
        base_ = root / "table"
        for w in board:
            fx.write(base_ / w["window"], w["window"], 6)
        text, tablerows = on_table.table(base_)
        ok(len(tablerows) == 8 and all(r["check"] == "PASS" for r in tablerows) and [w["window"] for w in board] == [r["window"] for r in tablerows]
           and "Full − Full-Q2" in text and all(r in text for r in ROUNDS),
           "on_table reads the stub windows: eight rows in the list's order, a table a round, the difference Full − Full-Q2")
        byrow = {r["window"]: r for r in tablerows}
        ok(all(k in byrow[r2full] for k in ("within_five_started_pct", "within_five_pct", "kv_gap_median_ms", "kv_gap_max_ms", "effective_per_s", "ontime_per_s"))
           and "1/7" in byrow[r2full]["quotas_run"] and "1/7" not in byrow[r2]["quotas_run"],
           "a row's figures carry both calibres and the two metrics; Full ran the quota-1 side and Full-Q2 did not")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"test_on.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
