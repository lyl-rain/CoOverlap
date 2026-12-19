#!/usr/bin/env python3
"""Checks of Step 6.5's own pieces (results/20261217-step65-random): the decision table and its six policies (what
on_tables.py compiles from Codex's frozen copies where they are beside: the Mac; the frozen hashes everywhere), the
four loss sequences (what make_sequences.py writes, their rules, their sha256), the window list with what each sequence
gives on the frozen times (on.expect), on.py's options and what replay_run.py's own parse_args makes of them (exec'd
from the source), its check on stub windows (on_fixture.py: the real loop on a virtual clock) for the 24 windows —
clean, untimed, each fault caught by its row — the gates at their edges, the commands the driver calls, and the table
script on stub windows. No GPU, no torch, no board.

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
ENVS, LABELS = on.ENVIRONMENTS, tuple(on.POLICIES)
NAMES = [f"s65-{env}-{on.TAGS[label]}-r1" for env in ENVS for label in LABELS]
FROZEN = {TABLE, "on_windows_frozen.csv", "on_sequences.json", *(f"seq_{env}.txt" for env in ENVS), "on_expectations.txt"}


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
    root = pathlib.Path(tempfile.mkdtemp(prefix="on65-test-"))
    try:
        # ---- the table, the policies ------------------------------------------------------------------------------------------------
        one = online_policy.Policy(on.table(TABLE))
        ok(one.period == one.deadline == 180 and one.margin == 3.0 and one.menu == [1, 2], f"{TABLE}: P = D = 180 ms, δ = 3 ms, the capture menu {one.menu}")
        ok(one.plan == {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"}
           and one.plan_quotas == {2} and len(one.edges) == 1520, f"{TABLE}: the original plan SigLIP+2 | 6 | 6 | 4 at 2/6 over the 1,520 edges")
        ok(set(one.tables) == set(one.allowed) == {"quota", "menu", "fixedq"} and one.policies == ("fixed", "quota", "layers", "full", "fixedq"),
           f"{TABLE}: three tables — quota, menu, fixedq — and the five policies that run on it {one.policies}")
        ok(len(one.allowed["quota"]) == 12 and {e.q for e in one.allowed["quota"]} == {1, 2, 8}
           and {(e.i, e.j) for e in one.allowed["quota"]} == {(0, 3), (3, 9), (9, 15), (15, 19)}, "the quota table: the plan's four boundaries at quotas 1, 2 and serial")
        ok(len(one.allowed["menu"]) == 570 and {e.q for e in one.allowed["menu"]} == {1, 2, 8} and len(one.allowed["fixedq"]) == 380
           and {e.q for e in one.allowed["fixedq"]} == {2, 8} and set(e.id for e in one.allowed["fixedq"]) < set(e.id for e in one.allowed["menu"])
           and set(e.id for e in one.allowed["quota"]) < set(e.id for e in one.allowed["menu"]), "the menu table: every edge at 1, 2 and serial; fixedq: every edge at 2 and serial, a subset; quota a subset")
        ok(set(one.append_rules) == {"R2", "R3"} and all(len(v) == 18 for v in one.append_rules.values())
           and one.append_rules["R2"]["3"][0] == [1, 9.77933333333334] and one.table.get("step") == "6.5",
           f"the append rules R2 and R3 as Step 6.2 compiled them (18 prefixes each); the first layer's tail {one.append_rules['R2']['3'][0] if one.append_rules.get('R2') else None}")
        if (HERE / "codex" / "schedule.py").exists():      # Codex's frozen copies are beside: the Mac
            import on_tables
            ok(on_tables.build() == one.table, f"{TABLE} is what on_tables.py compiles from the frozen copies")
            ok({k: (v[0], v[3]) for k, v in on_tables.POLICIES.items()} == on.POLICIES, "on.POLICIES is on_tables' (the user's six: the policy and its append)")
            checked = on_tables.check(one)
            ok(all(c["feasible"] == c["admitted"] == c["reachable"] for k, c in checked.items() if k != "binned_vs_dispatch")
               and all(c["other_status"] == 0 for c in checked["binned_vs_dispatch"].values()),
               f"the six policies on the tables: every admitted launch feasible with a path remaining; the tables' status = exact dispatch's ({checked})")
            ok(checked["Quota"]["quotas"] == [2] and checked["Fixed"]["quotas"] == [2] and checked["Full-Q2"]["quotas"] == [2, 8]
               and checked["Layers"]["quotas"] == checked["Full"]["quotas"] == [1, 2] and checked["Quota"]["forced"] == checked["Fixed"]["plan_over"],
               "Quota launches only quota 2 (a forced plan edge wherever Fixed runs the plan over); Full-Q2 adds the serial side; Layers and Full the quota-1 side")

        # ---- the sequences -------------------------------------------------------------------------------------------------------------
        meta = json.loads(on.table(on.SEQUENCES).read_text())
        ok(set(meta["files"]) == {f"seq_{env}.txt" for env in ENVS} and meta["length"] == 4096 and meta["burst_ms"] == 20.0
           and (meta["gap_min"], meta["gap_max"]) == (2, 10), f"four sequence files, {meta['length']} periods each, made for this batch")
        for env in ENVS:
            filename = f"seq_{env}.txt"
            values = on.sequence_values(f"s65-{env}-Fixed-r1")
            raw = on.table(filename).read_bytes()
            ok(len(values) == 4096 and hashlib.sha256(raw).hexdigest() == meta["files"][filename]["sha256"] == on.sequence_meta(f"s65-{env}-Fixed-r1")["sha256"],
               f"{filename}: 4096 values; its sha256 is on_sequences.json's")
            ok(all(on.sequence_values(f"s65-{env}-{on.TAGS[label_]}-r1") == values for label_ in LABELS), f"{env}: the six windows read the same file")
            if (HERE / "make_sequences.py").exists():
                import make_sequences
                ok([float(l.split("#", 1)[0]) for l in raw.decode().splitlines() if l.split("#", 1)[0].strip()] == make_sequences.make(env),
                   f"{filename} is what make_sequences.py writes")
        ok(set(on.sequence_values("s65-L0-Fixed-r1")) == {0.0}, "L0: no loss")
        ok(all(0 <= v <= 10 for v in on.sequence_values("s65-L1-Fixed-r1")) and 4.9 <= sum(on.sequence_values("s65-L1-Fixed-r1")) / 4096 <= 5.1,
           "L1: every period 0–10 ms, the mean near 5")
        ok(all(0 <= v <= 20 for v in on.sequence_values("s65-L2-Fixed-r1")) and 9.8 <= sum(on.sequence_values("s65-L2-Fixed-r1")) / 4096 <= 10.2,
           "L2: every period 0–20 ms, the mean near 10")
        l3 = on.sequence_values("s65-L3-Fixed-r1")
        ok(set(l3) == {0.0, 20.0} and set(runs_of(l3, 20.0)) <= {2, 3, 4} and set(runs_of(l3, 0.0)[:-1]) <= set(range(2, 11)),
           f"L3: bursts of 2–4 periods at 20 ms, gaps of 2–10 quiet periods (bursts {len(runs_of(l3, 20.0))}, the first gaps {runs_of(l3, 0.0)[:4]})")

        frozen = {}
        if (HERE / "on_frozen.sha256").exists():
            for line in (HERE / "on_frozen.sha256").read_text().splitlines():
                want, name_ = line.split()
                ok(hashlib.sha256((HERE / name_).read_bytes()).hexdigest() == want, f"{name_} sha256 {want[:16]}")
                frozen[name_] = want
            ok(set(frozen) == FROZEN, "the frozen files are the table, the window list, the sequences with their record, and the expectations")

        # ---- the windows and what the sequences give on the frozen times -------------------------------------------------------------
        windows = on.windows()
        ok(len(windows) == 24 and all(w["group"] == "r1" for w in windows), f"the batch: {len(windows)} windows")
        ok([w["window"] for w in windows] == NAMES and [(w["env"], on.label(w["window"])) for w in windows] == [(env, label_) for env in ENVS for label_ in LABELS]
           and [int(w["order"]) for w in windows] == list(range(1, 25)), "the windows, in order: L0, L1, L2, L3 — Fixed, Quota, Layers, Full-Q2, Full, Full+Return in each")
        ok(all(int(w["refreshes"]) == on.REFRESHES == 250 and int(w["lead_in"]) == on.LEAD_IN == 8 and w["loss_ms"] == "0" and w["tick_loss"] == ""
               and w["release"] == "after" and float(w["overhead"]) == 1.0 and w["sequence"] == f"seq_{w['env']}.txt" and w["table"] == TABLE
               and (int(w["expert_lo"]), int(w["expert_hi"])) == on.EXPERT_GATE for w in windows),
           "every window: 250 refreshes, lead-in 8, no first-period or named-period loss, release after, h = 1 ms, its environment's sequence, the Expert gate 150-160 ms")
        ok(all((w["policy"], w["append"]) == on.POLICIES[on.label(w["window"])] for w in windows), "every window runs its label's policy and append")
        ok(all(on.quotas(w["window"]) == [1, 2] for w in windows), "every window captures the graphs of quotas 1 and 2 (8 is the serial side) — the same set for the six policies")
        expect = {}
        for w in windows:
            e = expect[w["window"]] = on.expect(w["window"])
            ok(e["refreshes_started"] == 250 and f"{e['k_median']:.1f}" == w["k_median"] and f"{e['within_four_rate']:.1f}" == w["within_four"]
               and f"{e['within_five_rate']:.1f}" == w["within_five"] and f"{e['first_tick']['expert_rate']:.1f}" == w["first_expert_late"]
               and f"{e['periods']['expert_rate']:.1f}" == w["expert_late"] and f"{e['periods']['joint_rate']:.1f}" == w["joint_late"]
               and str(sum(e["pauses"].values())) == w["pauses"] and str(e["appended_layers"]) == w["appended_layers"]
               and f"{e['completion_rate']:.1f}" == w["completed"] and str(e["refreshes_started"] - e["refreshes_completed"]) == w["unfinished"]
               and f"{e['kv_ready_ms']['median']:.2f}" == w["kv_p50"] and f"{e['t_action_ms']['median']:.2f}" == w["action_p50"],
               f"{w['window']}: the window list's expectation is on.expect's (k median {e['k_median']:g}, on time within five {e['within_five_rate']:.1f} %, KV ready {e['kv_ready_ms']['median']:.2f})")
        by = {(w["env"], on.label(w["window"])): w for w in windows}
        cell = lambda env, label_: expect[by[(env, label_)]["window"]]   # noqa: E731
        for env in ENVS:
            ok([by[(env, "Quota")][k] for k in ("k_median", "within_five", "joint_late", "kv_p50", "action_p50")] == [by[(env, "Fixed")][k] for k in ("k_median", "within_five", "joint_late", "kv_p50", "action_p50")],
               f"{env}: Quota and Fixed give the same figures on the frozen times (no other quota is ever taken at the plan's boundaries)")
        ok(all(cell("L0", label_)["within_five_rate"] == 100 and cell("L0", label_)["periods"]["joint_rate"] == 0 and cell("L0", label_)["appended_layers"] == 0 for label_ in LABELS)
           and len({cell("L0", label_)["kv_ready_ms"]["median"] for label_ in LABELS}) == 1, "L0: the six policies are one — four periods, no violation, no append, one KV ready time")
        ok(all(cell(env, label_)["periods"]["joint_rate"] == 0 for env in ("L1", "L2", "L3") for label_ in ("Full-Q2", "Full", "Full+Return"))
           and all(cell(env, "Fixed")["periods"]["joint_rate"] > 0 for env in ("L1", "L2", "L3")),
           "L1–L3 on the frozen times: Full-Q2, Full and Full+Return never overrun; Fixed does")
        ok(cell("L3", "Full")["within_five_rate"] > cell("L3", "Full-Q2")["within_five_rate"]
           and cell("L3", "Full")["kv_ready_ms"]["median"] < cell("L3", "Full-Q2")["kv_ready_ms"]["median"],
           f"L3: Full's five-period rate {cell('L3', 'Full')['within_five_rate']:.1f} % above Full-Q2's {cell('L3', 'Full-Q2')['within_five_rate']:.1f} %, its KV ready earlier")
        ok(all(cell(env, "Fixed")["k"] == {"4": 250} for env in ENVS), "Fixed keeps the plan's four periods under every sequence")
        if (HERE / "on_expectations.txt").exists():     # the smoke stage as the frozen expectations name it
            text = (HERE / "on_expectations.txt").read_text()
            ok(all(window in text for window in on.SMOKES) and set(on.SMOKES) <= {w["window"] for w in windows} and all(env in text for env in ENVS),
                   "the smoke stage's windows are those of the frozen expectations, and are windows of this batch")
        ok(set(on.SMOKES) == {by[(env, label_)]["window"] for env, label_ in (("L3", "Fixed"), ("L3", "Quota"), ("L2", "Layers"), ("L2", "Full-Q2"), ("L2", "Full"), ("L1", "Full+Return"))},
           "the smoke stage: one smoke a policy, each on the environment where its own paths come earliest")
        if (HERE / "make_windows.py").exists():
            import make_windows
            with open(HERE / "on_windows_frozen.csv") as f:
                listed = list(csv.DictReader(f))
            base_columns = make_windows.COLUMNS[:18]          # what make_windows writes before the expectations
            ok([{k: str(v) for k, v in r.items()} for r in make_windows.windows()] == [{k: l[k] for k in base_columns} for l in listed]
               and set(listed[0]) == set(make_windows.COLUMNS),
               "on_windows_frozen.csv: its columns are make_windows', and its first eighteen are what make_windows writes")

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
               f"{w['window']}: replay_run.py reads the options as this batch means them (the sequence {getattr(args, 'loss_sequence', None) and args.loss_sequence['name']})")
        ok("--expect-clocks" not in " ".join(on.arguments("s65-L3-Full-r1", locked=False)), "an unlocked smoke carries no --expect-clocks")
        base = ["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments("s65-L3-Full-r1", locked=False)
        TAKES = ("--online-table", "--co-run", "--first-tick-loss", "--tick-loss", "--loss-sequence", "--online-quotas", "--refresh-release",
                 "--append", "--append-overhead", "--period-ms", "--policy")
        seq_path = str(on.table("seq_L3.txt"))

        def without(option):      # the base command line without an option and, where it takes one, its value
            argv = list(base)
            if option in argv:
                at = argv.index(option)
                del argv[at:at + (2 if option in TAKES else 1)]
            return argv
        bad_file = root / "bad.txt"
        cases = [(["--online-table"], [], "online without a table"),
                 (["--online-table", "--co-run", "--first-tick-loss", "--tick-loss", "--loss-sequence", "--append", "--policy", "--online-quotas", "--refresh-release", "--append-overhead"],
                  ["--co-run", "fixed", "--loss-sequence", seq_path], "a loss sequence outside the online mode"),
                 (["--first-tick-loss"], ["--first-tick-loss", "2"], "a first-period's loss beside the sequence"),
                 (["--tick-loss"], ["--tick-loss", "2:20"], "a named period's loss beside the sequence"),
                 (["--first-tick-loss"], ["--first-tick-loss", "-1"], "a negative first loss"),
                 (["--loss-sequence"], ["--loss-sequence", str(root / "nowhere.txt")], "a sequence file that is not there"),
                 (["--loss-sequence"], ["--loss-sequence", seq_path + "#x"], "a sequence file that is not a file"),
                 (["--online-quotas"], ["--online-quotas", "2,8"], "a quota of 8 TPCs for the VLM"),
                 (["--online-quotas"], ["--online-quotas", "4"], "a quota over the half of the board"),
                 (["--refresh-release"], ["--refresh-release", "every:0"], "an arrival every 0 periods"),
                 (["--append"], ["--append", "R1"], "the append R1 (not implemented)"),
                 (["--append-overhead"], ["--append-overhead", "-1"], "a negative append overhead"),
                 (["--period-ms"], ["--period-ms", "180", "200"], "two budgets in one online run"),
                 ([], ["--plan", "2,2,6,6,2"], "a plan beside the policy"),
                 ([], ["--select-plan", "p.csv"], "a select plan beside the policy"),
                 (["--policy"], ["--policy", "dynq"], "a policy whose table this file does not carry")]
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
        fixed_base = ["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments("s65-L3-Fixed-r1", locked=False)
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
        sides_allowed = {"Fixed": {"co-run 2/6"}, "Quota": {"co-run 2/6"}, "Layers": {"co-run 1/7", "co-run 2/6", "serial 8/8"},
                         "Full-Q2": {"co-run 2/6", "serial 8/8"}, "Full": {"co-run 1/7", "co-run 2/6", "serial 8/8"}, "Full+Return": {"co-run 1/7", "co-run 2/6", "serial 8/8"}}
        for w in windows:
            out = root / w["window"]
            fx.write(out, w["window"], 6)
            rows, failed, figures = on.check(out, w["window"])
            ok(not failed, f"{out.name}: a clean stub window passes (failed: {failed_names(rows, failed)})")
            ok(len(rows) == 36 and [r[1] for r in rows[20:32]] == list(on.OWN) and [r[1] for r in rows[32:]] == list(on.SHOWN)
               and all(not r[5] for r in rows[32:]), "m3's 20 rows, then this step's 12 judged and 4 shown")
            ok(figures["refreshes_started"] == 6 and figures["completion_rate"] == 100.0 and figures["periods_run"] == 8 + sum(int(k) * n for k, n in figures["k"].items()),
               f"{out.name}: six refreshes, all completed; every period of the replay carried the sequence ({figures['periods_run']})")
            ok(set(figures["quotas_run"]) <= sides_allowed[on.label(w["window"])], f"{out.name}: the sides the periods ran {sorted(figures['quotas_run'])} are its policy's")
            with open(out / "periods_P180.csv") as f:
                periods_ = list(csv.DictReader(f))
            values = on.sequence_values(w["window"])
            ok(all(float(r["seq_ms"]) == values[on.index_of(r, 8)] for r in periods_), f"{out.name}: every counted period's recorded value is its release number's line")
            ok(figures["appended_layers"] >= 0 and (figures["appended_layers"] > 0) <= (on.label(w["window"]) == "Full+Return" and w["env"] != "L0")
               and (figures["appended_layers"] > 0 or on.label(w["window"]) != "Full+Return" or w["env"] in ("L0", "L3")),
               f"{out.name}: appended layers {figures['appended_layers']} — only Full+Return appends, and it does in L1 and L2")
        rows, failed, _ = on.check(root / "s65-L3-Full-r1", "s65-L3-Full-r1", untimed=True)
        ok(not failed, "the same window read as untimed passes as well")
        for (folder, name), want in ((("s65-L1-Fixed-r1", "s65-L1-Layers-r1"), ("执行方式", "查: 每拍按策略执行")),
                                     (("s65-L1-Full-r1", "s65-L3-Full-r1"), ("执行方式", "查: 扰动序列")),
                                     (("s65-L1-Full-r1", "s65-L1-FullRet-r1"), ("执行方式", "查: 追加的层")),
                                     (("s65-L0-Full-r1", "s65-L1-Full-r1"), ("执行方式", "查: 扰动序列"))):
            rows, failed, _ = on.check(root / folder, name)
            got = failed_names(rows, failed)
            ok(all(x in got for x in want), f"{folder} read as {name}: at least {want} fail (failed: {got})")
        out = root / "smoke"
        fx.write(out, "s65-L2-Full-r1", 3, locked=False)
        rows, failed, _ = on.check(out, "s65-L2-Full-r1")
        ok({"GPU 频率", "CPU 频率"} <= set(failed_names(rows, failed)), "an unlocked window read as locked fails its frequency rows")
        # every fault, caught by its row
        faults = (("decision", "查: 每拍按策略执行", ("s65-L1-Layers-r1", "s65-L3-FullQ2-r1")),
                                   ("decision_ms", "查: 决策开销", ("s65-L1-Layers-r1",)),
                                   ("witness", "查: 分区的见证", ("s65-L3-FullQ2-r1",)),
                                   ("work", "每次刷新的工作量", ("s65-L3-FullQ2-r1",)),
                                   ("k", "每次刷新的工作量", ("s65-L1-Fixed-r1",)),
                                   ("reader", "查: 读者与新 KV 的首次使用", ("s65-L1-Fixed-r1",)),
                                   ("xt", "查: 读者与新 KV 的首次使用", ("s65-L1-Fixed-r1",)),
                                   ("tail", "查: Expert 任务的尾", ("s65-L0-Fixed-r1",)),
                                   ("table", "执行方式", ("s65-L1-Fixed-r1",)),
                                   ("policy", "执行方式", ("s65-L3-Full-r1",)),
                                   ("lead", "预热段（lead-in）", ("s65-L1-Fixed-r1",)),
                                   ("quota", "查: 每拍按策略执行", ("s65-L1-Layers-r1",)),
                                   ("seq_value", "查: 扰动序列", ("s65-L1-Fixed-r1", "s65-L2-Full-r1", "s65-L3-Quota-r1")),
                                   ("seq_missing", "查: 扰动序列", ("s65-L1-Fixed-r1",)),
                                   ("seq_index", "查: 扰动序列", ("s65-L1-Fixed-r1", "s65-L3-Quota-r1")),
                                   ("seq_wait", "查: 扰动序列", ("s65-L1-Fixed-r1", "s65-L3-FullQ2-r1")),
                                   ("seq_d", "查: 扰动序列", ("s65-L1-Fixed-r1", "s65-L2-Full-r1")),
                                   ("seq_load", "查: 扰动序列", ("s65-L1-Fixed-r1", "s65-L3-Quota-r1")),
                                   ("seq_sha", "执行方式", ("s65-L1-Fixed-r1",)),
                                   ("seq_name", "执行方式", ("s65-L1-Fixed-r1",)),
                                   ("append_rule", "查: 追加的层", ("s65-L1-FullRet-r1",)),
                                   ("append_unasked", "查: 追加的层", ("s65-L1-FullRet-r1",)))
        ok(set(f for f, _w, _n in faults) == set(fx.FAULTS), "every fault the fixture knows is tried")
        for fault, want, names in faults:
            for name in names:
                out = root / f"fault-{fault}"
                fx.write(out, name, 6, fault=fault)
                rows, failed, _ = on.check(out, name)
                got = failed_names(rows, failed)
                ok(want in got, f"fault {fault} on {name}: {want} fails (failed: {got})")
        rows, failed, _ = on.check(root / "fault-xt", "s65-L1-Fixed-r1")
        ok("KV" in failed_names(rows, failed), "a reader's x_t mismatch fails m3's KV row too")

        # the gates at their edges
        def over_loss(delta):
            out = root / "gate-loss"
            fx.write(out, "s65-L1-Layers-r1", 4)
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            for r in rows_:
                if float(r["seq_ms"]) > 0:
                    r["loss_ms"] = str(float(r["seq_ms"]) + delta)
            fx.write_csv(path, rows_)
            return "查: 扰动序列" in failed_names(*on.check(out, "s65-L1-Layers-r1")[:2])
        ok(not over_loss(1.9), "a waited loss 1.9 ms over its value: inside value..value+2")
        ok(over_loss(2.1), "2.1 ms over: outside")

        def slow(share, ms):
            out = root / "gate-decision"
            fx.write(out, "s65-L2-FullQ2-r1", 30)         # about 250 periods: one in 200 is under the p99, one in 50 over it
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            for r in rows_[::int(round(1 / share))]:
                r["decision_ms"] = str(ms)
            fx.write_csv(path, rows_)
            return "查: 决策开销" in failed_names(*on.check(out, "s65-L2-FullQ2-r1")[:2])
        ok(not slow(0.005, 3.0), "one period in 200 decided in 3 ms: the p99 stays inside 0.5 ms")
        ok(slow(0.02, 3.0), "one period in 50 decided in 3 ms: the p99 is outside")

        def tail(ms):
            out = root / "gate-tail"
            fx.write(out, "s65-L0-Fixed-r1", 6)          # four periods a refresh: the tick-1 rows are six of 24
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            first = [r for r in rows_ if r["tick"] == "1"]
            for r in first[::3]:               # two of the six refreshes: the kind's median stays, its tail grows
                r["expert_ms"] = str(float(r["expert_ms"]) + ms)
            fx.write_csv(path, rows_)
            return "查: Expert 任务的尾" in failed_names(*on.check(out, "s65-L0-Fixed-r1")[:2])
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
        ok(run_on("window-list").splitlines() == [f"{w['window']} {w['policy']} {w['budget_ms']} {w['refreshes']} {w['lead_in']}" for w in windows],
           "on.py window-list: what the driver reads, a window a line")
        for w in windows:
            described = run_on("describe", "--window", w["window"])
            ok(described.startswith(f"window {w['window']}: {w['env']}（") and f"the sequence {w['sequence']}" in described
               and run_on("arguments", "--window", w["window"]).split() == on.arguments(w["window"])
               and '"within_five_rate"' in run_on("expect", "--window", w["window"])
               and f"seq_{w['env']}.txt" in run_on("table"),
               f"on.py describe, arguments and expect on {w['window']}")
        ok(TABLE in run_on("table") and "seq_L3.txt" in run_on("table") and len(run_on("windows").splitlines()) == 24,
           "on.py table names the table and the sequences; on.py windows lists 24")
        # ---- the table on stub windows --------------------------------------------------------------------------------------
        import on_table
        base_ = root / "table"
        for w in windows:
            fx.write(base_ / w["window"], w["window"], 6)
        text, tablerows = on_table.table(base_)
        ok(len(tablerows) == 24 and all(r["check"] == "PASS" for r in tablerows) and [w["window"] for w in windows] == [r["window"] for r in tablerows]
           and "每个环境一个序列文件" in text and "Full − Full-Q2" in text and all(env in text for env in ENVS),
           "on_table reads the stub windows: 24 rows in the list's order, a table an environment, the five differences")
        byrow = {r["window"]: r for r in tablerows}
        ok(all(part.split(" ")[0] in {"co-run", "serial"} for part in byrow["s65-L1-Full-r1"]["quotas_run"].split("；"))
           and "1/7" in byrow["s65-L1-Full-r1"]["quotas_run"] and "1/7" not in byrow["s65-L1-FullQ2-r1"]["quotas_run"]
           and byrow["s65-L0-Fixed-r1"]["exp_appended_layers"] == 0 and byrow["s65-L1-FullRet-r1"]["appended_layers"] > 0,
           "a row's figures: Full ran the quota-1 side and Full-Q2 did not; the frozen times' appended layers at L0 are none, Full+Return's at L1 are not")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"test_on.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
