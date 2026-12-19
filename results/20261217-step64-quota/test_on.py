#!/usr/bin/env python3
"""Checks of Step 6.4's own pieces (results/20261217-step64-quota): on.py's options and what replay_run.py's own
parse_args makes of them (exec'd from the source), its check on stub windows (on_fixture.py: the real loop on a virtual
clock) for the six windows — clean, untimed, each fault caught by its row, the tick losses' faults among them — the gates
at their edges, the deterministic expectation (on.simulate) against the window list and against the loop itself, the
table (what on_tables.py compiles from Codex's frozen copies where they are beside: the Mac; the frozen hashes
everywhere), the window list, the table script on stub windows, and the frozen files as files. No GPU, no torch, no board.

    python3 -B test_on.py        (on the Mac and on the board, the system python)
"""
import argparse
import ast
import contextlib
import csv
import io
import hashlib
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
# the configuration (the user's first batch): experiment, policy, the later periods' losses — in order
WINDOWS = (("E1", "fixedq", "2:20"), ("E1", "dynq", "2:20"), ("E2", "fixedq", "2:20,3:20"),
           ("E2", "dynq", "2:20,3:20"), ("E3", "fixedq", "2:8,3:8"), ("E3", "dynq", "2:8,3:8"))
LOSSES = {"E1": {2: 20.0}, "E2": {2: 20.0, 3: 20.0}, "E3": {2: 8.0, 3: 8.0}}
NAMES = [f"s64-{exp}-{'B' if policy == 'fixedq' else 'F'}-r1" for exp, policy, _ in WINDOWS]


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL: {what}")


def failed_names(rows, failed):
    return [r[1] for r in rows if r in failed]


def parse_args_of(argv):
    """replay_run.py's parse_args on `argv`, read out of its source (the module imports torch), as tests/test_m3.py
    does: with the constants and the helper it reads (CO_RUN, the policies' names, tick_losses) and blocks_run.py's
    add_split_options, which it calls."""
    pi05 = fx.REPLAY.parent

    def parts_of(path, keep):
        source = path.read_text()
        return [ast.get_source_segment(source, n) for n in ast.parse(source).body if keep(n)]
    ns = {"argparse": argparse, "pathlib": pathlib, "__doc__": ast.get_docstring(ast.parse(fx.REPLAY.read_text())),
          "HERE": pi05, "POLICIES": online_policy.POLICIES}
    exec("\n\n".join(
        parts_of(fx.REPLAY, lambda n: isinstance(n, ast.FunctionDef) and n.name in ("parse_args", "tick_losses")
                 or isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "CO_RUN" for t in n.targets))
        + parts_of(pi05 / "layout.py", lambda n: isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "LAYOUTS" for t in n.targets))
        + parts_of(pi05 / "blocks_run.py", lambda n: isinstance(n, ast.FunctionDef) and n.name == "add_split_options")), ns)
    sys.argv = ["replay_run.py"] + argv
    return ns["parse_args"]()


def main():
    root = pathlib.Path(tempfile.mkdtemp(prefix="on64-test-"))
    try:
        # ---- the table, the windows and the expectations --------------------------------------------------------------------------
        one = online_policy.Policy(on.table(TABLE))
        ok(one.period == one.deadline == 180 and one.margin == 3.0 and one.menu == [1, 2], f"{TABLE}: P = D = 180 ms, δ = 3 ms, the capture menu {one.menu}")
        ok(one.plan == {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"}
           and one.plan_quotas == {2} and len(one.edges) == 1520, f"{TABLE}: the original plan SigLIP+2 | 6 | 6 | 4 at 2/6 over the 1,520 edges")
        ok(set(one.tables) == set(one.allowed) == {"fixedq", "dynq"} and one.policies == ("fixed", "fixedq", "dynq"),
           f"{TABLE}: two tables, fixedq and dynq; the policies that run on it {one.policies}")
        ok({e.q for e in one.allowed["fixedq"]} == {2, 8} and {e.q for e in one.allowed["dynq"]} == {1, 2, 8}
           and set(e.id for e in one.allowed["fixedq"]) < set(e.id for e in one.allowed["dynq"]),
           "B's edges are at quota 2 or serial; Full's add the quota-1 ones; B's are a subset of Full's — the only difference")
        ok(one.table["append"] == {} and one.table.get("step") == "6.4", "no append rules in this batch's table")
        if (HERE / "codex" / "schedule.py").exists():      # Codex's frozen copies are beside: the Mac
            import on_tables
            built = on_tables.build()
            ok(built == one.table, f"{TABLE} is what on_tables.py compiles from the frozen copies")
            work = on_tables.prescreening(one)
            ok([(w["loss_ms"], w["fixedq"], w["dynq"]) for w in work]
               == [(0, 6, 6), (8, 5, 5), (18, 2, 2), (19, 1, 2), (20, 1, 2), (21, 1, 2), (25, 1, 2), (26, 1, 1), (27, 1, 1)],
               f"the user's pre-screening reproduced: by loss, the most PG layers under B and under Full {work}")
            for name in ("fixedq", "dynq"):
                checked = on_tables.check(one, {n: set(ids) for n, ids in one.table["allowed"].items()})
                ok(checked[name]["feasible"] == checked[name]["admitted"] == checked[name]["reachable"]
                   and checked[name]["tick_loss_max"] == 0, f"{name}: every launch feasible, a path remaining, never a tick more than exact dispatch ({checked[name]})")
        frozen = {}
        if (HERE / "on_frozen.sha256").exists():
            for line in (HERE / "on_frozen.sha256").read_text().splitlines():
                want, name_ = line.split()
                ok(hashlib.sha256((HERE / name_).read_bytes()).hexdigest() == want, f"{name_} sha256 {want[:16]}")
                frozen[name_] = want
            ok(set(frozen) == {TABLE, "on_windows_frozen.csv", "on_expectations.txt"}, "the frozen files are the table, the window list and the expectations")
        windows = on.windows()
        ok(len(windows) == 6 and all(w["group"] == "r1" for w in windows), f"the batch: {len(windows)} windows")
        ok([w["window"] for w in windows] == NAMES and [(w["exp"], w["policy"], w["tick_loss"]) for w in windows] == list(WINDOWS)
           and [int(w["order"]) for w in windows] == list(range(1, 7)),
           "the windows, in order: E1 B / Full, E2 B / Full, E3 B / Full — each on the batch's table")
        ok(all(int(w["refreshes"]) == on.REFRESHES == 50 and int(w["lead_in"]) == on.LEAD_IN == 8 and w["loss_ms"] == "0" and w["release"] == "after"
               and float(w["overhead"]) == 1.0 and w["append"] == "none" and (int(w["expert_lo"]), int(w["expert_hi"])) == on.EXPERT_GATE for w in windows),
           "every window: X = 0, 50 refreshes, lead-in 8, release after, no append, the Expert gate 150-160 ms")
        ok(all(on.quotas(w["window"]) == [1, 2] for w in windows), "every window captures the graphs of quotas 1 and 2 (8 is the serial side) — the same set for both policies")
        for w in windows:
            r = on.simulate(on.policy(w["window"]), w["policy"], 0.0, tick_loss=on.tick_losses(w["window"]))
            ok(r["completed"] and not r["abandoned"] and r["expert_late"] == r["joint_late"] == r["pauses"] == 0 and r["backlog"] == 0.0,
               f"{w['window']}: the deterministic path completes every refresh without an overrun, a pause or a backlog")
            ok(r["k"] == int(w["k_expected"]) and r["kv_ready_ms"] == float(w["kv_ready_ms"]) and r["first_action_ms"] == float(w["first_action_ms"])
               and r["pauses"] == int(w["pauses"]) and ("是" if r["within_five"] else "否") == w["within_five"],
               f"{w['window']}: the window list's expectation is on.simulate's (k {r['k']}, KV ready {r['kv_ready_ms']:.2f}, first action {r['first_action_ms']:.2f})")
            ok(on.path_text(r) == w["path"], f"{w['window']}: the list's path is on.simulate's ({on.path_text(r)})")
            ok(sorted({p["quota"] for p in r["periods"] if p["edge"]}) == ([2, 8] if w["policy"] == "fixedq" and w["exp"] != "E3" else [2] if w["policy"] == "fixedq" or w["exp"] == "E3" else [1, 2]),
               f"{w['window']}: the quotas the path launches ({sorted({p['quota'] for p in r['periods'] if p['edge']})})")
        cell = lambda exp, policy: next(w for w in windows if (w["exp"], w["policy"]) == (exp, policy))   # noqa: E731
        e1b, e1f, e2b, e2f, e3b, e3f = (cell("E1", "fixedq"), cell("E1", "dynq"), cell("E2", "fixedq"), cell("E2", "dynq"), cell("E3", "fixedq"), cell("E3", "dynq"))
        ok(e2f["path"] == "SigLIP+2@2 | 2@1 | 2@1 | 6@2 | 6@2" and e2b["path"] == "SigLIP+2@2 | 1@8 | 1@8 | 5@2 | 5@2 | 4@2"
           and e2f["k_expected"] == "5" and e2b["k_expected"] == "6"
           and abs(float(e2f["first_action_ms"]) - float(e2b["first_action_ms"]) + 180.0) < 0.01
           and abs(float(e2f["kv_ready_ms"]) - float(e2b["kv_ready_ms"]) + 124.71) < 0.01,
           "E2: Full takes five periods and B six under the same two losses; the first action on the new KV one period earlier, the KV ready 124.71 ms earlier")
        ok(e1f["k_expected"] == e1b["k_expected"] == "5" and e1f["kv_ready_ms"] == e1b["kv_ready_ms"] and e1f["first_action_ms"] == e1b["first_action_ms"]
           and e1f["path"] != e1b["path"],
           "E1: one loss — both five periods, the same KV ready time and first action; only the perturbed period differs")
        ok(e3f["path"] == e3b["path"] and e3f["kv_ready_ms"] == e3b["kv_ready_ms"] and "1@" not in e3f["path"].replace("@1", ""),
           "E3: the light loss — both policies run the same path at 2/6; the quota-1 edge is never reached")
        if (HERE / "on_expectations.txt").exists():     # the smoke stage as the frozen expectations name it
            text = (HERE / "on_expectations.txt").read_text()
            ok(all(window in text for window in on.SMOKES) and set(on.SMOKES) <= {w["window"] for w in windows}
               and all(exp in text for exp in ("E1", "E2", "E3")),
               "the smoke stage's windows are those of the frozen expectations, and are windows of this batch")
        if (HERE / "make_windows.py").exists():
            import make_windows
            with open(HERE / "on_windows_frozen.csv") as f:
                listed = list(csv.DictReader(f))
            ok([{k: str(v) for k, v in r.items()} for r in make_windows.windows()] == listed, "on_windows_frozen.csv is what make_windows.py writes")

        # ---- the options, and replay_run.py's own reading of them -----------------------------------------------------------------
        for w in windows:
            text = " ".join(on.arguments(w["window"]))
            for piece in ("--layout contract", "--num-steps 10", "--steps 10", f"--block-layers {','.join(['1'] * 18)}", "--period-ms 180",
                          "--lifecycle --versions 2", "--co-run online", f"--online-table {on.table(TABLE)}",
                          f"--policy {w['policy']}", "--first-tick-loss 0", "--online-quotas 1,2", "--refresh-release after",
                          "--append none", "--append-overhead 1.0", f"--tick-loss {w['tick_loss']}", "--expect-clocks 2201600,1300500000,3199000000"):
                ok(piece in text, f"the options of {w['window']} carry {piece!r}")
            ok(text.count("--block-layers") == 1 and text.count(" --append ") == 1 and text.count(" --tick-loss ") == 1,
               f"{w['window']}: the split, the append and the tick losses are named once")
            args = parse_args_of(["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments(w["window"]))
            ok(args.co_run == "online" and args.policy == w["policy"] and args.first_tick_loss == 0.0 and args.online_quotas == [1, 2]
               and args.release_every is None and args.refresh_release == "after" and args.append == "none" and args.tick_losses == LOSSES[w["exp"]]
               and args.lifecycle and args.block_layers == ",".join(["1"] * 18) and args.period_ms == [180.0]
               and str(args.online_table) == str(on.table(TABLE)) and args.expect_clocks,
               f"{w['window']}: replay_run.py reads the options as this batch means them (the tick losses {getattr(args, 'tick_losses', None)})")
        ok("--expect-clocks" not in " ".join(on.arguments("s64-E2-F-r1", locked=False)), "an unlocked smoke carries no --expect-clocks")
        base = ["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments("s64-E2-F-r1", locked=False)

        def without(option):      # the base command line without an option and, where it takes one, its value
            argv = list(base)
            if option in argv:
                at = argv.index(option)
                del argv[at:at + (2 if option in TAKES else 1)]
            return argv
        TAKES = ("--online-table", "--co-run", "--first-tick-loss", "--tick-loss", "--online-quotas", "--refresh-release", "--append", "--append-overhead", "--period-ms", "--policy")
        for gone, added, what in ((["--online-table"], [], "online without a table"),
                                  (["--online-table", "--co-run", "--first-tick-loss", "--tick-loss", "--append", "--policy", "--online-quotas", "--refresh-release", "--append-overhead"],
                                   ["--co-run", "fixed", "--first-tick-loss", "2"], "the first period's loss outside the online mode"),
                                  (["--online-table", "--co-run", "--first-tick-loss", "--tick-loss", "--append", "--policy", "--online-quotas", "--refresh-release", "--append-overhead"],
                                   ["--co-run", "fixed", "--tick-loss", "2:20"], "a later period's loss outside the online mode"),
                                  (["--first-tick-loss"], ["--first-tick-loss", "-1"], "a negative first loss"),
                                  (["--tick-loss"], ["--tick-loss", "2:-1"], "a negative later loss"),
                                  (["--tick-loss"], ["--tick-loss", "2:nan"], "a later loss that is not a number"),
                                  (["--tick-loss"], ["--tick-loss", "2:inf"], "an infinite later loss"),
                                  (["--tick-loss"], ["--tick-loss", "1:20"], "the first period in --tick-loss (that loss is --first-tick-loss)"),
                                  (["--tick-loss"], ["--tick-loss", "0:20"], "the period 0"),
                                  (["--tick-loss"], ["--tick-loss", "2:20,2:20"], "a period twice"),
                                  (["--tick-loss"], ["--tick-loss", "2"], "a period without its loss"),
                                  (["--tick-loss"], ["--tick-loss", "20"], "a loss without its period"),
                                  (["--tick-loss"], ["--tick-loss", "two:20"], "a period that is not a number"),
                                  (["--online-quotas"], ["--online-quotas", "2,8"], "a quota of 8 TPCs for the VLM"),
                                  (["--online-quotas"], ["--online-quotas", "4"], "a quota over the half of the board"),
                                  (["--refresh-release"], ["--refresh-release", "every:0"], "an arrival every 0 periods"),
                                  (["--append"], ["--append", "R1"], "the append R1 (not implemented)"),
                                  (["--append-overhead"], ["--append-overhead", "-1"], "a negative append overhead"),
                                  (["--period-ms"], ["--period-ms", "180", "200"], "two budgets in one online run"),
                                  ([], ["--plan", "2,2,6,6,2"], "a plan beside the policy"),
                                  ([], ["--select-plan", "p.csv"], "a select plan beside the policy"),
                                  (["--tick-loss"], ["--tick-loss", "2:20,"], "an empty item after a comma")):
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
        ok(parse_args_of(["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x", "--co-run", "online", "--lifecycle",
                          "--online-table", str(on.table(TABLE)), "--tick-loss", " 3:8 , 2:20 "]).tick_losses == {2: 20.0, 3: 8.0},
           "--tick-loss with spaces, out of order: read as {2: 20, 3: 8}")
        every = [("every:4" if i and base[i - 1] == "--refresh-release" else a) for i, a in enumerate(base)]
        ok(parse_args_of(every).release_every == 4, "--refresh-release every:4 is read as 4")
        untimed = [a for a in base if a != "--expect-clocks" and (a == base[0] or base[base.index(a) - 1] != "--expect-clocks")]
        ok(parse_args_of(untimed).expect_clocks is None, "without --expect-clocks the run does not expect the locked clocks")

        # ---- the check on stub windows ---------------------------------------------------------------------------------------------
        made = {}
        for w in windows:
            out = root / w["window"]
            fx.write(out, w["window"], 6)
            rows, failed, figures = on.check(out, w["window"])
            made[w["window"]] = (rows, failed, figures)
            ok(not failed, f"{out.name}: a clean stub window passes (failed: {failed_names(rows, failed)})")
            ok(len(rows) == 36 and [r[1] for r in rows[20:32]] == list(on.OWN) and [r[1] for r in rows[32:]] == list(on.SHOWN)
               and all(not r[5] for r in rows[32:]), "m3's 20 rows, then this step's 12 judged and 4 shown")
            ok(figures["started"] == 6 and figures["completion_rate"] == 100.0 and set(figures["k"]) == {w["k_expected"]},
               f"{out.name}: six refreshes, all completed, k {figures['k']} as expected")
            ok(figures["within_five_rate"] == (100.0 if w["within_five"] == "是" else 0.0), f"{out.name}: the five-period rate {figures['within_five_rate']} as the list says")
            expect = on.simulate(on.policy(w["window"]), w["policy"], 0.0, tick_loss=on.tick_losses(w["window"]))
            ok(abs(figures["kv_ready_ms"]["median"] - expect["kv_ready_ms"]) < 0.5 and abs(figures["t_action_ms"]["median"] - expect["first_action_ms"]) < 0.5,
               f"{out.name}: the stub's KV ready time {figures['kv_ready_ms']['median']:.2f} and first action {figures['t_action_ms']['median']:.2f} beside the expectation {expect['kv_ready_ms']:.2f} / {expect['first_action_ms']:.2f}")
            ok(figures["injections"] == figures["injections_expected"] == 6 * len(on.tick_losses(w["window"])),
               f"{out.name}: {figures['injections']} injections, {figures['injections_expected']} expected")
            ok(figures["inherited_ms"] in (None,) or figures["inherited_ms"]["max"] == 0.0, f"{out.name}: no inherited backlog")
            want_sides = {"co-run 2/6", "serial 8/8"} if w["policy"] == "fixedq" and w["exp"] != "E3" else {"co-run 1/7", "co-run 2/6"} if w["policy"] == "dynq" and w["exp"] != "E3" else {"co-run 2/6"}
            ok(set(figures["quotas_run"]) == want_sides, f"{out.name}: the sides the periods ran {sorted(figures['quotas_run'])}")
            ok(all(int(x["tick_losses"]) == len(on.tick_losses(w["window"])) for x in csv.DictReader(open(out / "refreshes_P180.csv"))),
               f"{out.name}: every completed refresh records its losses")
        rows, failed, _ = on.check(root / "s64-E2-F-r1", "s64-E2-F-r1", untimed=True)
        ok(not failed, "the same window read as untimed passes as well")
        for (folder, name), want in ((("s64-E2-B-r1", "s64-E2-F-r1"), ("执行方式", "查: 每拍按策略执行")),
                                   (("s64-E2-F-r1", "s64-E2-B-r1"), ("执行方式", "查: 每拍按策略执行")),
                                   (("s64-E1-B-r1", "s64-E2-B-r1"), ("执行方式", "查: 各拍的延迟")),      # the same edges, one loss fewer
                                   (("s64-E3-B-r1", "s64-E3-F-r1"), ("执行方式",))):
            rows, failed, _ = on.check(root / folder, name)
            got = failed_names(rows, failed)
            ok(all(x in got for x in want), f"{folder} read as {name}: at least {want} fail (failed: {got})")
        out = root / "smoke"
        fx.write(out, "s64-E2-F-r1", 3, locked=False)
        rows, failed, _ = on.check(out, "s64-E2-F-r1")
        ok({"GPU 频率", "CPU 频率"} <= set(failed_names(rows, failed)), "an unlocked window read as locked fails its frequency rows")
        # every fault, caught by its row
        for fault, want in (("decision", "查: 每拍按策略执行"), ("loss_over", "首拍延迟"), ("decision_ms", "查: 决策开销"),
                            ("witness", "查: 分区的见证"), ("work", "每次刷新的工作量"), ("k", "每次刷新的工作量"), ("reader", "查: 读者与新 KV 的首次使用"),
                            ("xt", "查: 读者与新 KV 的首次使用"), ("unfinished", "未完成的刷新"), ("tail", "查: Expert 任务的尾"), ("table", "执行方式"),
                            ("policy", "执行方式"), ("lead", "预热段（lead-in）"), ("quota", "查: 每拍按策略执行"),
                            ("tick_over", "查: 各拍的延迟"), ("tick_unlisted", "查: 各拍的延迟"), ("tick_missing", "查: 各拍的延迟"),
                            ("tick_count", "查: 各拍的延迟"), ("tick_d", "查: 各拍的延迟")):
            for name in ("s64-E1-B-r1", "s64-E2-F-r1", "s64-E3-B-r1"):
                out = root / f"fault-{fault}"
                fx.write(out, name, 6, fault=fault)
                rows, failed, _ = on.check(out, name)
                got = failed_names(rows, failed)
                ok(want in got, f"fault {fault} on {name}: {want} fails (failed: {got})")
        rows, failed, _ = on.check(root / "fault-xt", "s64-E2-F-r1")
        ok("KV" in failed_names(rows, failed), "a reader's x_t mismatch fails m3's KV row too")
        # the gates at their edges
        def over_loss(delta):
            out = root / "gate-loss"
            fx.write(out, "s64-E2-F-r1", 4)
            path = out / "periods_P180.csv"
            lines_ = list(csv.reader(open(path)))
            for r in lines_[1:]:
                if r[lines_[0].index("tick")] == "2" and r[lines_[0].index("refresh")] != "":
                    r[lines_[0].index("loss_ms")] = str(20.0 + delta)
            with open(path, "w", newline="") as f:
                csv.writer(f).writerows(lines_)
            # the refreshes' own sums follow their periods (what the tool writes): the gate is about the amount alone
            periods_, refresh_ = list(csv.DictReader(open(path))), list(csv.DictReader(open(out / "refreshes_P180.csv")))
            for r in refresh_:
                r["tick_loss_ms"] = str(sum(float(x["loss_ms"]) for x in periods_ if x["refresh"] == r["refresh"] and x["tick"] != "1" and x["loss_ms"] != ""))
            fx.write_csv(out / "refreshes_P180.csv", refresh_)
            return "查: 各拍的延迟" in failed_names(*on.check(out, "s64-E2-F-r1")[:2])
        ok(not over_loss(1.9), "a later loss 1.9 ms over X: inside X..X+2")
        ok(over_loss(2.1), "a later loss 2.1 ms over X: outside")

        def slow(share, ms):
            out = root / "gate-decision"
            fx.write(out, "s64-E2-B-r1", 60)         # 388 periods: one in 200 is under the p99, one in 50 over it
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            for r in rows_[::int(round(1 / share))]:
                r["decision_ms"] = str(ms)
            fx.write_csv(path, rows_)
            return "查: 决策开销" in failed_names(*on.check(out, "s64-E2-B-r1")[:2])
        ok(not slow(0.005, 3.0), "one period in 200 decided in 3 ms: the p99 stays inside 0.5 ms")
        ok(slow(0.02, 3.0), "one period in 50 decided in 3 ms: the p99 is outside")

        def tail(ms):
            out = root / "gate-tail"
            fx.write(out, "s64-E2-B-r1", 6)
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            first = [r for r in rows_ if r["tick"] == "1"]
            for r in first[::3]:               # two of the six refreshes: the kind's median stays, its tail grows
                r["expert_ms"] = str(float(r["expert_ms"]) + ms)
            fx.write_csv(path, rows_)
            return "查: Expert 任务的尾" in failed_names(*on.check(out, "s64-E2-B-r1")[:2])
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
        ok(run_on("window-list").splitlines() == [f"{w['window']} {w['policy']} {w['loss_ms']} {w['budget_ms']} {w['refreshes']} {w['lead_in']}" for w in windows],
           "on.py window-list: what the driver reads, a window a line")
        for w in windows:
            ok(run_on("describe", "--window", w["window"]).startswith(f"window {w['window']}: {w['exp']}, policy {w['policy']} (")
               and f"the losses of periods {w['tick_loss']} ms" in run_on("describe", "--window", w["window"])
               and run_on("arguments", "--window", w["window"]).split() == on.arguments(w["window"])
               and '"k": %d' % int(w["k_expected"]) in run_on("expect", "--window", w["window"]),
               f"on.py describe, arguments and expect on {w['window']}")
        ok(TABLE in run_on("table") and len(run_on("windows").splitlines()) == 6, "on.py table names the table; on.py windows lists six")
        # ---- the table on stub windows --------------------------------------------------------------------------------------
        import on_table
        base = root / "table"
        for w in windows:
            fx.write(base / w["window"], w["window"], 8)
        text, rows = on_table.table(base)
        ok(len(rows) == 6 and all(r["check"] == "PASS" for r in rows) and [w["window"] for w in windows] == [r["window"] for r in rows]
           and "每窗一行" in text and "E2" in text and "配额" in text,
           "on_table reads the stub windows: six rows in the list's order, a row a window, the comparisons")
        e2f_row, e2b_row = next(r for r in rows if r["window"] == "s64-E2-F-r1"), next(r for r in rows if r["window"] == "s64-E2-B-r1")
        ok(e2f_row["k_median"] != e2b_row["k_median"] and "1/7" in e2f_row["sides"] and "1/7" not in e2b_row["sides"],
           "a row's figures: Full's periods ran 1/7 and B's did not; their k differ")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"test_on.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
