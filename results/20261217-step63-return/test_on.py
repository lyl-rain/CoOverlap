#!/usr/bin/env python3
"""Checks of Step 6.3's own pieces (results/20261217-step63-return): on.py's options and what replay_run.py's own
parse_args makes of them (exec'd from the source), its check on stub windows (on_fixture.py: the real loop on a virtual
clock) for the six windows — clean, untimed, each fault caught by its row, the append's faults among them — the gates
at their edges, the deterministic expectation (on.simulate) against the window list, the three tables (what
make_tables.py compiles by Step 6.2's compiler where Codex's frozen copies are beside: the Mac; the frozen hashes
everywhere), the window list, the table script on stub windows, and the frozen files as files. No GPU, no torch,
no board.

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
import types

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402
import on_fixture as fx  # noqa: E402

online_policy, m3 = on.online_policy, on.m3
checks = 0
TABLES = ("table_P190.json", "table_P200.json", "table_P200_k3D.json")
PLAN_A = {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"}
PLAN_K3D = {0: "0-3/SigLIP+2/2/Fixed", 3: "3-11/8/3/Fixed", 11: "11-19/8/3/Fixed"}
# the configuration (the user's "正式配置建议共6窗：190 ms，X=0，R0/R2/R3。200 ms，X=0，R0/R2/静态三拍k3_D"): mode, budget,
# policy, append, table — in order
WINDOWS = (("R0", "190", "full", "none", "table_P190.json"), ("R2", "190", "full", "R2", "table_P190.json"),
           ("R3", "190", "full", "R3", "table_P190.json"), ("R0", "200", "full", "none", "table_P200.json"),
           ("R2", "200", "full", "R2", "table_P200.json"), ("k3D", "200", "fixed", "none", "table_P200_k3D.json"))


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL: {what}")


def failed_names(rows, failed):
    return [r[1] for r in rows if r in failed]


def parse_args_of(argv):
    """replay_run.py's parse_args on `argv`, read out of its source (the module imports torch), as tests/test_m3.py
    does: with the constants it reads and blocks_run.py's add_split_options, which it calls."""
    pi05 = fx.REPLAY.parent

    def parts_of(path, keep):
        source = path.read_text()
        return [ast.get_source_segment(source, n) for n in ast.parse(source).body if keep(n)]
    ns = {"argparse": argparse, "pathlib": pathlib, "__doc__": ast.get_docstring(ast.parse(fx.REPLAY.read_text())),
          "HERE": pi05}
    exec("\n\n".join(
        parts_of(fx.REPLAY, lambda n: isinstance(n, ast.FunctionDef) and n.name == "parse_args"
                 or isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "CO_RUN" for t in n.targets))
        + parts_of(pi05 / "layout.py", lambda n: isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "LAYOUTS" for t in n.targets))
        + parts_of(pi05 / "blocks_run.py", lambda n: isinstance(n, ast.FunctionDef) and n.name == "add_split_options")), ns)
    sys.argv = ["replay_run.py"] + argv
    return ns["parse_args"]()


def main():
    root = pathlib.Path(tempfile.mkdtemp(prefix="on63-test-"))
    try:
        # ---- the tables, the windows and the expectation --------------------------------------------------------------------------
        tables = {name: online_policy.Policy(on.table(name)) for name in TABLES}
        for name, period in (("table_P190.json", 190), ("table_P200.json", 200)):
            one = tables[name]
            ok(one.period == one.deadline == period and one.margin == 3.0 and one.menu == [1, 2, 3],
               f"{name}: P = D = {period} ms, δ = 3 ms, the capture menu {one.menu}")
            ok(one.plan == PLAN_A and one.plan_quotas == {2}, f"{name}: the original plan SigLIP+2 | 6 | 6 | 4 at 2/6")
            ok(set(one.table["append"]) == {"R2", "R3"} and all(str(p) in one.table["append"]["R2"] for p in range(1, 19)),
               f"{name}: the append rules of R2 and R3 for every prefix of a refresh")
        k3d = tables["table_P200_k3D.json"]
        ok(k3d.period == k3d.deadline == 200 and k3d.plan == PLAN_K3D and k3d.plan_quotas == {2, 3}, "table_P200_k3D.json: P = D = 200 ms, the static three-period plan SigLIP+2 | 8 | 8 at 2/3/3")
        ok({k: v for k, v in k3d.table.items() if k not in ("plan", "plan_quotas", "note")} ==
           {k: v for k, v in tables["table_P200.json"].table.items() if k not in ("plan", "plan_quotas", "note")},
           "the static three-period table is the 200 ms table with its plan replaced: the same edges, times, append rules, guard")
        ok({e.q for one in tables.values() for edges in one.allowed.values() for e in edges} == {1, 2, 3, 8},
           "every edge a policy may launch is at a captured quota (1, 2, 3) or serial")
        if (HERE / "codex" / "schedule.py").exists():      # Codex's frozen copies are beside: the Mac
            import make_tables
            import on_tables
            built = make_tables.tables()
            for name in TABLES:
                ok(built[name] == tables[name].table, f"{name} is what make_tables.py compiles by on_tables.build with the period replaced")
            for name in ("table_P190.json", "table_P200.json"):
                for policy in ("fixed", "layers", "full"):
                    a, b = on.simulate(tables[name], policy, 0.0), on_tables.simulate(tables[name], policy, 0.0)
                    ok(a == b, f"on.simulate is on_tables.simulate without an append: {policy} on {name}")
        frozen = {}
        if (HERE / "on_frozen.sha256").exists():
            for line in (HERE / "on_frozen.sha256").read_text().splitlines():
                want, name_ = line.split()
                ok(hashlib.sha256((HERE / name_).read_bytes()).hexdigest() == want, f"{name_} sha256 {want[:16]}")
                frozen[name_] = want
            ok(set(frozen) == set(TABLES) | {"on_windows_frozen.csv", "on_expectations.txt"}, "the frozen files are the three tables, the window list and the expectations")
        windows = on.windows()
        ok(len(windows) == 6 and len(on.windows("r1")) == 6 and all(w["group"] == "r1" for w in windows), f"the batch: {len(windows)} windows")
        ok([w["window"] for w in windows] == [f"s63-{mode}-P{budget}-r1" for mode, budget, *_ in WINDOWS]
           and [(w["mode"], w["budget_ms"], w["policy"], w["append"], w["table"]) for w in windows] == list(WINDOWS)
           and [int(w["order"]) for w in windows] == list(range(1, 7)),
           "the windows, in order: 190 ms R0 / R2 / R3; 200 ms R0 / R2 / the static three-period plan — each on its budget's table")
        ok(all(int(w["refreshes"]) == on.REFRESHES and int(w["lead_in"]) == on.LEAD_IN and w["loss_ms"] == "0" and w["release"] == "after"
               and float(w["overhead"]) == 1.0 and (int(w["expert_lo"]), int(w["expert_hi"])) == on.EXPERT_GATE for w in windows),
           "every window: X = 0, 250 refreshes, lead-in 8, release after, h = 1 ms, the Expert gate 150-160 ms")
        ok(all(on.quotas(w["window"]) == [1, 2, 3] for w in windows), "every window's table can launch the quotas 1, 2 and 3 (8 is the serial side)")
        for w in windows:
            r = on.simulate(on.policy(w["window"]), w["policy"], 0.0, append=w["append"], overhead=float(w["overhead"]))
            ok(r["completed"] and not r["abandoned"] and r["expert_late"] == r["joint_late"] == r["pauses"] == 0,
               f"{w['window']}: the deterministic path completes every refresh of the original plan's length, without an overrun or a pause")
            ok(r["k"] == int(w["k_expected"]) and r["kv_ready_ms"] == float(w["kv_ready_ms"]) and r["first_action_ms"] == float(w["first_action_ms"])
               and r["expert_late"] == int(w["expert_late_per_refresh"]) and r["joint_late"] == int(w["joint_late_per_refresh"])
               and r["pauses"] == int(w["pauses"]) and sum(p["appended"] for p in r["periods"]) == int(w["appended_per_refresh"]),
               f"{w['window']}: the window list's expectation is on.simulate's (k {r['k']}, KV ready {r['kv_ready_ms']:.2f}, {w['appended_per_refresh']} layers appended)")
            path = " | ".join((p["edge"].split("/")[1] if p["edge"] else p["status"]) + (f"[+{p['appended']}]" if p["appended"] else "") for p in r["periods"])
            ok(path == w["path"], f"{w['window']}: the list's path is on.simulate's ({path})")
        cell = lambda mode, budget: next(w for w in windows if (w["mode"], w["budget_ms"]) == (mode, budget))   # noqa: E731
        r0, r2, r3 = cell("R0", "190"), cell("R2", "190"), cell("R3", "190")
        ok(r2["path"] == "SigLIP+2[+1] | 5[+1] | 5[+1] | 3" and r2["k_expected"] == "4" and r2["appended_per_refresh"] == "3"
           and abs(float(r2["kv_ready_ms"]) - float(r0["kv_ready_ms"]) + 27.65) < 0.01 and r2["first_action_ms"] == r0["first_action_ms"],
           "R2 at 190 ms: one layer appended in each of the first three periods, k = 4, the KV ready 27.65 ms earlier, the first action at the same time")
        ok(r3["path"] == r0["path"] and r3["kv_ready_ms"] == r0["kv_ready_ms"] and r3["appended_per_refresh"] == "0",
           "R3 at 190 ms is R0 by the table (no append shortens the rest of the refresh): its window doubles as a replicate of R0")
        R0, R2, K = cell("R0", "200"), cell("R2", "200"), cell("k3D", "200")
        ok(R2["path"] == "SigLIP+2[+2] | 7[+1] | 6" and R2["k_expected"] == "3" and R2["appended_per_refresh"] == "3"
           and abs(float(R2["kv_ready_ms"]) - float(R0["kv_ready_ms"]) + 144.71) < 0.01 and abs(float(R2["first_action_ms"]) - float(R0["first_action_ms"]) + 200.0) < 0.01,
           "R2 at 200 ms: two layers, one, none — three periods; the KV ready 144.71 ms earlier, the first action one period earlier")
        ok(K["path"] == "SigLIP+2 | 8 | 8" and K["k_expected"] == "3" and R2["first_action_ms"] == K["first_action_ms"]
           and abs(float(R2["kv_ready_ms"]) - float(K["kv_ready_ms"]) - 11.25) < 0.01,
           "the static three-period plan at 200 ms: SigLIP+2 | 8 | 8 at 2/3/3, k = 3 — the first action at R2's time, the KV ready 11.25 ms earlier than R2's")
        if (HERE / "on_expectations.txt").exists():     # the smoke stage as the frozen expectations name it
            text = (HERE / "on_expectations.txt").read_text()
            ok(all(window in text for window in on.SMOKES) and all(f"{window:20s} {refreshes} 刷新" in text for window, refreshes in on.OVERHEAD)
               and [w for w in on.SMOKES] and set(on.SMOKES) <= {w["window"] for w in windows} and set(w for w, _ in on.OVERHEAD) <= {w["window"] for w in windows},
               "the smoke stage's windows and the overhead windows' refresh counts are those of the frozen expectations, and are windows of this batch")
        if (HERE / "make_windows.py").exists():
            import make_windows
            with open(HERE / "on_windows_frozen.csv") as f:
                listed = list(csv.DictReader(f))
            ok([{k: str(v) for k, v in r.items()} for r in make_windows.windows()] == listed, "on_windows_frozen.csv is what make_windows.py writes")

        # ---- the options, and replay_run.py's own reading of them -----------------------------------------------------------------
        for w in windows:
            text = " ".join(on.arguments(w["window"]))
            for piece in ("--layout contract", "--num-steps 10", "--steps 10", f"--block-layers {','.join(['1'] * 18)}", f"--period-ms {w['budget_ms']}",
                          "--lifecycle --versions 2", "--co-run online", f"--online-table {on.table(w['table'])}",
                          f"--policy {w['policy']}", "--first-tick-loss 0", "--online-quotas 1,2,3", "--refresh-release after",
                          f"--append {w['append']}", "--append-overhead 1.0", "--expect-clocks 2201600,1300500000,3199000000"):
                ok(piece in text, f"the options of {w['window']} carry {piece!r}")
            ok(text.count("--block-layers") == 1 and text.count(" --append ") == 1 and text.count(" --append-overhead ") == 1,
               f"{w['window']}: the split, the append and its overhead are named once")
            args = parse_args_of(["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments(w["window"]))
            ok(args.co_run == "online" and args.policy == w["policy"] and args.first_tick_loss == 0.0 and args.online_quotas == [1, 2, 3]
               and args.release_every is None and args.refresh_release == "after" and args.append == w["append"] and args.append_overhead == 1.0
               and args.lifecycle and args.block_layers == ",".join(["1"] * 18) and args.period_ms == [float(w["budget_ms"])]
               and str(args.online_table) == str(on.table(w["table"])) and args.expect_clocks,
               f"{w['window']}: replay_run.py reads the options as this batch means them")
        ok("--expect-clocks" not in " ".join(on.arguments("s63-R2-P190-r1", locked=False)), "an unlocked smoke carries no --expect-clocks")
        base = ["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments("s63-R2-P190-r1", locked=False)

        def without(option):      # the base command line without an option and, where it takes one, its value
            argv = list(base)
            if option in argv:
                at = argv.index(option)
                del argv[at:at + (2 if option in TAKES else 1)]
            return argv
        TAKES = ("--online-table", "--co-run", "--first-tick-loss", "--online-quotas", "--refresh-release", "--append", "--append-overhead", "--period-ms")
        for gone, added, what in ((["--online-table"], [], "online without a table"), (["--lifecycle"], [], "online without the life cycle"),
                                  (["--online-table", "--co-run", "--first-tick-loss", "--append", "--policy", "--online-quotas", "--refresh-release", "--append-overhead"],
                                   ["--co-run", "fixed", "--first-tick-loss", "2"], "the loss outside the online mode"),
                                  (["--first-tick-loss"], ["--first-tick-loss", "-1"], "a negative loss"),
                                  (["--first-tick-loss"], ["--first-tick-loss", "nan"], "a loss that is not a number"),
                                  (["--online-quotas"], ["--online-quotas", "2,8"], "a quota of 8 TPCs for the VLM"),
                                  (["--online-quotas"], ["--online-quotas", "4"], "a quota over the half of the board"),
                                  (["--online-quotas"], ["--online-quotas", "0"], "a quota of 0 TPCs"),
                                  (["--refresh-release"], ["--refresh-release", "every:0"], "an arrival every 0 periods"),
                                  (["--refresh-release"], ["--refresh-release", "sometime"], "an arrival rule that is not one"),
                                  (["--append"], ["--append", "R1"], "the append R1 (a planned return: not implemented)"),
                                  (["--append"], ["--append", "R4"], "an append rule that is not one"),
                                  (["--append-overhead"], ["--append-overhead", "-1"], "a negative append overhead"),
                                  (["--append-overhead"], ["--append-overhead", "nan"], "an append overhead that is not a number"),
                                  (["--append-overhead"], ["--append-overhead", "inf"], "an infinite append overhead"),
                                  (["--period-ms"], ["--period-ms", "190", "200"], "two budgets in one online run"),
                                  ([], ["--plan", "2,2,6,6,2"], "a plan beside the policy"),
                                  ([], ["--select-plan", "p.csv"], "a select plan beside the policy")):
            argv = list(base)
            for option in gone:        # an option's value goes with it
                if option in argv:
                    at = argv.index(option)
                    del argv[at:at + (2 if option in TAKES or option == "--policy" else 1)]
            with contextlib.redirect_stderr(io.StringIO()):      # argparse's usage text is not this test's output
                try:
                    parse_args_of(argv + added)
                    ok(False, f"{what}: accepted")
                except SystemExit:
                    ok(True, f"{what}: refused")
        static = ["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments("s63-k3D-P200-r1", locked=False)
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                parse_args_of([a if a != "none" else "R2" for a in static])       # --append none -> R2 under the fixed policy
                ok(False, "the append under the fixed policy: accepted")
            except SystemExit:
                ok(True, "the append R2 under the fixed policy (the static three-period window): refused")
            fixed_at = static.index("--policy")
            parse_args_of(static[:fixed_at + 1] + ["layers"] + static[fixed_at + 2:] + ["--append-overhead", "0"])
        ok(True, "the append R2 under the layers policy with an overhead of 0 is read (the tool's own rules: layers or full take an append)")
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
            expect = on.simulate(on.policy(w["window"]), w["policy"], 0.0, append=w["append"])
            ok(abs(figures["kv_ready_ms"]["median"] - expect["kv_ready_ms"]) < 0.5,
               f"{out.name}: the stub's KV ready time {figures['kv_ready_ms']['median']:.2f} beside the expectation {expect['kv_ready_ms']:.2f}")
            if w["append"] == "none":
                ok(figures["asked"] == 0 and figures["appended_layers"] == 0, f"{out.name}: without an append no period asks the rule")
            else:
                ok(figures["asked"] > 0 and figures["appended_per_refresh"]["median"] == float(w["appended_per_refresh"])
                   and (figures["appended_layers"] > 0) == (w["append"] == "R2"),
                   f"{out.name}: {figures['asked']} periods asked the rule; {figures['appended_layers']} layers appended, {figures['appended_per_refresh']['median']:g} a refresh")
        rows, failed, _ = on.check(root / "s63-R2-P190-r1", "s63-R2-P190-r1", untimed=True)
        ok(not failed, "the same window read as untimed passes as well")
        for (folder, name), want in ((("s63-R0-P190-r1", "s63-R2-P190-r1"), ("执行方式", "查: 追加的层")), (("s63-R2-P190-r1", "s63-R0-P190-r1"), ("执行方式", "查: 追加的层")),
                                     (("s63-R2-P190-r1", "s63-R3-P190-r1"), ("执行方式", "查: 追加的层")), (("s63-R0-P200-r1", "s63-k3D-P200-r1"), ("执行方式", "查: 每拍按策略执行")),
                                     (("s63-k3D-P200-r1", "s63-R0-P200-r1"), ("执行方式", "查: 每拍按策略执行"))):
            rows, failed, _ = on.check(root / folder, name)
            got = failed_names(rows, failed)
            ok(all(x in got for x in want), f"{folder} read as {name}: at least {want} fail (failed: {got})")
        out = root / "smoke"
        fx.write(out, "s63-R2-P200-r1", 2, locked=False)
        rows, failed, _ = on.check(out, "s63-R2-P200-r1")
        ok({"GPU 频率", "CPU 频率"} <= set(failed_names(rows, failed)), "an unlocked window read as locked fails its frequency rows")
        # every fault, caught by its row
        for fault, want in (("decision", "查: 每拍按策略执行"), ("loss_over", "首拍延迟"), ("loss_twice", "首拍延迟"), ("decision_ms", "查: 决策开销"),
                            ("witness", "查: 分区的见证"), ("work", "每次刷新的工作量"), ("k", "每次刷新的工作量"), ("reader", "查: 读者与新 KV 的首次使用"),
                            ("xt", "查: 读者与新 KV 的首次使用"), ("unfinished", "未完成的刷新"), ("tail", "查: Expert 任务的尾"), ("table", "执行方式"),
                            ("policy", "执行方式"), ("lead", "预热段（lead-in）"), ("quota", "查: 每拍按策略执行")):
            for name in ("s63-R0-P190-r1", "s63-R2-P200-r1", "s63-k3D-P200-r1"):
                out = root / f"fault-{fault}"
                fx.write(out, name, 6, fault=fault)
                rows, failed, _ = on.check(out, name)
                got = failed_names(rows, failed)
                ok(want in got, f"fault {fault} on {name}: {want} fails (failed: {got})")
        rows, failed, _ = on.check(root / "fault-xt", "s63-R2-P200-r1")
        ok("KV" in failed_names(rows, failed), "a reader's x_t mismatch fails m3's KV row too")
        # the append's faults: on a window that appends, and where the rule gives nothing
        for fault, want in (("append_more", "查: 追加的层"), ("append_wrong", "查: 每拍按策略执行"), ("append_cost", "查: 追加的层"),
                            ("append_refresh", "查: 追加的层"), ("append_unasked", "查: 追加的层")):
            for name in ("s63-R2-P190-r1", "s63-R2-P200-r1"):
                out = root / f"fault-{fault}"
                fx.write(out, name, 6, fault=fault)
                rows, failed, _ = on.check(out, name)
                got = failed_names(rows, failed)
                ok(want in got, f"fault {fault} on {name}: {want} fails (failed: {got})")
        for name in ("s63-R0-P190-r1", "s63-R3-P190-r1", "s63-R0-P200-r1", "s63-k3D-P200-r1"):
            out = root / "fault-append_r0"
            fx.write(out, name, 6, fault="append_r0")
            rows, failed, _ = on.check(out, name)
            got = failed_names(rows, failed)
            ok("查: 追加的层" in got, f"fault append_r0 on {name}: a layer appended where the rule gives none fails the append row (failed: {got})")
        # the gates at their edges
        def over_loss(delta):
            out = root / "gate-loss"
            fx.write(out, "s63-R0-P190-r1", 4)
            path = out / "periods_P190.csv"
            lines_ = list(csv.reader(open(path)))
            for r in lines_[1:]:
                if r[lines_[0].index("tick")] == "1":
                    r[lines_[0].index("loss_ms")] = str(0.0 + delta)
            with open(path, "w", newline="") as f:
                csv.writer(f).writerows(lines_)
            return "首拍延迟" in failed_names(*on.check(out, "s63-R0-P190-r1")[:2])
        ok(not over_loss(1.9), "the loss 1.9 ms over X: inside X..X+2")
        ok(over_loss(2.1), "the loss 2.1 ms over X: outside")

        def slow(share, ms):
            out = root / "gate-decision"
            fx.write(out, "s63-R0-P190-r1", 60)         # 248 periods: one in 200 is under the p99, one in 50 over it
            path = out / "periods_P190.csv"
            rows_ = list(csv.DictReader(open(path)))
            for r in rows_[::int(round(1 / share))]:
                r["decision_ms"] = str(ms)
            fx.write_csv(path, rows_)
            return "查: 决策开销" in failed_names(*on.check(out, "s63-R0-P190-r1")[:2])
        ok(not slow(0.005, 3.0), "one period in 200 decided in 3 ms: the p99 stays inside 0.5 ms")
        ok(slow(0.02, 3.0), "one period in 50 decided in 3 ms: the p99 is outside")

        def tail(ms):
            out = root / "gate-tail"
            fx.write(out, "s63-R0-P190-r1", 6)
            path = out / "periods_P190.csv"
            rows_ = list(csv.DictReader(open(path)))
            first = next(r for r in rows_ if r["tick"] == "1")
            for r in rows_[::12]:
                if r["blocks"] == first["blocks"]:
                    r["expert_ms"] = str(float(r["expert_ms"]) + ms)
            fx.write_csv(path, rows_)
            return "查: Expert 任务的尾" in failed_names(*on.check(out, "s63-R0-P190-r1")[:2])
        ok(not tail(14.0), "an Expert job 14 ms over its median now and then: inside the 15 ms")
        ok(tail(16.0), "16 ms over: outside")
        # ---- the commands the driver calls, through on.py's main() (the dry run of 2026-12-17 01:40 found `describe` broken by a
        # loop variable of the `overhead` command: no test had called the commands as the driver does) ------------------------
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
        ok(run_on("overhead").splitlines() == [f"{window} {count}" for window, count in on.OVERHEAD], "on.py overhead: a line a overhead window, its name and its refreshes")
        ok(run_on("window-list").splitlines() == [f"{w['window']} {w['policy']} {w['loss_ms']} {w['budget_ms']} {w['refreshes']} {w['lead_in']}" for w in windows],
           "on.py window-list: what the driver reads, a window a line")
        for w in windows:
            ok(run_on("describe", "--window", w["window"]).startswith(f"window {w['window']}: policy {w['policy']}, the first period's loss 0 ms, P = {w['budget_ms']} ms on {w['table']}, release after, append {w['append']} (h 1.0 ms)")
               and run_on("arguments", "--window", w["window"]).split() == on.arguments(w["window"])
               and '"k": %d' % int(w["k_expected"]) in run_on("expect", "--window", w["window"]),
               f"on.py describe, arguments and expect on {w['window']}")
        ok(all(name in run_on("table") for name in TABLES) and len(run_on("windows").splitlines()) == 6, "on.py table names the three tables; on.py windows lists six")
        # ---- the table on stub windows --------------------------------------------------------------------------------------
        import on_table
        base = root / "table"
        for w in windows:
            fx.write(base / w["window"], w["window"], 8)
        text, rows = on_table.table(base)
        ok(len(rows) == 6 and all(r["check"] == "PASS" for r in rows) and [w["window"] for w in windows] == [r["window"] for r in rows]
           and "R2 不归还" not in text and "静态三拍 k3_D" in text and "1. 190 ms" in text and "2. 200 ms" in text and "追加的开销" in text and "每窗一行" in text,
           "on_table reads the stub windows: six rows in the list's order, a table a budget, the append's cost, a row a window")
        r2_190, r0_190 = next(r for r in rows if r["window"] == "s63-R2-P190-r1"), next(r for r in rows if r["window"] == "s63-R0-P190-r1")
        ok(r2_190["kv_ready_median"] != r0_190["kv_ready_median"] and r2_190["appended_per_refresh_median"] == "3.0" and r0_190["appended_per_refresh_median"] == "0.0"
           and r2_190["gap_by_1_median"] is not None and "gap_by_1_median" not in r0_190 and "-27.65" in text and "+11.25" in text,
           "a row's figures: R2's KV ready time and its appended layers beside R0's; the differences as the expectations say")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"test_on.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
