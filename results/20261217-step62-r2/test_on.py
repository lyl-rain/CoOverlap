#!/usr/bin/env python3
"""Checks of Step 6.2's own pieces for its second round (results/20261217-step62-r2): on.py's options and what
replay_run.py's own parse_args makes of them (exec'd from the source), its check on stub windows (on_fixture.py: the
real loop on a virtual clock) for the 36 windows of round 2 — clean, untimed, and with each fault caught by its row —
the gates at their edges, the deterministic expectation against on_tables.simulate (where Codex's frozen copies are
beside: the Mac), the window list (the review's proposal: its cells, repeats and order; the table and the check round
1's files), and the frozen files as files. No GPU, no torch, no board.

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
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402
import on_fixture as fx  # noqa: E402

online_policy, m3 = on.online_policy, on.m3
checks = 0
POLICIES = online_policy.POLICIES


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
    root = pathlib.Path(tempfile.mkdtemp(prefix="on-test-"))
    try:
        # ---- the table, the windows and the expectation --------------------------------------------------------------------------
        table = on.policy()
        digest = hashlib.sha256(on.table("online_table.json").read_bytes()).hexdigest()
        ok(digest == "38af452e262ef527842207fdc94b3a8ef4cc191290855a968f8d72a380cb2136", "the decision table is round 1's frozen table, byte for byte")
        r1 = next((p for p in (HERE.parent / "20261216-step62-online", HERE.parent.parent / "20261216-step62-online")
                   if (p / "on_frozen.sha256").exists()), None)     # round 1's folder where it is beside: the tree, or beside the frozen copy on the board
        if r1 is not None:
            ok(hashlib.sha256((r1 / "online_table.json").read_bytes()).hexdigest() == digest, "round 1's table beside is the same file")
            for line in (r1 / "on_frozen.sha256").read_text().splitlines():
                want, name_ = line.split()
                ok(hashlib.sha256((r1 / name_).read_bytes()).hexdigest() == want, f"round 1's {name_} is as round 1 froze it")
            ok(hashlib.md5((r1 / "on.py").read_bytes()).hexdigest() == hashlib.md5((HERE / "on.py").read_bytes()).hexdigest()
               and hashlib.md5((HERE / "on_fixture.py").read_bytes()).hexdigest() == "598f3c2a2adb0a1791e7d5fec86291a1",
               "the check is round 1's on.py, byte for byte; the stub is round 1's on_fixture.py plus its stale-key fix of 2026-12-17")
        ok(table.period == table.deadline == on.PERIOD == 180 and table.margin == 3.0 and table.menu == [1, 2] and on.quotas() == [1, 2],
           f"the table: P = D = 180 ms, δ = 3 ms, the capture menu {table.menu}")
        ok(table.plan == {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"},
           "the original plan: SigLIP+2 | 6 | 6 | 4 at 2/6")
        ok({e.q for edges in table.allowed.values() for e in edges} == {1, 2, 8},
           "every edge a policy may launch is at a captured quota or serial")
        windows = on.windows()
        ok(len(windows) == 36 and len(on.windows("r2")) == 36 and all(w["group"] == "r2" for w in windows), f"round 2: {len(windows)} windows")
        ok(len({w["window"] for w in windows}) == 36 and all(w["window"] == f"s62-{w['policy']}-x{w['loss_ms']}-{w['group']}p{w['repeat']}" for w in windows),
           "the windows' names are distinct and as their cells and repeats")
        cells = Counter((w["policy"], w["loss_ms"]) for w in windows)
        new = {(p, str(x)) for x in (6, 7, 8) for p in POLICIES} | {("layers", "9"), ("full", "9"), ("layers", "11"), ("full", "11")}
        again = {(p, "5") for p in POLICIES} | {("layers", "10"), ("full", "10"), ("layers", "15"), ("full", "15"), ("fixed", "20"), ("quota", "20")}
        ok(set(cells) == new | again and all(cells[c] == (1 if c in new else 2) for c in cells),
           "the cells: 6 / 7 / 8 ms x four policies and 9 / 11 ms x layers / full once; 5 ms x four, 10 / 15 ms x layers / full, 20 ms x fixed / quota twice")
        ok([int(w["order"]) for w in windows] == list(range(1, 37)), "the windows are in the proposal's order")
        ok([int(w["repeat"]) for w in windows] == [1 if (w["policy"], w["loss_ms"]) in new else (2 if i < 26 else 3) for i, w in enumerate(windows)]
           and all(bool(w["round1"]) == ((w["policy"], w["loss_ms"]) in again) for w in windows)
           and all(w["round1"] == f"s62-{w['policy']}-x{w['loss_ms']}-r1" for w in windows if w["round1"]),
           "a new cell is repeat 1; a repeated cell is repeat 2 in the first 26 windows and repeat 3 in the last 10, and names round 1's window")
        ok(all(sum(1 for w in windows[i:i + 4] if w["policy"] == p) <= 2 for i in range(0, 36, 4) for p in POLICIES)
           and sum(a["policy"] != b["policy"] for a, b in zip(windows, windows[1:])) >= 30,
           "the policies alternate down the list (no four in a row with one policy three times; at most five pairs in a row alike)")
        ok(all(int(w["refreshes"]) == on.REFRESHES and int(w["lead_in"]) == on.LEAD_IN and w["budget_ms"] == "180" and w["release"] == "after"
               and w["append"] == "none" and (int(w["expert_lo"]), int(w["expert_hi"])) == on.EXPERT_GATE for w in windows),
           "every window: 250 refreshes, lead-in 8, P = 180 ms, release after, no append, the Expert gate 150-160 ms")
        for w in windows:
            r = on.simulate(table, w["policy"], float(w["loss_ms"]))
            ok(r["completed"] and not r["abandoned"], f"{w['window']}: the deterministic path completes every refresh")
            ok(r["k"] == int(w["k_expected"]) and r["kv_ready_ms"] == float(w["kv_ready_ms"]) and r["first_action_ms"] == float(w["first_action_ms"])
               and r["pauses"] == int(w["pauses"]) and r["expert_late"] == int(w["expert_late_per_refresh"]) and r["joint_late"] == int(w["joint_late_per_refresh"]),
               f"{w['window']}: the window list's expectation is on.simulate's (k {r['k']}, KV ready {r['kv_ready_ms']:.2f})")
            p0 = r["periods"][0]
            ok(int(p0["expert_late"]) == int(w["first_tick_expert_late"]) and int(p0["joint_late"]) == int(w["first_tick_joint_late"]),
               f"{w['window']}: the first tick's Expert / joint overrun as the list says")
            dec = table.decide(w["policy"], 0, float(w["loss_ms"]))
            ok((dec["edge"].id if dec["edge"] else dec["status"]) == w["nominal"],
               f"{w['window']}: the proposal's nominal first decision at d = X is the frozen table's ({w['nominal']})")
        cell = lambda p, x: next(w for w in windows if (w["policy"], w["loss_ms"]) == (p, x))   # noqa: E731
        ok(int(cell("fixed", "6")["first_tick_expert_late"]) == 1 and int(cell("fixed", "8")["first_tick_expert_late"]) == 1
           and int(cell("quota", "7")["first_tick_expert_late"]) == 1,
           "fixed and quota overrun at 6 / 7 / 8 ms (the plan run over: E + d = 174.49 + X over 180)")
        ok(cell("layers", "6")["first_decision"].startswith("SigLIP re") and cell("layers", "8")["first_decision"].startswith("SigLIP re")
           and cell("full", "8")["first_decision"].startswith("SigLIP re") and int(cell("layers", "8")["first_tick_joint_late"]) == 0,
           "layers and full replan to SigLIP alone at 6 / 7 / 8 ms, without an overrun")
        ok(cell("layers", "9")["first_decision"].startswith("SigLIP fo") and cell("layers", "11")["first_decision"].startswith("SigLIP fo")
           and cell("layers", "10")["first_decision"].startswith("SigLIP fo") and cell("full", "9")["first_decision"] == "DEFER_ONE_TICK",
           "layers is forced from 9 ms; full pauses")
        ok(int(cell("full", "10")["k_expected"]) == 5 and int(cell("full", "10")["pauses"]) == 1 and int(cell("full", "11")["first_tick_expert_late"]) == 0
           and int(cell("layers", "10")["k_expected"]) == 4 and int(cell("layers", "10")["first_tick_expert_late"]) == 0,
           "what the expectations say: full pauses at 10 / 11 ms (k = 5), layers at 10 ms runs SigLIP alone, k = 4, no Expert overrun")
        ok(int(cell("fixed", "5")["first_tick_joint_late"]) == 1 and int(cell("fixed", "5")["first_tick_expert_late"]) == 0
           and int(cell("fixed", "20")["expert_late_per_refresh"]) == 2 and cell("layers", "5")["first_decision"].startswith("SigLIP+1 re"),
           "the knife-edge cells: at 5 ms the plan's first period is over on the joint mark only; at 20 ms two periods a refresh; layers drops to SigLIP+1 at 5 ms")
        if (HERE / "codex" / "schedule.py").exists():      # Codex's frozen copies are beside: the Mac
            sys.path.insert(0, str(HERE))
            import on_tables
            for name in POLICIES:
                for x in (0, 2, 5, 6, 7, 8, 9, 10, 11, 15, 20, 25, 30, 37, 40):
                    a, b = on.simulate(table, name, float(x)), on_tables.simulate(table, name, float(x))
                    ok(a == b, f"on.simulate is on_tables.simulate: {name} at {x} ms")
            rebuilt, _, _ = on_tables.build(tuple(table.menu))
            ok({k: v for k, v in rebuilt.items()} == table.table, "online_table.json is what on_tables.build compiles from the frozen copies")
        for line in (HERE / "on_frozen.sha256").read_text().splitlines() if (HERE / "on_frozen.sha256").exists() else []:
            want, name_ = line.split()
            ok(hashlib.sha256((HERE / name_).read_bytes()).hexdigest() == want, f"{name_} sha256 {want[:16]}")

        # ---- the options, and replay_run.py's own reading of them -----------------------------------------------------------------
        for w in windows:
            text = " ".join(on.arguments(w["window"]))
            for piece in ("--layout contract", "--num-steps 10", "--steps 10", f"--block-layers {','.join(['1'] * 18)}", "--period-ms 180",
                          "--lifecycle --versions 2", "--co-run online", f"--online-table {on.table('online_table.json')}",
                          f"--policy {w['policy']}", f"--first-tick-loss {w['loss_ms']}", "--online-quotas 1,2", "--refresh-release after",
                          "--append none", "--expect-clocks 2201600,1300500000,3199000000"):
                ok(piece in text, f"the options of {w['window']} carry {piece!r}")
            ok(text.count("--block-layers") == 1, f"{w['window']}: the split is named once")
            args = parse_args_of(["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments(w["window"]))
            ok(args.co_run == "online" and args.policy == w["policy"] and args.first_tick_loss == float(w["loss_ms"]) and args.online_quotas == [1, 2]
               and args.release_every is None and args.refresh_release == "after" and args.append == "none" and args.lifecycle
               and args.block_layers == ",".join(["1"] * 18) and args.period_ms == [180.0] and args.expect_clocks,
               f"{w['window']}: replay_run.py reads the options as this batch means them")
        ok("--expect-clocks" not in " ".join(on.arguments("s62-fixed-x7-r2p1", locked=False)), "an unlocked smoke carries no --expect-clocks")
        base = ["--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] + on.arguments("s62-fixed-x7-r2p1", locked=False)

        def without(option):      # the base command line without an option and, where it takes one, its value
            argv = list(base)
            if option in argv:
                at = argv.index(option)
                del argv[at:at + (2 if option in TAKES else 1)]
            return argv
        TAKES = ("--online-table", "--co-run", "--first-tick-loss", "--online-quotas", "--refresh-release", "--append", "--period-ms")
        for gone, added, what in ((["--online-table"], [], "online without a table"), (["--lifecycle"], [], "online without the life cycle"),
                                  (["--online-table", "--co-run", "--first-tick-loss", "--append", "--policy", "--online-quotas", "--refresh-release"],
                                   ["--co-run", "fixed", "--first-tick-loss", "2"], "the loss outside the online mode"),
                                  (["--first-tick-loss"], ["--first-tick-loss", "-1"], "a negative loss"),
                                  (["--first-tick-loss"], ["--first-tick-loss", "nan"], "a loss that is not a number"),
                                  (["--online-quotas"], ["--online-quotas", "2,8"], "a quota of 8 TPCs for the VLM"),
                                  (["--online-quotas"], ["--online-quotas", "0"], "a quota of 0 TPCs"),
                                  (["--refresh-release"], ["--refresh-release", "every:0"], "an arrival every 0 periods"),
                                  (["--refresh-release"], ["--refresh-release", "sometime"], "an arrival rule that is not one"),
                                  (["--append"], ["--append", "R2"], "the append under the fixed policy"),
                                  (["--period-ms"], ["--period-ms", "180", "185"], "two budgets in one online run"),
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
        every = [("every:4" if i and base[i - 1] == "--refresh-release" else a) for i, a in enumerate(base)]
        ok(parse_args_of(every).release_every == 4, "--refresh-release every:4 is read as 4")
        untimed = [a for a in base if a != "--expect-clocks" and (a == base[0] or base[base.index(a) - 1] != "--expect-clocks")]
        ok(parse_args_of(untimed).expect_clocks is None, "without --expect-clocks the run does not expect the locked clocks")

        # ---- the check on stub windows ---------------------------------------------------------------------------------------------
        cells = {}
        for w in windows:
            out = root / w["window"]
            fx.write(out, w["window"], 6)
            rows, failed, figures = on.check(out, w["window"])
            cells[w["window"]] = (rows, failed, figures)
            ok(not failed, f"{out.name}: a clean stub window passes (failed: {failed_names(rows, failed)})")
            ok(len(rows) == 34 and [r[1] for r in rows[20:31]] == list(on.OWN) and [r[1] for r in rows[31:]] == list(on.SHOWN)
               and all(not r[5] for r in rows[31:]), "m3's 20 rows, then this step's 11 judged and 3 shown")
            ok(figures["started"] == 6 and figures["completion_rate"] == 100.0 and set(figures["k"]) == {w["k_expected"]},
               f"{out.name}: six refreshes, all completed, k {figures['k']} as expected")
            expect = on.simulate(table, w["policy"], float(w["loss_ms"]))
            ok(all(abs(figures["kv_ready_ms"]["median"] - expect["kv_ready_ms"]) < 0.5 for _ in [0]) if expect["completed"] else True,
               f"{out.name}: the stub's KV ready time {figures['kv_ready_ms']['median']:.2f} beside the expectation {expect['kv_ready_ms']}")
        rows, failed, _ = on.check(root / "s62-layers-x5-r2p2", "s62-layers-x5-r2p2", untimed=True)
        ok(not failed, "the same window read as untimed passes as well")
        rows, failed, _ = on.check(root / "s62-layers-x5-r2p2", "s62-fixed-x5-r2p2")
        ok("执行方式" in failed_names(rows, failed), "a layers window read as fixed fails its mode row")
        rows, failed, _ = on.check(root / "s62-fixed-x7-r2p1", "s62-fixed-x8-r2p1")
        ok("执行方式" in failed_names(rows, failed), "a window read at another X fails its mode row")
        rows, failed, _ = on.check(root / "s62-fixed-x7-r2p1", "s62-fixed-x8-r2p1")
        ok("首拍延迟" in failed_names(rows, failed), "and its loss row")
        out = root / "smoke"
        fx.write(out, "s62-full-x10-r2p2", 2, locked=False)
        rows, failed, _ = on.check(out, "s62-full-x10-r2p2")
        ok({"GPU 频率", "CPU 频率"} <= set(failed_names(rows, failed)), "an unlocked window read as locked fails its frequency rows")
        # every fault, caught by its row
        for fault, want in (("decision", "查: 每拍按策略执行"), ("loss_over", "首拍延迟"), ("loss_twice", "首拍延迟"), ("decision_ms", "查: 决策开销"),
                            ("witness", "查: 分区的见证"), ("work", "每次刷新的工作量"), ("k", "每次刷新的工作量"), ("reader", "查: 读者与新 KV 的首次使用"),
                            ("xt", "查: 读者与新 KV 的首次使用"), ("unfinished", "未完成的刷新"), ("tail", "查: Expert 任务的尾"), ("table", "执行方式"),
                            ("policy", "执行方式"), ("lead", "预热段（lead-in）"), ("quota", "查: 每拍按策略执行")):
            for name in ("s62-fixed-x7-r2p1", "s62-full-x10-r2p2"):
                out = root / f"fault-{fault}"
                fx.write(out, name, 6, fault=fault)
                rows, failed, _ = on.check(out, name)
                got = failed_names(rows, failed)
                ok(want in got, f"fault {fault} on {name}: {want} fails (failed: {got})")
        rows, failed, _ = on.check(root / "fault-xt", "s62-full-x10-r2p2")
        ok("KV" in failed_names(rows, failed), "a reader's x_t mismatch fails m3's KV row too")
        # the gates at their edges
        def over_loss(delta):
            out = root / "gate-loss"
            fx.write(out, "s62-fixed-x20-r2p2", 4)
            path = out / "periods_P180.csv"
            lines_ = list(csv.reader(open(path)))
            for r in lines_[1:]:
                if r[lines_[0].index("tick")] == "1":
                    r[lines_[0].index("loss_ms")] = str(20.0 + delta)
            with open(path, "w", newline="") as f:
                csv.writer(f).writerows(lines_)
            return "首拍延迟" in failed_names(*on.check(out, "s62-fixed-x20-r2p2")[:2])
        ok(not over_loss(1.9), "the loss 1.9 ms over X: inside X..X+2")
        ok(over_loss(2.1), "the loss 2.1 ms over X: outside")

        def slow(share, ms):
            out = root / "gate-decision"
            fx.write(out, "s62-fixed-x7-r2p1", 60)         # 248 periods: one in 200 is under the p99, one in 50 over it
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            for r in rows_[::int(round(1 / share))]:
                r["decision_ms"] = str(ms)
            fx.write_csv(path, rows_)
            return "查: 决策开销" in failed_names(*on.check(out, "s62-fixed-x7-r2p1")[:2])
        ok(not slow(0.005, 3.0), "one period in 200 decided in 3 ms: the p99 stays inside 0.5 ms")
        ok(slow(0.02, 3.0), "one period in 50 decided in 3 ms: the p99 is outside")

        def tail(ms):
            out = root / "gate-tail"
            fx.write(out, "s62-fixed-x7-r2p1", 6)
            path = out / "periods_P180.csv"
            rows_ = list(csv.DictReader(open(path)))
            first = next(r for r in rows_ if r["tick"] == "1")
            for r in rows_[::12]:
                if r["blocks"] == first["blocks"]:
                    r["expert_ms"] = str(float(r["expert_ms"]) + ms)
            fx.write_csv(path, rows_)
            return "查: Expert 任务的尾" in failed_names(*on.check(out, "s62-fixed-x7-r2p1")[:2])
        ok(not tail(14.0), "an Expert job 14 ms over its median now and then: inside the 15 ms")
        ok(tail(16.0), "16 ms over: outside")
        # ---- the table on stub windows --------------------------------------------------------------------------------------
        import on_table
        base = root / "table"
        for name in ("s62-fixed-x7-r2p1", "s62-layers-x10-r2p2", "s62-full-x15-r2p2", "s62-quota-x5-r2p2"):
            fx.write(base / name, name, 8)
        text, rows = on_table.table(base, with_round1=False)
        ok(len(rows) == 4 and all(r["check"] == "PASS" and r["round"] == 2 for r in rows) and "受扰首拍 Expert 违约率" in text
           and "每窗一行" in text and "s62-full-x15-r2p2" in text and text.count("—") >= 20,
           "on_table reads the stub windows: four rows of round 2, the grids, the cells without a window shown as —")
        first = next(r for r in rows if r["window"] == "s62-fixed-x7-r2p1")
        ok(first["k"] == "{4×8}" and first["first_tick_expert_rate"] == 100.0 and first["capture_seconds"] == 142.6 and first["completed"] == 8
           and first["repeat"] == 1 and first["round"] == 2 and first["order"] == "22",
           "a row's figures: the fixed plan at X = 7 ms as eight refreshes of four periods, the first period's Expert late")
        full = next(r for r in rows if r["window"] == "s62-full-x15-r2p2")
        ok(full["k"] == "{5×8}" and full["pauses"] == "{DEFER_ONE_TICK×8}" and full["first_tick_expert_rate"] == 0.0 and full["repeat"] == 2,
           "a row's figures: the full scheduler at X = 15 ms as eight refreshes of five periods, each behind one pause")
        if on_table.R1.joinpath("s62-fixed-x5-r1", "summary_replay.json").exists():     # round 1 beside: the tree
            text, rows = on_table.table(root / "nothing", with_round1=True)
            ok(len(rows) == 10 and all(r["round"] == 1 and r["check"] == "PASS" for r in rows) and {r["window"] for r in rows} == {w["round1"] for w in windows if w["round1"]}
               and all(r["repeat"] == 1 for r in rows) and text.count("*") >= 10,
               "with round 1 beside and nothing of round 2 measured: the ten repeated cells' round 1 windows as replicate 1, marked *")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"test_on.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
